# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later


from models.core import GameState

import logging
from typing import Optional
import pygame
import pyperclip
import os


from models.session import SessionStatus


from utils.config import Config
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient
from utils.constants import USER_TERMINATED_LOG_MARKER
from utils.update_rates import COACH_LOOP_HZ
from models.core import ControllerDataAccess
from ui.overlay_window import DeltaGraphWindow
from game_monitor.connectors.tracking_connector import TrackingConnector
from ui.track_visualizer import TrackVisualizer
from models.telemetry import PlayerTelemetryLap


logger = logging.getLogger(__name__)


# Render the track view once every N coach-loop ticks (render decimation).
# At COACH_LOOP_HZ = 10, N = 3 yields ~3.3 track renders per second.
TRACK_RENDER_EVERY_N_TICKS = 3


AI_COACH_PROMPT = (
    "Analyze the lap and study where the player loses most time.\n"
    "research the game the player is playing and find how the player should improve "
    "the driving style to match that game best practice and what setup changes could "
    "alleviate the issues.\n"
    "create two tables, driving style and setup changes, and prioritize tips by impact "
    "on lap time."
)


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    SW_MAXIMIZE = 3
    MONITOR_DEFAULTTONEAREST = 2
    
    # Shared user32 instance with proper argtypes/restype to avoid 64-bit truncation
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    
    class MONITORINFOEX(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32)
        ]
    
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    
    user32.IsZoomed.argtypes = [wintypes.HWND]
    user32.IsZoomed.restype = wintypes.BOOL
    
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFOEX)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    
    user32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        ctypes.c_void_p,
        wintypes.LPARAM
    ]
    user32.EnumDisplayMonitors.restype = wintypes.BOOL
    
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    
    def _get_window_hwnd(title: str = "Track Visualization") -> int | None:
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return None
        return hwnd

    def _is_window_maximized(hwnd: int) -> bool:
        return bool(user32.IsZoomed(hwnd))
    
    def _get_monitor_info(hwnd: int) -> tuple[str, wintypes.RECT] | None:
        """Returns the monitor's device name and bounds, or None."""
        hmonitor = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        if not hmonitor:
            return None

        monitor_info = MONITORINFOEX()
        monitor_info.cbSize = ctypes.sizeof(MONITORINFOEX)
        if not user32.GetMonitorInfoW(hmonitor, ctypes.byref(monitor_info)):
            return None
        
        return (monitor_info.szDevice, monitor_info.rcMonitor)
    
    def _get_monitor_by_name(device_name: str) -> wintypes.RECT | None:
        """Get monitor bounds by device name (e.g. "\\\\.\\DISPLAY1")."""
        CALLBACK = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM
        )
        
        result = []
        
        def enum_callback(hmonitor, hdc, rect, data):
            monitor_info = MONITORINFOEX()
            monitor_info.cbSize = ctypes.sizeof(MONITORINFOEX)
            if user32.GetMonitorInfoW(hmonitor, ctypes.byref(monitor_info)):
                if monitor_info.szDevice == device_name:
                    result.append(monitor_info.rcMonitor)
                    return False  # Stop enumeration
            return True  # Continue enumeration
        
        user32.EnumDisplayMonitors(None, None, CALLBACK(enum_callback), 0)
        return result[0] if result else None
    
    def _maximize_window(hwnd: int) -> None:
        user32.ShowWindow(hwnd, SW_MAXIMIZE)
else:
    # Stub implementations for non-Windows platforms
    def _get_window_hwnd(title: str = "Track Visualization") -> int | None:
        return None
    
    def _is_window_maximized(hwnd: int) -> bool:
        return False
    
    def _get_monitor_info(hwnd: int) -> tuple[str, object] | None:
        return None
    
    def _get_monitor_by_name(device_name: str) -> object | None:
        return None
    
    def _maximize_window(hwnd: int) -> None:
        pass


def _rects_intersect(left1: int, top1: int, right1: int, bottom1: int,
                     left2: int, top2: int, right2: int, bottom2: int) -> bool:
    return (left1 < right2 and right1 > left2 and
            top1 < bottom2 and bottom1 > top2)







from models.core.data_delegate import IDataDelegate, NullDataDelegate

class PygameController:
    """Manages the Pygame window, main event loop, and track visualization."""
    width = 800
    height = 600
    _VOICE_LIST_ITEM_HEIGHT = 30
    _VOICE_LIST_PADDING = 5
    def __init__(
        self,
        voice_client: VoiceClient | None = None,
        db_manager=None,
        lap_recordings: Optional[LapRecordings] = None,
    ):
        if voice_client is None:
            raise ValueError("voice_client is required")
        if db_manager is None:
            raise ValueError("db_manager is required")
        pygame.init()

        self.config = Config()
        should_restore_fullscreen = self._load_and_apply_geometry()

        self.screen = pygame.display.set_mode((self.width, self.height), pygame.DOUBLEBUF | pygame.RESIZABLE)
        pygame.display.set_caption("Track Visualization")
        
        if hasattr(self, '_pending_window_position') or hasattr(self, '_pending_monitor'):
            pending_pos = getattr(self, '_pending_window_position', None)
            pending_monitor = getattr(self, '_pending_monitor', None)
            logger.info(f"Applying persisted window position/monitor: position={pending_pos}, monitor={pending_monitor}")
            self._apply_window_position(pending_pos, pending_monitor)
            if hasattr(self, '_pending_window_position'):
                delattr(self, '_pending_window_position')
            if hasattr(self, '_pending_monitor'):
                delattr(self, '_pending_monitor')
        
        if hasattr(self, '_pending_maximized'):
            if self._pending_maximized:
                hwnd = _get_window_hwnd()
                if hwnd:
                    _maximize_window(hwnd)
                    logger.info("Restored maximized state on window creation")
            delattr(self, '_pending_maximized')
        
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 23, bold=True)
        self.font_small = pygame.font.SysFont("Arial", 20, bold=True)
        self.data_access = ControllerDataAccess()
        self.track_visualizer = TrackVisualizer(
            self.width,
            self.height,
            self.font,
            self.font_small,
            data_access=self.data_access,
        )
        
        self._is_fullscreen = False
        self._windowed_width = self.width
        self._windowed_height = self.height

        if should_restore_fullscreen:
            logger.info("Restoring fullscreen state on startup (should_restore_fullscreen=True)")
            self._toggle_fullscreen()

        from game_monitor.connectors.manager import ConnectorManager

        self.delta_window = DeltaGraphWindow(controller=self)
        self.connector_manager = ConnectorManager(
            voice_client,
            None,
            idle_poll_interval_seconds=5.0,
            active_poll_interval_seconds=60.0,
            lap_recordings=lap_recordings,
        )

        self.connector_manager.start()

        self._fatal_shutdown = False
        self._session_status = SessionStatus.NO_SESSION
        self.control_key = None # Config will load default or user must set
        self._last_game_state = None
        self._had_connector = False

        from utils.settings_persistence import SettingsPersistence
        self._settings = SettingsPersistence(db_manager)
        self.control_key = self._settings.load_control_key()
        
        if self.control_key is not None:
            logger.info(f"Loaded control key setting: {self.control_key} ({pygame.key.name(self.control_key)})")
        else:
            logger.info("No control key found in settings.")

        # Must be initialized before any self.data access.
        self._data_delegate: IDataDelegate = NullDataDelegate()

        self.change_voice_button_rect = pygame.Rect(0, 0, 0, 0)
        
        self.voice_client = voice_client # Keep ref for fallback if needed
        
        # Initialize voice-related attributes with defaults, will be updated on first tick
        # when an engineer becomes available.
        self.available_voices = {}
        self.voice_keys = []
        self.current_voice_index = 0  # Default index
        
        self.available_voices = self.data.get_available_voices()
        self.voice_keys = list(self.available_voices.keys())
        current_voice = self.data.get_current_voice_key()

        if current_voice and current_voice in self.voice_keys:
            self.current_voice_index = self.voice_keys.index(current_voice)
            logger.info(f"CTRL - Initial voice index set to {self.current_voice_index} for voice '{current_voice}'")
        elif not current_voice:
             # This is expected if no session/engineer is active yet (NullDataDelegate)
             logger.debug("CTRL - No current voice key (no active session). Using index 0.")
        else:
             logger.warning(f"CTRL - Engineer's current voice key '{current_voice}' not found in available keys. Using index 0.")

        self.button_width = 150
        self.button_height = 40
        self.button_margin = 10
        # Button rects are computed by _update_button_positions() so the
        # positioning logic lives in exactly one place.
        self._update_button_positions()




        self.show_voice_list = False # Flag to control voice list visibility
        self.voice_list_rects = {} # To store rectangles for list items for click detection

    @property
    def data(self) -> IDataDelegate:
        """Single access point for all UI data."""
        return self._data_delegate

    def _sync_delegate(self) -> None:
        connector = self._get_active_connector()
        if connector and connector.data_delegate:
            self._data_delegate = connector.data_delegate
        else:
            if not isinstance(self._data_delegate, NullDataDelegate):
                self._data_delegate = NullDataDelegate()

    def get_ui_data(self):
        """Optimized UI snapshot (excludes event buffers to minimize lock contention)."""
        return self.data_access.get_ui_data()

    def terminate_app(self):
        logger.info("Application termination event received by controller")
        self._fatal_shutdown = True

    def _event_targets_window(self, event: pygame.event.Event, window: object | None) -> bool:
        if window is None:
            return False
        ev_window = getattr(event, "window", None)
        if ev_window is None:
            if event.type == pygame.MOUSEBUTTONDOWN:
                logger.info(f"EVENT CHECK: event has no window attribute, treating as main window event")
            return False
        if ev_window == window:
            if event.type == pygame.MOUSEBUTTONDOWN:
                logger.info(f"EVENT CHECK: ev_window == window (direct match), target=OVERLAY")
            return True
        ev_id = getattr(ev_window, "id", None)
        window_id = getattr(window, "id", None)
        if ev_id is not None and window_id is not None and ev_id == window_id:
            if event.type == pygame.MOUSEBUTTONDOWN:
                logger.info(f"EVENT CHECK: ev_id ({ev_id}) == window_id ({window_id}), target=OVERLAY")
            return True
        if window_id is not None and ev_window == window_id:
            if event.type == pygame.MOUSEBUTTONDOWN:
                logger.info(f"EVENT CHECK: ev_window ({ev_window}) == window_id ({window_id}), target=OVERLAY")
            return True
        if event.type == pygame.MOUSEBUTTONDOWN:
            logger.info(f"EVENT CHECK: No match (ev_id={ev_id}, window_id={window_id}, ev_window={ev_window}), target=MAIN")
        return False

    def _voice_list_rect(self) -> pygame.Rect:
        """Outer bounds of the voice-selection dropdown; shared by draw and hit-test."""
        item_height = self._VOICE_LIST_ITEM_HEIGHT
        padding = self._VOICE_LIST_PADDING
        list_height = (item_height + padding) * len(self.available_voices) + padding
        list_x = self.change_voice_button_rect.left
        list_y = self.change_voice_button_rect.top - list_height - padding
        if list_y < 0:
            list_y = self.change_voice_button_rect.bottom + padding
        return pygame.Rect(list_x, list_y, self.button_width, list_height)

    def visualize_track(self) -> None:
        """Draw the track, reference lap, driver positions, and tooltips for the current frame."""
        ui_data = self.get_ui_data()
        session_status = ui_data.session_status

        mouse_pos = pygame.mouse.get_pos()

        # Delegate handles null safety internally (NullDataDelegate returns defaults)
        pit_strategy = self.data.get_pit_strategy()
        fuel_multiplier = self.data.get_fuel_multiplier()
        tire_multiplier = self.data.get_tire_multiplier()
        has_last_lap_data = self.data.has_last_lap_recommendation()
        has_fast_lap_data = self.data.has_fast_lap_recommendation()

        rendered = self.track_visualizer.render(
            self.screen,
            mouse_pos=mouse_pos,
            fps_value=self.clock.get_fps(),
            pit_strategy=pit_strategy,
            fuel_multiplier=fuel_multiplier,
            tire_multiplier=tire_multiplier,
            has_last_lap_data=has_last_lap_data,
            has_fast_lap_data=has_fast_lap_data,
            session_status=session_status,
        )
        if not rendered:
            pygame.display.flip()
            return
        self._draw_voice_list(mouse_pos)
        pygame.display.flip()

    def _draw_voice_list(self, mouse_pos) -> None:
        self.voice_list_rects.clear()
        if self.show_voice_list:
            list_item_height = self._VOICE_LIST_ITEM_HEIGHT
            list_padding = self._VOICE_LIST_PADDING
            list_bg_color = (50, 50, 50, 220)
            list_hover_color = (80, 80, 80, 220)
            list_text_color = (200, 200, 200)

            list_rect = self._voice_list_rect()
            list_x, list_y = list_rect.left, list_rect.top
            list_width, list_height = list_rect.width, list_rect.height

            list_surface = pygame.Surface((list_width, list_height), pygame.SRCALPHA)
            list_surface.fill(list_bg_color)
            self.screen.blit(list_surface, (list_x, list_y))

            current_item_y = list_y + list_padding
            for voice_key, voice_details in self.available_voices.items():
                item_rect = pygame.Rect(list_x + list_padding, current_item_y, list_width - 2 * list_padding, list_item_height)
                self.voice_list_rects[voice_key] = item_rect

                item_is_hovered = item_rect.collidepoint(mouse_pos)
                if item_is_hovered:
                     item_bg_surface = pygame.Surface((item_rect.width, item_rect.height), pygame.SRCALPHA)
                     item_bg_surface.fill(list_hover_color)
                     self.screen.blit(item_bg_surface, item_rect.topleft)

                speaker_name = voice_details.get('speaker_name', 'Unknown')
                item_text_surface = self.font.render(speaker_name, True, list_text_color)
                item_text_rect = item_text_surface.get_rect(centery=item_rect.centery, left=item_rect.left + list_padding)
                self.screen.blit(item_text_surface, item_text_rect)

                current_item_y += list_item_height + list_padding

    def _copy_recommendation(self, lines, label):
        """Copy lap recommendations to the clipboard and announce the result."""
        if lines:
            text = "\n".join(lines) + "\n\n" + AI_COACH_PROMPT
            try:
                pyperclip.copy(text)
                logger.info(f"Copied {label} lap recommendations to clipboard:\n{text}")
                self.data.speak(f"{label.capitalize()} lap data copied.")
            except Exception as e:
                logger.error(f"Failed to copy to clipboard: {e}")
                self.data.speak("Failed to copy data.")
        else:
            logger.info(f"No {label} lap recommendations to copy.")
            self.data.speak(f"No {label} lap data available.")

    def start(self):
        i = 0
        while True:
            for event in pygame.event.get():
                if event.type == pygame.MOUSEBUTTONDOWN:
                    logger.info(f"=== RAW EVENT: MOUSEBUTTONDOWN at {event.pos}, button={event.button}, window={getattr(event, 'window', 'NO_ATTR')} ===")
                elif event.type == pygame.MOUSEMOTION:
                    pass  # Too spammy
                elif event.type in (pygame.QUIT, pygame.WINDOWCLOSE, pygame.WINDOWRESIZED, pygame.KEYDOWN):
                    logger.info(f"=== RAW EVENT: {pygame.event.event_name(event.type)} ===")
                
                is_overlay_event = False
                if hasattr(self, "delta_window") and self.delta_window:
                    is_overlay_event = self._event_targets_window(
                        event,
                        getattr(self.delta_window, "window", None),
                    )
                    if is_overlay_event:
                        if event.type == pygame.MOUSEBUTTONDOWN:
                            logger.info(f"MOUSE EVENT: Routed to OVERLAY window at {event.pos}")
                        try:
                            self.delta_window.handle_pygame_event(event)
                        except Exception:
                            logger.error("Delta window event handling failed", exc_info=True)

                if event.type == pygame.QUIT:
                    self._shutdown_requested_by_user("quit event")
                    return

                if event.type == pygame.WINDOWCLOSE:
                    if getattr(event, "window", None) is None: # Main window (using pygame.display) often has None for window
                         self._persist_geometry()
                         self._shutdown_requested_by_user("main window closed")
                         return
                    elif hasattr(self, "delta_window") and self.delta_window and event.window == self.delta_window.window:
                         self._shutdown_requested_by_user("overlay window closed")
                         return

                if is_overlay_event:
                    continue

                if event.type == pygame.MOUSEBUTTONDOWN:
                    logger.info(f"MOUSE EVENT: Routed to MAIN window at {event.pos}")
                    action = self.track_visualizer.handle_click(event.pos)
                    logger.info(f"MOUSE EVENT: handle_click returned: {action}")
                    if action:
                        if action in ("fuel_dec", "fuel_inc", "tire_dec", "tire_inc"):
                            field, direction = action.rsplit("_", 1)
                            delta = 0.5 if direction == "inc" else -0.5
                            getter = getattr(self.data, f"get_{field}_multiplier")
                            setter = getattr(self.data, f"set_{field}_multiplier")
                            setter(getter() + delta)
                            self.data.recalculate_pit_strategy()
                        elif action in {
                            "session_total_dec_large",
                            "session_total_dec_small",
                            "session_total_inc_small",
                            "session_total_inc_large",
                        }:
                            updated_session = self.track_visualizer.apply_session_total_adjustment(action)
                            if updated_session is not None:
                                self.data.recalculate_pit_strategy()
                        elif action == "copy_last_lap":
                            self._copy_recommendation(self.data.get_last_lap_recommendation(), "last")

                        elif action == "copy_fast_lap":
                            self._copy_recommendation(self.data.get_fast_lap_recommendation(), "fastest")
                        
                        else:
                             logger.info(f"Multiplier action: {action}. Fuel: {self.data.get_fuel_multiplier()}x, Tire: {self.data.get_tire_multiplier()}x")

                    if self.change_voice_button_rect.collidepoint(event.pos):
                        self.show_voice_list = not self.show_voice_list
                        logger.info(f"Voice list toggled: {self.show_voice_list}")
                    elif self.switch_mode_button_rect.collidepoint(event.pos):
                         logger.info("Switch Mode button clicked.")
                         try:
                             self.data.switch_support_mode()
                         except RuntimeError:
                             logger.warning("Cannot switch support mode: No active session")

                    elif self.show_voice_list:
                        clicked_on_list = False
                        for voice_key, item_rect in self.voice_list_rects.items():
                            if item_rect.collidepoint(event.pos):
                                logger.info(f"Voice selected via UI: {voice_key}")
                                try:
                                    self.data.set_voice(voice_key, announce=True)
                                    self.current_voice_index = self.voice_keys.index(voice_key)
                                except RuntimeError:
                                    logger.warning("Cannot set voice: No active session")

                                self.show_voice_list = False # Hide list after selection
                                clicked_on_list = True
                                break # Stop checking list items
                        if not clicked_on_list:
                             clicked_outside_all = True
                             if self.change_voice_button_rect.collidepoint(event.pos) or \
                                self.switch_mode_button_rect.collidepoint(event.pos):
                                 clicked_outside_all = False
                             if self.show_voice_list:
                                 list_rect = self._voice_list_rect()
                                 if list_rect.collidepoint(event.pos):
                                     clicked_outside_all = False

                             if clicked_outside_all:
                                  self.show_voice_list = False
                                  logger.info("Clicked outside interactive UI elements, hiding voice list.")

                elif event.type == pygame.WINDOWRESIZED:
                    # WINDOWRESIZED names its window; event.x/event.y are the new size
                    # and window is None for the pygame.display window.
                    if getattr(event, "window", None) is None:
                        self._resize_main_window(event.x, event.y)

                elif event.type == pygame.KEYDOWN:
                     if self.control_key is not None and event.key == self.control_key:
                          key_name = pygame.key.name(self.control_key)
                          logger.info(f"Control key '{key_name}' pressed, switching support mode.")
                          try:
                              self.data.switch_support_mode()
                          except RuntimeError:
                              logger.warning("Cannot switch support mode via key: No active session")

                     if event.key == pygame.K_F11:
                          self._toggle_fullscreen()


            i += 1
            self.tick(i) # Update game state and potentially draw
            if self._fatal_shutdown:
                return
            self.clock.tick(COACH_LOOP_HZ)
 
    
    def _toggle_fullscreen(self) -> None:
        """Toggle between windowed and fullscreen mode, preserving windowed size and maximized state."""
        if self._is_fullscreen:
            self.screen = pygame.display.set_mode(
                (self._windowed_width, self._windowed_height),
                pygame.DOUBLEBUF | pygame.RESIZABLE
            )
            self.width = self._windowed_width
            self.height = self._windowed_height
            self._is_fullscreen = False
            
            if hasattr(self, '_was_maximized_before_fullscreen') and self._was_maximized_before_fullscreen:
                hwnd = _get_window_hwnd()
                if hwnd:
                    _maximize_window(hwnd)
                    logger.info("Restored maximized state after exiting fullscreen")
                delattr(self, '_was_maximized_before_fullscreen')
            
            self._persist_geometry()
            logger.info(f"Switched to windowed mode: {self.width}x{self.height}")
        else:
            self._windowed_width = self.width
            self._windowed_height = self.height

            hwnd = _get_window_hwnd()
            if hwnd and _is_window_maximized(hwnd):
                self._was_maximized_before_fullscreen = True
                logger.info("Window was maximized before entering fullscreen, will restore on exit")
            
            desktop_info = pygame.display.Info()
            fullscreen_width = desktop_info.current_w
            fullscreen_height = desktop_info.current_h
            self.screen = pygame.display.set_mode(
                (fullscreen_width, fullscreen_height),
                pygame.DOUBLEBUF | pygame.FULLSCREEN
            )
            self.width = fullscreen_width
            self.height = fullscreen_height
            self._is_fullscreen = True
            self.config.set("track_window_fullscreen", True)
            logger.info(f"Switched to fullscreen mode: {self.width}x{self.height}")
        
        self.track_visualizer.resize(self.width, self.height)
        self._update_button_positions()

    def _resize_main_window(self, width: int, height: int) -> None:
        """Re-lay out the track window at a new size and remember it."""
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode(
            (self.width, self.height),
            pygame.DOUBLEBUF | pygame.RESIZABLE
        )
        self.track_visualizer.resize(self.width, self.height)
        self._update_button_positions()
        self._persist_geometry()
        logger.info(f"Window resized to {self.width}x{self.height}")

    def _update_button_positions(self) -> None:
        self.change_voice_button_rect = pygame.Rect(
            self.width - self.button_width - self.button_margin,
            self.height - self.button_height - self.button_margin,
            self.button_width,
            self.button_height
        )
        
        self.switch_mode_button_rect = pygame.Rect(
            self.button_margin,
            self.height - self.button_height - self.button_margin,
            self.button_width,
            self.button_height
        )

    def _load_and_apply_geometry(self) -> bool:
        """Load and apply saved track window geometry; returns whether fullscreen should be restored."""
        geometry = self.config.get("track_window_geometry")
        if not geometry:
            return False
        try:
            parts = geometry.split("+")
            if len(parts) < 1:
                raise ValueError(f"Invalid geometry format: '{geometry}'. Expected 'WxH+X+Y'")
            
            size = parts[0]
            if "x" not in size:
                raise ValueError(f"Invalid size format: '{size}'. Expected 'WxH'")
            
            width_str, height_str = size.split("x")
            w = int(width_str)
            h = int(height_str)
            
            if w < 400:
                raise ValueError(f"Invalid width: {w}. Minimum required: 400")
            if h < 300:
                raise ValueError(f"Invalid height: {h}. Minimum required: 300")
            
            self.width = w
            self.height = h
            
            x, y = 0, 0
            if len(parts) >= 3:
                x = int(parts[1])
                y = int(parts[2])
                
                if abs(x) > 10000 or abs(y) > 10000:
                    raise ValueError(f"Invalid window position: ({x}, {y}). Position exceeds reasonable bounds")

                if os.name == "nt":
                    bounds_left, bounds_top, bounds_right, bounds_bottom = None, None, None, None
                    bounds_source = None

                    monitor_name = self.config.get("track_window_monitor")
                    if monitor_name:
                        monitor_rect = _get_monitor_by_name(monitor_name)
                        if monitor_rect is not None:
                            bounds_left = monitor_rect.left
                            bounds_top = monitor_rect.top
                            bounds_right = monitor_rect.right
                            bounds_bottom = monitor_rect.bottom
                            bounds_source = f"monitor '{monitor_name}'"
                            logger.info(f"Using saved monitor bounds for validation: {bounds_source} "
                                       f"[({bounds_left}, {bounds_top}) to ({bounds_right}, {bounds_bottom})]")
                    
                    if bounds_source is None:
                        SM_XVIRTUALSCREEN = 76
                        SM_YVIRTUALSCREEN = 77
                        SM_CXVIRTUALSCREEN = 78
                        SM_CYVIRTUALSCREEN = 79
                        vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
                        vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
                        vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
                        vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
                        
                        if vw and vh:
                            bounds_left = vx
                            bounds_top = vy
                            bounds_right = vx + vw
                            bounds_bottom = vy + vh
                            bounds_source = "virtual screen"
                            logger.info(f"Using virtual screen bounds for validation: {bounds_source} "
                                       f"[({bounds_left}, {bounds_top}) to ({bounds_right}, {bounds_bottom})]")
                    
                    if bounds_source is not None:
                        window_left = x
                        window_top = y
                        window_right = x + w
                        window_bottom = y + h
                        
                        intersects = _rects_intersect(
                            window_left, window_top, window_right, window_bottom,
                            bounds_left, bounds_top, bounds_right, bounds_bottom
                        )
                        
                        logger.info(f"Window rectangle [({window_left}, {window_top}) to ({window_right}, {window_bottom})] "
                                   f"intersects with {bounds_source}: {intersects}")
                        
                        if not intersects:
                            raise ValueError(
                                f"Window rectangle [({window_left}, {window_top}) to ({window_right}, {window_bottom})] "
                                f"does not intersect {bounds_source} bounds "
                                f"[({bounds_left}, {bounds_top}) to ({bounds_right}, {bounds_bottom})]"
                            )
                
                self._pending_window_position = (x, y)
            
            fullscreen = self.config.get("track_window_fullscreen")
            if fullscreen is not None:
                if not isinstance(fullscreen, bool):
                    raise ValueError(f"Invalid fullscreen state in config: {fullscreen}. Expected boolean")

            maximized = self.config.get("track_window_maximized")
            if maximized is not None:
                if not isinstance(maximized, bool):
                    raise ValueError(f"Invalid maximized state in config: {maximized}. Expected boolean")
                self._pending_maximized = maximized
            
            monitor_name = self.config.get("track_window_monitor")
            if monitor_name is not None:
                if not isinstance(monitor_name, str):
                    raise ValueError(f"Invalid monitor name in config: {monitor_name}. Expected string")
                if not monitor_name:
                    raise ValueError("Monitor name in config is empty string")
                if os.name == "nt":
                    monitor_rect = _get_monitor_by_name(monitor_name)
                    if monitor_rect is None:
                        raise ValueError(f"Monitor '{monitor_name}' not found on system")
                self._pending_monitor = monitor_name
            
            logger.info(f"Loaded geometry: {w}x{h}, position: ({x}, {y}), fullscreen: {fullscreen}, maximized: {maximized}, monitor: {monitor_name}")
            logger.info(f"Geometry validation passed: width >= 400 ({w}), height >= 300 ({h}), window rectangle intersects bounds")
            
            return fullscreen if fullscreen is not None else False
        except Exception:
            raise

    def _persist_geometry(self) -> None:
        w = self.width
        h = self.height


        x, y = 0, 0
        is_maximized = False
        monitor_name = None
        
        if os.name == "nt":
            hwnd = _get_window_hwnd()
            if not hwnd:
                raise RuntimeError("Unable to find track window handle for geometry persistence")
            
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                err = ctypes.get_last_error()
                raise RuntimeError(f"Unable to get window rect (error {err})")
            x, y = rect.left, rect.top
            
            if not self._is_fullscreen:
                is_maximized = _is_window_maximized(hwnd)

            if not self._is_fullscreen:
                monitor_info = _get_monitor_info(hwnd)
                if monitor_info:
                    monitor_name = monitor_info[0]
        
        geom = f"{w}x{h}+{x}+{y}"
        self.config.set("track_window_geometry", geom)
        self.config.set("track_window_fullscreen", self._is_fullscreen)
        self.config.set("track_window_maximized", is_maximized)
        self.config.set("track_window_monitor", monitor_name)
        
        logger.info(
            "Persisted track window geometry: %s, fullscreen: %s, maximized: %s, monitor: %s",
            geom, self._is_fullscreen, is_maximized, monitor_name
        )

    def _apply_window_position(self, pos: tuple[int, int] | None, monitor_name: str | None = None) -> None:
        """Apply window position using Win32 API on Windows.

        ``monitor_name`` moves the window to that monitor's bounds when given.
        """
        logger.info(f"_apply_window_position called with inputs: pos={pos}, monitor_name={monitor_name}")
        if os.name != "nt":
            return
        try:
            hwnd = _get_window_hwnd()
            if not hwnd:
                logger.info("Unable to find track window handle for positioning")
                return
            
            SWP_NOSIZE = 0x0001
            SWP_NOOWNERZORDER = 0x0200
            SWP_SHOWWINDOW = 0x0040
            flags = SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW
            
            x, y = 0, 0
            should_move = False
            
            if monitor_name:
                monitor_rect = _get_monitor_by_name(monitor_name)
                if monitor_rect is None:
                    raise RuntimeError(f"Unable to find monitor '{monitor_name}' for window positioning")
                
                if pos is not None:
                    x, y = pos
                    window_left = x
                    window_top = y
                    window_right = x + self.width
                    window_bottom = y + self.height
                    
                    intersects = _rects_intersect(
                        window_left, window_top, window_right, window_bottom,
                        monitor_rect.left, monitor_rect.top, monitor_rect.right, monitor_rect.bottom
                    )
                    
                    logger.info(f"Window rectangle [({window_left}, {window_top}) to ({window_right}, {window_bottom})] "
                               f"intersects with monitor '{monitor_name}' bounds "
                               f"[({monitor_rect.left}, {monitor_rect.top}) to ({monitor_rect.right}, {monitor_rect.bottom})]: {intersects}")
                    
                    if intersects:
                        should_move = True
                        logger.info(f"Moving window to monitor '{monitor_name}' at saved position ({x}, {y})")
                    else:
                        raise RuntimeError(
                            f"Saved window position ({x}, {y}) with size {self.width}x{self.height} "
                            f"does not intersect monitor '{monitor_name}' bounds "
                            f"[({monitor_rect.left}, {monitor_rect.top}) to ({monitor_rect.right}, {monitor_rect.bottom})]"
                        )
                else:
                    x = monitor_rect.left
                    y = monitor_rect.top
                    should_move = True
                    logger.info(f"Moving window to monitor '{monitor_name}' at top-left ({x}, {y})")
            elif pos is not None:
                x, y = pos
                should_move = True
            
            if should_move:
                ctypes.set_last_error(0)
                result = user32.SetWindowPos(hwnd, None, x, y, 0, 0, flags)
                if result == 0:
                    err = ctypes.get_last_error()
                    raise RuntimeError(f"Unable to set window position (error {err})")
                logger.info(f"Applied window position: ({x}, {y}), monitor: {monitor_name}")
            else:
                logger.info(f"No position applied - should_move=False, pos={pos}, monitor_name={monitor_name}")
        except Exception:
            raise

    def _shutdown(self):
        logger.info("CTRL - Shutdown signaled via _shutdown()")
        self._fatal_shutdown = True

    def _shutdown_requested_by_user(self, trigger: str):
        """Stop because the user asked and log the user-terminated marker; fault paths never emit it."""
        logger.info("%s - %s", USER_TERMINATED_LOG_MARKER, trigger)
        self._shutdown()

    def _cleanup(self):
        """Perform resource cleanup (should run on main/game thread)."""
        logger.info("=== Starting cleanup sequence ===")
        try:
            if hasattr(self, "delta_window") and self.delta_window:
                logger.info("CTRL - Destroying overlay window...")
                self.delta_window.destroy()
        except Exception as e:
            logger.error(f"Error closing delta graph window: {e}")

        try:
            logger.info("Shutting down connector manager...")
            self.connector_manager.stop()
        except Exception as e:
            logger.error(f"Error shutting down connector manager: {e}")
        
        logger.info("=== Cleanup complete ===")

    def _clear_visual_state(self, reason: str) -> None:
        logger.info("CTRL - Clearing visuals: %s", reason)

        self.track_visualizer.reset()
        if self.delta_window:
            self.delta_window.clear_threadsafe()


    def _get_active_connector(self) -> Optional[TrackingConnector]:
        if not self.connector_manager:
            return None
        connectors = self.connector_manager.active_connectors()
        if not connectors:
            return None
        return connectors[0]

    def _handle_connection_state(self) -> None:
        connector = self._get_active_connector()
        if not connector:
             game_state = None
        else:
             game_state = connector.get_game_state()

        if game_state is None:
            if self._last_game_state is not None or self._had_connector:
                self._clear_visual_state("connector missing")
            self._last_game_state = None
            self._had_connector = False
            return

        self._had_connector = True
        if game_state == GameState.DISCONNECTED:
            if self._last_game_state != GameState.DISCONNECTED:
                self._clear_visual_state("connector disconnected")
        self._last_game_state = game_state

    def _update_overlay_from_snapshot(self) -> None:
        if not self.delta_window:
            return
        self.delta_window.update_from_controller()



    def tick(self, i):
        self._sync_delegate()
        self._handle_connection_state()

        connector = self._get_active_connector()
        if connector:
            # The lifecycle status is read FIRST and gates all data access.
            status = connector.get_session_status()
            self.data_access.set_session_status(status)

            if not status.is_live:
                # Nothing else clears the stored session on the live -> NO_SESSION
                # edge; the controller only stops writing. Clear it explicitly.
                if self._session_status.is_live:
                    logger.info("Session ended; clearing stored session snapshot")
                    self.data_access.set_session_info(None)
            else:
                session = connector.get_session_info()
                driver_index = connector.get_driver_index()

                # Push the status to the registry so RaceEngineer sees it too
                driver_index.set_session_status(status)

                self.data_access.set_driver_snapshot(driver_index)
                self.data_access.set_session_info(session)
                
                track_info = driver_index.get_track_info()
                self.data_access.set_track_info(track_info)
                
                player_id = connector.get_player_id()
                if not player_id:
                    driver_snapshot = self.data_access.get_driver_snapshot()
                    for driver_id, telemetry in driver_snapshot.items():
                        if telemetry.is_player:
                            player_id = driver_id
                            break
                player_current_lap = connector.get_player_current_lap(player_id) if player_id else None
                if player_current_lap is not None and not isinstance(player_current_lap, PlayerTelemetryLap):
                    raise TypeError(
                        "Expected PlayerTelemetryLap for player_current_lap, "
                        f"got {type(player_current_lap).__name__}"
                    )
                player_previous_lap = connector.get_player_previous_lap()
                if player_previous_lap is not None and not isinstance(player_previous_lap, PlayerTelemetryLap):
                    raise TypeError(
                        "Expected PlayerTelemetryLap for player_previous_lap, "
                        f"got {type(player_previous_lap).__name__}"
                    )
                self.data_access.set_last_lap_data(player_current_lap, player_previous_lap)
                
                lap_snapshot = self.data_access.get_last_lap_data()
                if lap_snapshot.player_current_lap is not None and not isinstance(lap_snapshot.player_current_lap, PlayerTelemetryLap):
                    raise TypeError(
                        "Expected PlayerTelemetryLap for player_current_lap in snapshot, "
                        f"got {type(lap_snapshot.player_current_lap).__name__}"
                    )
        else:
            self.data_access.set_session_status(SessionStatus.NO_SESSION)

        if connector and connector.race_engineer:
             if connector.race_engineer.has_fatal_error():
                 message = connector.race_engineer.fatal_error_message()
                 fatal_exc = connector.race_engineer.fatal_error_exception()
                 if fatal_exc:
                     logger.error(
                         "Fatal connector error reported via engineer: %s",
                         message,
                         exc_info=(type(fatal_exc), fatal_exc, fatal_exc.__traceback__),
                     )
                 else:
                     logger.error(f"Fatal connector error reported via engineer: {message}")
                 self._fatal_shutdown = True
                 self._shutdown()
                 return

        self._session_status = self.data_access.get_session_status()
        self._update_overlay_from_snapshot()
            
        if (i % TRACK_RENDER_EVERY_N_TICKS) == 0:
            self.visualize_track()

        if self.delta_window:
            self.delta_window.pump()
