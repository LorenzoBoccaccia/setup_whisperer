# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import math
import os
import queue
import time
from collections.abc import Mapping
from typing import NamedTuple, Optional, Sequence, Tuple, TYPE_CHECKING, Any

import pygame

try:
    from pygame._sdl2 import video as sdl2_video
except Exception:  # pragma: no cover - handled in __init__
    sdl2_video = None

from utils.config import Config
from utils.constants import SEGMENT_LENGTH_M
from models.core.tick_with_driver import DriverInfo, ITickWithDriver

from models.track import SegmentedLap, SegmentedTrack
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry, PlayerTelemetryLap
from models.track.segmented_lap import InputCurveModel, build_input_curve_model
from models.track.segment_sample import PHASE_BRAKING, PHASE_ENTRY
from models.track.sector_benchmark import SectorBenchmark
from ui.lap_delta_ledger import LapDeltaLedger
from ui.segment_delta_report import (
    MARK_ACCELERATION,
    MARK_BRAKING,
    MARK_ENTRY,
    MARK_EXIT,
    SegmentDeltaReport,
    SequenceSpan,
    braking_point,
    build_segment_delta_report,
    sequence_span,
)


from models.session import SessionStatus

if TYPE_CHECKING:
    from models.core.controller_data_access import UISnapshot


logger = logging.getLogger(__name__)


class Band(NamedTuple):
    """A horizontal strip of the overlay, measured from the window top."""

    origin_y: int
    height: int

    @property
    def bottom(self) -> int:
        return self.origin_y + self.height


class OverlayBands(NamedTuple):
    """The overlay's vertical stack: each graph with its delta bar beneath it."""

    time_graph: Band
    time_bar: Band
    speed_graph: Band
    speed_bar: Band
    footer: Band


class DeltaGraphWindow(ITickWithDriver):
    """Always-on-top window that plots live speed/time deltas for the last N seconds."""

    HANDLE_SIZE = 18
    LEFT_MARGIN = 50
    GAP = 4
    MARGIN = 20
    FOOTER_HEIGHT = 26
    SPEED_SECTION_OFFSET = 6
    PHASE_MARK_SIZE = 11
    TIME_SCALE = 2.0    # seconds
    SPEED_DELTA_SCALE = 20.0    # km/h at full deflection, until a lap sets the scale
    # Below the knee a bar reads proportionally; above it the scale compresses.
    TIME_BAR_KNEE_S = 0.05
    SPEED_BAR_KNEE_KPH = 1.0
    # Graduations, so the compression above the knee stays readable.
    TIME_BAR_TICKS_S = (0.1, 0.5, 1.0, 5.0, 30.0)
    SPEED_BAR_TICKS_KPH = (1.0, 5.0, 20.0, 100.0)
    BAR_SMOOTHING_TAU_S = 0.15
    BAR_SMOOTHING_RESET_GAP_S = 1.0    # a longer gap restarts the filter
    BAR_BAND_HEIGHT = 8
    BAR_THICKNESS = 4
    BACKGROUND_ALPHA = round(0.20 * 255)
    REFERENCE_LABEL = "REFERENCE"

    @staticmethod
    def _hex_to_rgb(value: str) -> tuple[int, int, int]:
        value = value.lstrip("#")
        if len(value) != 6:
            raise ValueError(f"Invalid color hex: {value}")
        return tuple(int(value[i:i+2], 16) for i in (0, 2, 4))

    def __init__(
        self,
        window_dist: float = 750.0,
        future_dist: float = 250.0,
        width: int = 640,
        height: int = 280,
        use_mock_renderer: bool = False,
        controller: Optional[Any] = None,
        track_info: Optional["SegmentedTrack"] = None,
    ):
        self.config = Config()
        self.window_dist = window_dist
        self.future_dist = future_dist
        self._use_mock_renderer = use_mock_renderer
        self._controller = controller
        self._track_info: Optional["SegmentedTrack"] = track_info
        self._borderless_requested = True
        self._hwnd = None  # Win32 handle for drag/resize hook
        self._user32 = None  # Cached user32 handle with argtypes configured once
        self._orig_wndproc = None
        self._wndproc_cb = None
        self._set_wndproc_fn = None
        self._drag_active = False
        self._resize_active = False

        self._clear_current_lap_buffers()
        self._clear_previous_lap_buffers()

        self._segment_accumulators: dict[int, dict[str, float | int | None]] = {}
        self._segment_count = 0
        # The tracker's lap object the graph reads frames from, and how many of
        # them it has taken. None reads the next lap given from its start.
        self._read_lap: Optional["PlayerTelemetryLap"] = None
        self._last_processed_frame_index = 0
        self._reference_segment_speed: list[float] = []
        self._reference_segment_time: list[float] = []
        self._reference_segment_brake: list[float] = []
        self._reference_cache_lap: Optional["SegmentedLap"] = None
        self._reference_curve_model: Optional[InputCurveModel] = None
        self._active_benchmark: Optional["SectorBenchmark"] = None
        self._pending_group_start = None
        self._completed_span: Optional[SequenceSpan] = None
        self._segment_delta_report: Optional[SegmentDeltaReport] = None
        self._lap_delta_ledger = LapDeltaLedger(
            self._segment_count, self._segment_cumulative_delta
        )
        self._current_latest_distance: Optional[float] = None
        self._reference_lap_time_s: Optional[float] = None
        self._reference_max_speed_kph: Optional[float] = None
        self._last_forecast_time: Optional[float] = None
        self._hold_forecast_until_frame = False
        self._frames_on_lap = 0



        self._last_render_context: Optional[dict] = None
        self._layout_surface: Optional[pygame.Surface] = None
        self._layout_cache_key: Optional[tuple] = None
        self._frame_surface: Optional[pygame.Surface] = None
        self._cached_draw_data: Optional[dict] = None

        self._init_colors()

        self.speed_scale_max = 250.0

        self._queue = queue.Queue()
        self._destroyed = False
        self._fatal_error: Optional[BaseException] = None
        self._fatal_error_tb = None
        self._clear_pending = False
        self._idle_cleared = False
        # Intended window visibility. The delta graph is only shown while the
        # player is lapping on track; it is hidden for idle/countdown/garage.
        # Style-enforcement paths honour this so they never re-show a hidden
        # window (some of them pass SWP_SHOWWINDOW).
        self._window_visible = True
        self._renderer_invalid_logged = False
        self._next_style_maintain_at = 0.0
        self._last_caption_visible: Optional[bool] = None

        if not self._use_mock_renderer:
            if not pygame.get_init():
                pygame.init()
        self._init_fonts()
        if sdl2_video is None:
            raise RuntimeError("pygame._sdl2.video is required for the overlay window")

        geometry = self.config.get("delta_window_geometry")
        pos = (100, 100)
        if geometry:
            try:
                parts = geometry.split("+")
                if len(parts) >= 3:
                    pos = (int(parts[1]), int(parts[2]))
                size_parts = parts[0].split("x")
                if len(size_parts) == 2:
                    width = max(100, int(size_parts[0]))
                    height = max(50, int(size_parts[1]))
            except Exception:
                logger.error("Failed to pre-parse geometry", exc_info=True)

        self.window = sdl2_video.Window(
            "Delta Graph",
            size=(width, height),
            position=pos,
            # Creating as borderless on Windows can result in an invisible window.
            borderless=False,
            always_on_top=True,
            resizable=True,
        )
        self.window.show()
        self.window.focus()
        self._apply_borderless_state()

        if os.name == "nt":
            self._install_win32_drag_resize_hook()

        if geometry:
            self._apply_saved_geometry(geometry)
            self._apply_borderless_state()

        self._set_always_on_top_fallback()  # keep the overlay above the game window
        self._raise_window()  # pop above any window that grabbed focus during startup
        self._log_window_debug_state()
        # On Windows we present with per-pixel alpha via UpdateLayeredWindow (see
        # _present_surface); that is incompatible with an SDL GPU renderer on the
        # same window, so the renderer only backs the non-Windows fallback path.
        self.renderer = None
        self._compositor = None
        if os.name == "nt" and not self._use_mock_renderer:
            from ui.win32_layered_window import LayeredWindowCompositor
            self._compositor = LayeredWindowCompositor(self._require_hwnd())
        else:
            self.renderer = sdl2_video.Renderer(self.window, accelerated=True, vsync=False)
        self.render()

    def _apply_borderless_state(self) -> None:
        if not self._borderless_requested or self._use_mock_renderer:
            return
        # Win32 style enforcement below uses SWP_SHOWWINDOW; skip it while the
        # window is intentionally hidden so it stays hidden.
        if not self._window_visible:
            return
        self.window.borderless = True
        if os.name == "nt":
            self._enforce_win32_overlay_style()

    def tick_with_driver_info(self, driver_info: DriverInfo, current_session: TelemetrySession) -> None:
        if driver_info is None:
            raise ValueError("driver_info is required")
        if not isinstance(driver_info, Mapping):
            raise TypeError("driver_info must be a mapping of driver telemetry")

    def update_from_controller(self) -> None:
        controller = self._controller
        if controller is None:
            raise RuntimeError("controller is required to update overlay")
        ui_data = controller.get_ui_data()

        # The delta graph is only meaningful while the player is running a lap.
        # Hide the whole window for every other case: no active session, before
        # the session starts, after it ends, or the connector saying its sim is
        # not in a state worth graphing (see _should_show_overlay).
        if not self._should_show_overlay(ui_data):
            self._set_window_visible(False)
            self._request_idle_clear("no lap worth graphing")
            return

        self._set_window_visible(True)
        self._idle_cleared = False
        self.set_track_info(ui_data.track)
        self.update_and_render_threadsafe(
            ui_data.laps.player_current_lap,
            ui_data.session_status,
        )

    def _should_show_overlay(self, ui_data: "UISnapshot") -> bool:
        """Whether the delta graph has something to say right now.

        Generic checks live here; the sim-specific verdict is
        ``TelemetrySession.show_overlay``, which keeps advancing in the garage
        where player telemetry frames stop arriving.
        """
        if not (ui_data.session_status.is_running or ui_data.session_status.is_checkered):
            return False
        if ui_data.session is None or ui_data.track is None:
            return False
        if not ui_data.session.show_overlay:
            return False
        current_lap = ui_data.laps.player_current_lap
        return current_lap is not None and bool(current_lap.frames)

    def _set_window_visible(self, visible: bool) -> None:
        """Show or hide the whole overlay window; on show, re-apply borderless/topmost style."""
        if visible == self._window_visible:
            return
        self._window_visible = visible
        if self._use_mock_renderer or self._destroyed:
            return
        if visible:
            self.window.show()
            self._apply_borderless_state()
            self._raise_window()
        else:
            self.window.hide()

    def _request_idle_clear(self, reason: str) -> None:
        """Queue exactly one clear while in idle/no-data states."""
        if self._destroyed or self._idle_cleared or self._clear_pending:
            return
        logger.debug("Queueing idle clear: %s", reason)
        self.clear_threadsafe()

    def _set_always_on_top_fallback(self) -> None:
        if self._use_mock_renderer:
            return
        try:
            import ctypes
            import os
            import pygame

            pygame_dir = os.path.dirname(pygame.__file__)
            sdl_path = os.path.join(pygame_dir, "SDL2.dll")
            ptr = None
            if os.path.exists(sdl_path):
                sdl2 = ctypes.CDLL(sdl_path)
                sdl2.SDL_GetWindowFromID.restype = ctypes.c_void_p
                ptr = sdl2.SDL_GetWindowFromID(self.window.id)
                if ptr:
                    sdl2.SDL_SetWindowAlwaysOnTop.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    sdl2.SDL_SetWindowAlwaysOnTop(ptr, 1)
            if os.name == "nt":
                self._set_win32_topmost_only()
            elif ptr is None:
                logger.info("SDL window pointer missing; skipping topmost enforcement")
        except Exception:
            logger.exception("Failed to enforce overlay window style")
            raise

    def _set_win32_topmost_only(self) -> None:
        """Promote the window to HWND_TOPMOST without altering frame styles."""
        import ctypes

        # Use the shared handle: it declares SetWindowPos.argtypes with
        # wintypes.HWND so the 64-bit handle marshals as a full pointer. A
        # locally-built handle with undeclared argtypes passes the HWND as a
        # 32-bit int, which Windows rejects as an invalid handle (error 1400).
        user32 = self._get_user32()
        hwnd = self._require_hwnd()

        HWND_TOPMOST = -1
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_NOOWNERZORDER = 0x0200
        SWP_SHOWWINDOW = 0x0040
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW

        ctypes.set_last_error(0)
        result = user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags)
        if result == 0:
            err = ctypes.get_last_error()
            raise RuntimeError(f"Unable to promote overlay window to topmost (error {err})")

    def _install_win32_drag_resize_hook(self) -> None:
        """Subclass the window proc to make the entire client area draggable and the bottom-right corner resizable."""
        if os.name != "nt" or self._use_mock_renderer:
            return
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
            lresult = ctypes.c_longlong if is_64 else ctypes.c_long
            # Resolve the handle through the shared user32 (FindWindowW.restype =
            # HWND); a locally-built handle with undeclared restype truncates it,
            # which would subclass the wrong window below and poison self._hwnd.
            try:
                hwnd = self._require_hwnd()
            except RuntimeError:
                logger.info("Drag/resize hook skipped: hwnd not found")
                return

            GWL_WNDPROC = -4
            WM_NCHITTEST = 0x0084
            WM_NCLBUTTONDOWN = 0x00A1
            WM_SYSCOMMAND = 0x0112
            WM_SETFOCUS = 0x0007
            WM_KILLFOCUS = 0x0008
            WM_ACTIVATE = 0x0006
            WM_ACTIVATEAPP = 0x001C
            HTCAPTION = 2
            HTBOTTOMRIGHT = 17
            SC_SIZE = 0xF000
            SC_MOVE = 0xF010
            WMSZ_BOTTOMRIGHT = 8  # SC_SIZE direction offset: resize from the bottom-right corner
            SC_MOVE_DRAG = SC_MOVE + 2  # undocumented WM_SYSCOMMAND variant: move window via mouse drag

            WNDPROC = ctypes.WINFUNCTYPE(lresult, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
            user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.DefWindowProcW.restype = lresult
            user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.CallWindowProcW.restype = lresult
            user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.SendMessageW.restype = lresult
            user32.ReleaseCapture.argtypes = []
            user32.ReleaseCapture.restype = wintypes.BOOL

            grip = self.HANDLE_SIZE

            def _wndproc(hWnd, msg, wParam, lParam):
                try:
                    if msg == WM_SETFOCUS:
                        logger.info("WIN32 WNDPROC: WM_SETFOCUS - Overlay gained focus")
                    elif msg == WM_KILLFOCUS:
                        logger.info("WIN32 WNDPROC: WM_KILLFOCUS - Overlay lost focus")
                    elif msg == WM_ACTIVATE:
                        logger.info(f"WIN32 WNDPROC: WM_ACTIVATE wParam={wParam}")
                    elif msg == WM_ACTIVATEAPP:
                        logger.info(f"WIN32 WNDPROC: WM_ACTIVATEAPP wParam={wParam}")
                    
                    if msg == WM_NCHITTEST:
                        x = ctypes.c_short(lParam & 0xFFFF).value
                        y = ctypes.c_short((lParam >> 16) & 0xFFFF).value
                        pt = wintypes.POINT(x, y)
                        user32.ScreenToClient(hWnd, ctypes.byref(pt))
                        rect = wintypes.RECT()
                        if user32.GetClientRect(hWnd, ctypes.byref(rect)):
                            if pt.x >= rect.right - grip and pt.y >= rect.bottom - grip:
                                logger.debug(f"WIN32 WNDPROC: WM_NCHITTEST at ({x},{y}) -> HTBOTTOMRIGHT (resize grip)")
                                return HTBOTTOMRIGHT
                        logger.debug(f"WIN32 WNDPROC: WM_NCHITTEST at ({x},{y}) -> HTCAPTION (draggable area)")
                        return HTCAPTION
                    
                    if msg == WM_NCLBUTTONDOWN:
                        logger.info(f"WIN32 WNDPROC: WM_NCLBUTTONDOWN wParam={wParam} (HTCAPTION={HTCAPTION}, HTBOTTOMRIGHT={HTBOTTOMRIGHT})")
                        if wParam == HTBOTTOMRIGHT:
                            user32.ReleaseCapture()
                            user32.SendMessageW(hWnd, WM_SYSCOMMAND, SC_SIZE + WMSZ_BOTTOMRIGHT, 0)
                            logger.info("WIN32 WNDPROC: Initiated resize")
                            return 0
                        if wParam == HTCAPTION:
                            user32.ReleaseCapture()
                            user32.SendMessageW(hWnd, WM_SYSCOMMAND, SC_MOVE_DRAG, 0)
                            logger.info("WIN32 WNDPROC: Initiated move")
                            return 0

                    orig_ptr = getattr(self, "_orig_ptr", None)
                    if orig_ptr:
                        return user32.CallWindowProcW(orig_ptr, hWnd, msg, wParam, lParam)
                    return user32.DefWindowProcW(hWnd, msg, wParam, lParam)
                except Exception as exc:
                    self._record_fatal_error(exc)
                    return user32.DefWindowProcW(hWnd, msg, wParam, lParam)

            wndproc_cb = WNDPROC(_wndproc)
            set_wndproc = getattr(user32, "SetWindowLongPtrW", None) or getattr(user32, "SetWindowLongW", None)
            if set_wndproc is None:
                logger.info("Drag/resize hook skipped: SetWindowLongPtrW not available")
                return
            
            set_wndproc.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
            set_wndproc.restype = ctypes.c_void_p
            
            # Get original first to ensure it's available for the first messages
            get_wndproc = getattr(user32, "GetWindowLongPtrW", None) or getattr(user32, "GetWindowLongW", None)
            if get_wndproc:
                get_wndproc.argtypes = [wintypes.HWND, ctypes.c_int]
                get_wndproc.restype = ctypes.c_void_p
                self._orig_ptr = get_wndproc(hwnd, GWL_WNDPROC)

            orig = set_wndproc(hwnd, GWL_WNDPROC, wndproc_cb)
            if orig == 0 and ctypes.get_last_error() != 0:
                err = ctypes.get_last_error()
                raise RuntimeError(f"SetWindowLongPtrW failed with error {err}")

            if orig:
                self._orig_ptr = orig
            
            self._orig_wndproc = WNDPROC(orig) if orig else None
            self._wndproc_cb = wndproc_cb  # keep reference alive
            self._set_wndproc_fn = set_wndproc
            logger.info("Installed Win32 drag/resize hook on overlay window")
        except Exception:
            logger.error("Failed to install drag/resize hook", exc_info=True)

    def _record_fatal_error(self, exc: BaseException) -> None:
        if self._fatal_error is None:
            self._fatal_error = exc
            self._fatal_error_tb = exc.__traceback__
            logger.exception("Fatal error in overlay window")
            controller = getattr(self, "_controller", None)
            if controller is not None:
                try:
                    controller.terminate_app()
                except Exception:
                    logger.exception("Failed to signal controller termination")
        else:
            logger.exception("Additional fatal error in overlay window")

    def _raise_if_fatal_error(self) -> None:
        if self._fatal_error is None:
            return
        exc = self._fatal_error
        tb = self._fatal_error_tb
        self._fatal_error = None
        self._fatal_error_tb = None
        raise exc.with_traceback(tb)

    def _get_user32(self):
        """Return the memoized user32 handle, configuring prototypes once."""
        user32 = self._user32
        if user32 is not None:
            return user32
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongW.restype = ctypes.c_long
        user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        user32.SetWindowLongW.restype = ctypes.c_long
        user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        self._user32 = user32
        return user32

    def _require_hwnd(self) -> int:
        """Return the overlay's Win32 handle, rediscovering it by title if stale; raises when missing."""
        user32 = self._get_user32()
        hwnd = getattr(self, "_hwnd", None)
        if hwnd and user32.IsWindow(hwnd):
            return hwnd
        title = getattr(self.window, "title", None)
        hwnd = user32.FindWindowW(None, title) if title else None
        if not hwnd:
            hwnd = user32.FindWindowW(None, "Delta Graph")
        if not hwnd:
            raise RuntimeError("Unable to find overlay window handle")
        self._hwnd = hwnd
        return hwnd

    def _win32_caption_visible(self) -> Optional[bool]:
        if os.name != "nt" or self._use_mock_renderer or self._destroyed:
            return None
        user32 = self._get_user32()

        hwnd = getattr(self, "_hwnd", None)
        if not hwnd or not user32.IsWindow(hwnd):
            title = getattr(self.window, "title", None)
            if title:
                hwnd = user32.FindWindowW(None, title)
            if not hwnd:
                hwnd = user32.FindWindowW(None, "Delta Graph")
            if hwnd:
                self._hwnd = hwnd
        if not hwnd:
            return None

        GWL_STYLE = -16
        WS_CAPTION = 0x00C00000
        style = user32.GetWindowLongW(hwnd, GWL_STYLE) & 0xFFFFFFFF
        return bool(style & WS_CAPTION)

    def _maintain_overlay_style(self) -> None:
        if self._use_mock_renderer or self._destroyed:
            return
        if not self._window_visible:
            return
        now = time.perf_counter()
        if now < self._next_style_maintain_at:
            return
        self._next_style_maintain_at = now + 1.0
        try:
            self._apply_borderless_state()
        except Exception:
            logger.debug("Periodic borderless enforcement failed", exc_info=True)

        caption_visible = self._win32_caption_visible()
        if caption_visible is True:
            try:
                # If Windows reintroduced caption bits after focus/state changes, force-strip again.
                self._enforce_win32_overlay_style()
                self.window.borderless = True
            except Exception:
                logger.debug("Retry style enforcement failed", exc_info=True)
        if caption_visible is not None and caption_visible != self._last_caption_visible:
            logger.info("Overlay caption visible: %s", caption_visible)
            self._last_caption_visible = caption_visible

    def _enforce_win32_overlay_style(self) -> None:
        """Drop the caption frame and promote the SDL window to HWND_TOPMOST on Windows."""
        import ctypes
        import os

        if os.name != "nt":
            return

        user32 = self._get_user32()
        hwnd = self._require_hwnd()

        GWL_STYLE = -16
        GWL_EXSTYLE = -20
        WS_CAPTION = 0x00C00000
        WS_THICKFRAME = 0x00040000
        WS_MINIMIZEBOX = 0x00020000
        WS_MAXIMIZEBOX = 0x00010000
        WS_SYSMENU = 0x00080000
        WS_POPUP = 0x80000000
        WS_EX_NOACTIVATE = 0x08000000  # Prevents window from being activated
        WS_EX_LAYERED = 0x00080000     # Required for per-pixel-alpha UpdateLayeredWindow
        WS_EX_TOPMOST = 0x00000008     # Set by the SetWindowPos(HWND_TOPMOST) below
        STYLE_CLEAR_MASK = WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU

        def _to_c_long(value_u32: int) -> int:
            value_u32 &= 0xFFFFFFFF
            return value_u32 - 0x100000000 if value_u32 & 0x80000000 else value_u32

        ctypes.set_last_error(0)
        style_raw = user32.GetWindowLongW(hwnd, GWL_STYLE)
        if style_raw == 0 and ctypes.get_last_error() != 0:
            err = ctypes.get_last_error()
            raise RuntimeError(f"Unable to read overlay window style (error {err})")
        style_u32 = style_raw & 0xFFFFFFFF

        new_style_u32 = ((style_u32 | WS_POPUP) & (~STYLE_CLEAR_MASK)) & 0xFFFFFFFF

        # WS_EX_NOACTIVATE keeps the overlay from stealing focus off the game.
        ctypes.set_last_error(0)
        ex_style_raw = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ex_style_readable = not (ex_style_raw == 0 and ctypes.get_last_error() != 0)
        ex_style_u32 = ex_style_raw & 0xFFFFFFFF
        new_ex_style_u32 = ex_style_u32 | WS_EX_NOACTIVATE | WS_EX_LAYERED

        # Exposure events re-run this several times a second, and the writes below
        # end in a SetWindowPos(SWP_FRAMECHANGED) that forces a repaint. Once the
        # window already carries the styles we want there is nothing to apply, so
        # the reads above are the whole cost of the common case.
        if (
            ex_style_readable
            and style_u32 == new_style_u32
            and ex_style_u32 == new_ex_style_u32
            and ex_style_u32 & WS_EX_TOPMOST
        ):
            return

        ctypes.set_last_error(0)
        previous_style = user32.SetWindowLongW(hwnd, GWL_STYLE, _to_c_long(new_style_u32))
        if previous_style == 0 and ctypes.get_last_error() != 0:
            err = ctypes.get_last_error()
            raise RuntimeError(f"Unable to set overlay window style (error {err})")

        if not ex_style_readable:
            logger.warning("Unable to read overlay window extended style, continuing anyway")
        else:
            ctypes.set_last_error(0)
            previous_ex_style = user32.SetWindowLongW(hwnd, GWL_EXSTYLE, _to_c_long(new_ex_style_u32))
            if previous_ex_style == 0 and ctypes.get_last_error() != 0:
                logger.warning("Unable to set WS_EX_NOACTIVATE, overlay may steal focus")

        try:
            size = getattr(self.window, "size")
            pos = getattr(self.window, "position")
            w, h = int(size[0]), int(size[1])
            x, y = int(pos[0]), int(pos[1])
        except Exception as exc:
            raise RuntimeError(f"Failed to read overlay window bounds: {exc}") from exc

        HWND_TOPMOST = -1
        SWP_FRAMECHANGED = 0x0020
        SWP_NOOWNERZORDER = 0x0200
        SWP_SHOWWINDOW = 0x0040
        SWP_NOACTIVATE = 0x0010  # Don't activate the window
        flags = SWP_FRAMECHANGED | SWP_NOOWNERZORDER | SWP_SHOWWINDOW | SWP_NOACTIVATE

        ctypes.set_last_error(0)
        result = user32.SetWindowPos(hwnd, HWND_TOPMOST, x, y, w, h, flags)
        if result == 0:
            err = ctypes.get_last_error()
            raise RuntimeError(f"Unable to promote overlay window to topmost (error {err})")

        # Verify caption bits were actually removed; retry once if Windows ignored first pass.
        applied_style_u32 = user32.GetWindowLongW(hwnd, GWL_STYLE) & 0xFFFFFFFF
        if applied_style_u32 & WS_CAPTION:
            logger.warning(
                "Caption bits still present after style apply (style=0x%08X), retrying strip",
                applied_style_u32,
            )
            retry_style_u32 = (applied_style_u32 & (~STYLE_CLEAR_MASK)) & 0xFFFFFFFF
            user32.SetWindowLongW(hwnd, GWL_STYLE, _to_c_long(retry_style_u32))
            retry_flags = (
                SWP_FRAMECHANGED
                | SWP_NOOWNERZORDER
                | SWP_SHOWWINDOW
                | SWP_NOACTIVATE
                | 0x0002  # SWP_NOMOVE
                | 0x0001  # SWP_NOSIZE
            )
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, retry_flags)

    def _raise_window(self) -> None:
        """Force a raise in case another window stole focus during startup."""
        if self._use_mock_renderer:
            return
        try:
            import ctypes
            import os
            import pygame
            pygame_dir = os.path.dirname(pygame.__file__)
            sdl_path = os.path.join(pygame_dir, "SDL2.dll")
            if not os.path.exists(sdl_path):
                return
            sdl2 = ctypes.CDLL(sdl_path)
            sdl2.SDL_GetWindowFromID.restype = ctypes.c_void_p
            sdl2.SDL_RaiseWindow.argtypes = [ctypes.c_void_p]
            ptr = sdl2.SDL_GetWindowFromID(self.window.id)
            if ptr:
                sdl2.SDL_RaiseWindow(ptr)
        except Exception:
            logger.error("Failed to raise overlay window", exc_info=True)

    def _virtual_screen_bounds(self, user32) -> tuple[int, int, int, int]:
        """Return (x, y, width, height) of the combined virtual screen across all monitors."""
        SM_XVIRTUALSCREEN = 76
        SM_YVIRTUALSCREEN = 77
        SM_CXVIRTUALSCREEN = 78
        SM_CYVIRTUALSCREEN = 79
        vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
        vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
        return (vx, vy, vw, vh)

    def _log_window_debug_state(self) -> None:
        try:
            pos = getattr(self.window, "position", None)
            size = getattr(self.window, "size", None)
            borderless = getattr(self.window, "borderless", None)
            opacity = getattr(self.window, "opacity", None)
            topmost = None
            style = None
            ex_style = None
            config_path = getattr(self.config, "config_file", None)
            rect = None
            virtual_bounds = None

            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                # Resolve via the shared handle (correct HWND restype); this
                # local user32 is only for GetWindowRect / virtual-bounds below.
                try:
                    hwnd = self._require_hwnd()
                except RuntimeError:
                    hwnd = None
                if hwnd:
                    style = user32.GetWindowLongW(hwnd, -16) & 0xFFFFFFFF
                    ex_style = user32.GetWindowLongW(hwnd, -20) & 0xFFFFFFFF
                    topmost = bool(ex_style & 0x00000008)
                    GetWindowRect = user32.GetWindowRect
                    GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
                    rc = wintypes.RECT()
                    if GetWindowRect(hwnd, ctypes.byref(rc)):
                        rect = (rc.left, rc.top, rc.right, rc.bottom)
                    virtual_bounds = self._virtual_screen_bounds(user32)

            logger.info(
                "Overlay window state: pos=%s size=%s borderless=%s opacity=%s topmost=%s style=%s ex_style=%s rect=%s virtual=%s config=%s",
                pos,
                size,
                borderless,
                opacity,
                topmost,
                f"0x{style:08x}" if style is not None else None,
                f"0x{ex_style:08x}" if ex_style is not None else None,
                rect,
                virtual_bounds,
                config_path,
            )
        except Exception:
            logger.exception("Failed to log overlay window state")

    def _apply_saved_geometry(self, geometry: str) -> None:
        """Parse geometry string WxH+X+Y and apply to the SDL window with bounds checking."""
        try:
            parts = geometry.split("+")
            size = parts[0]
            width_str, height_str = size.split("x")
            w = max(100, int(width_str))
            h = max(50, int(height_str))
            
            self.window.size = (w, h)
            if len(parts) >= 3:
                x = int(parts[1])
                y = int(parts[2])
                
                # Basic bounds check: if window is way off-screen, reset to 100,100
                # We use a broad check as we don't want to strictly pin to one monitor
                # but 10000 is definitely outside any reasonable multi-monitor setup.
                if abs(x) > 10000 or abs(y) > 10000:
                    x, y = 100, 100

                # Clamp within virtual screen bounds to avoid invisible placement after monitor changes
                if os.name == "nt":
                    try:
                        import ctypes
                        user32 = ctypes.WinDLL("user32", use_last_error=True)
                        vx, vy, vw, vh = self._virtual_screen_bounds(user32)
                        if vw and vh:
                            max_x = vx + vw - w
                            max_y = vy + vh - h
                            x = min(max(x, vx), max_x)
                            y = min(max(y, vy), max_y)
                    except Exception:
                        logger.error("Unable to clamp geometry to virtual screen", exc_info=True)
                
                try:
                    self.window.position = (x, y)
                    logger.info("Set overlay window geometry to %dx%d at %d,%d", w, h, x, y)
                except Exception:
                    logger.error("Unable to set window position from geometry", exc_info=True)
        except Exception:
            logger.error("Failed to parse saved geometry '%s'", geometry, exc_info=True)

    def _get_surface_size(self) -> tuple[int, int]:
        if self._use_mock_renderer:
            return int(self.window.size[0]), int(self.window.size[1])
        try:
            w, h = self.window.size
            return int(w), int(h)
        except Exception as exc:
            raise ValueError(f"Unable to read overlay window size: {exc}") from exc

    def _ensure_layout_surface(self, width: int, height: int, ref_time_str: str) -> pygame.Surface:
        cache_key = (
            width,
            height,
            ref_time_str,
            self.speed_scale_max,
            self.window_dist,
            self.future_dist,
        )
        if self._layout_surface is None or self._layout_cache_key != cache_key:
            surface = pygame.Surface((width, height), pygame.SRCALPHA)
            self._draw_background(surface, width, height)
            self._draw_layout(surface, width, height, ref_time_str)
            self._layout_surface = surface
            self._layout_cache_key = cache_key
        return self._layout_surface

    def _ensure_frame_surface(self, width: int, height: int) -> pygame.Surface:
        if self._frame_surface is None or self._frame_surface.get_size() != (width, height):
            self._frame_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        return self._frame_surface

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            if os.name == "nt" and getattr(self, "_hwnd", None) and getattr(self, "_orig_wndproc", None):
                try:
                    import ctypes
                    from ctypes import wintypes
                    user32 = ctypes.WinDLL("user32", use_last_error=True)
                    GWL_WNDPROC = -4
                    set_wndproc = self._set_wndproc_fn or getattr(user32, "SetWindowLongPtrW", None) or getattr(user32, "SetWindowLongW", None)
                    if set_wndproc and getattr(self, "_orig_ptr", None):
                        set_wndproc.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
                        set_wndproc(self._hwnd, GWL_WNDPROC, ctypes.c_void_p(self._orig_ptr))
                except Exception:
                    logger.error("Unable to restore original window proc", exc_info=True)
            
            self._persist_geometry()

            if getattr(self, "_compositor", None) is not None:
                self._compositor.close()
                self._compositor = None
            if getattr(self, "renderer", None) is not None:
                destroy = getattr(self.renderer, "destroy", None)
                if callable(destroy):
                    destroy()
            if hasattr(self, "window"):
                destroy_window = getattr(self.window, "destroy", None)
                if callable(destroy_window):
                    destroy_window()
        except Exception:
            logger.exception("Failed to destroy delta graph window")

    def _format_time(self, seconds: float) -> str:
        if seconds is None:
            raise ValueError("seconds is required")
        if seconds <= 0:
            raise ValueError(f"Non-positive time value: {seconds}")
        m = int(seconds // 60)
        s = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)
        return f"{m}:{s:02d}.{ms:03d}"

    def update_and_render_threadsafe(
        self,
        player_current_lap: Optional["PlayerTelemetryLap"],
        session_status: "SessionStatus",
    ) -> None:
        """Schedule update_and_render on the main thread."""
        self._queue.put(lambda: self.update_and_render(player_current_lap, session_status))

    def clear_threadsafe(self) -> None:
        """Schedule a clear on the main thread."""
        if self._destroyed or self._clear_pending:
            return
        self._clear_pending = True

        def _task() -> None:
            try:
                self.clear()
            finally:
                self._clear_pending = False

        self._queue.put(_task)

    def _update_window_title(self, state: "SessionStatus") -> None:
        if self._use_mock_renderer or self._destroyed:
            return
        
        state_label = {
            SessionStatus.NO_SESSION: "IDLE",
        }.get(state, "UNKNOWN")
        
        new_title = f"Delta Graph - {state_label}"
        current_title = getattr(self.window, "title", None)
        if current_title == new_title:
            return
        
        try:
            self.window.title = new_title
            # Keep borderless/topmost invariant after title changes.
            self._apply_borderless_state()
        except Exception:
            logger.debug(f"Failed to update window title to '{new_title}'", exc_info=True)

    def clear(self) -> None:
        if self._destroyed:
            return
        self._idle_cleared = True
        self._update_window_title(SessionStatus.NO_SESSION)
        self._track_info = None
        self._reset_cached_series()
        self._clear_data()
        self.render()

    def update_and_render(
        self,
        player_lap: Optional["PlayerTelemetryLap"],
        session_status: "SessionStatus",
    ) -> None:
        """Incremental render using per-segment accumulators and cached series."""
        if player_lap is None:
            raise ValueError("player_lap is required")
        
        self._update_window_title(session_status)
        
        if self._track_info is None or not session_status.is_live:
            self._reset_cached_series()
            self._clear_data()
            self.render()
            return
        reference_lap = getattr(self._track_info, "reference_lap", None)
        if reference_lap is None:
            self._reset_cached_series()
            self._clear_data()
            self.render()
            return
        if (self.window_dist + self.future_dist) <= 0:
            raise ValueError("window_dist + future_dist must be positive")

        ref_lap_time = getattr(reference_lap, "lap_time", None)
        if ref_lap_time is None:
            ref_lap_time = getattr(reference_lap, "session_best_time", None)
        if ref_lap_time is None:
            raise ValueError("Reference lap missing lap_time and session_best_time")
        ref_lap_time = float(ref_lap_time)
        if not math.isfinite(ref_lap_time) or ref_lap_time <= 0:
            raise ValueError(f"Invalid reference lap time: {ref_lap_time}")
        self._reference_lap_time_s = ref_lap_time
        ref_time_str = self._format_time(ref_lap_time)
        self._ensure_reference_segment_cache(reference_lap)

        max_speed = reference_lap.max_speed
        if max_speed is None or max_speed <= 0:
            raise ValueError(f"Invalid reference lap max_speed: {max_speed}")
        self._reference_max_speed_kph = float(max_speed)

        val = max_speed + 10
        self.speed_scale_max = math.ceil(val / 50.0) * 50.0
        if self.speed_scale_max <= 0:
            raise ValueError(f"Invalid speed scale max computed: {self.speed_scale_max}")

        self._take_new_frames(player_lap)
        latest_dist = self._current_latest_distance

        current_segment_index = self._clamp_segment_index(
            int(latest_dist / SEGMENT_LENGTH_M)
        )

        next_segment_index = (current_segment_index + 1) % self._segment_count
        self._zero_segment_accumulator(next_segment_index)

        self._update_segment_delta_report(reference_lap, latest_dist)

        (
            speed_points,
            speed_tc_flags,
            time_points,
            ref_speed_points,
            brake_points,
            player_brake_points,
            player_brake_abs_flags,
        ) = self._build_series_points(
            current_segment_index,
            latest_dist,
        )

        self._cached_speed_points = speed_points
        self._cached_speed_tc_flags = speed_tc_flags
        self._cached_ref_speed_points = ref_speed_points
        self._cached_time_points = time_points
        self._cached_brake_points = brake_points
        self._cached_player_brake_points = player_brake_points
        self._cached_player_brake_abs_flags = player_brake_abs_flags

        width, height = self._get_surface_size()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid overlay size: {width}x{height}")
        self._cached_draw_data = self._build_draw_cache(width, height, latest_dist)
        self.render(ref_time_str)

    def pump(self) -> None:
        self._raise_if_fatal_error()
        self._maintain_overlay_style()
        while True:
            try:
                task = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                task()
            finally:
                self._queue.task_done()

    def handle_pygame_event(self, event: Any) -> None:
        """Handle mouse drag/resize and focus changes for the overlay window using pygame events."""
        if self._use_mock_renderer:
            return

        ev_window = getattr(event, "window", None)
        if ev_window is None:
            return
        if ev_window is not None:
            try:
                # In pygame._sdl2.video, ev_window might be the Window object or an ID
                if hasattr(ev_window, "id"):
                    if ev_window.id != self.window.id:
                        return
                elif ev_window != self.window.id:
                    return
            except Exception:
                pass

        window_event_type = getattr(pygame, "WINDOWEVENT", None)
        focus_gain = getattr(pygame, "WINDOWFOCUSGAINED", None)
        shown = getattr(pygame, "WINDOWSHOWN", None)
        exposed = getattr(pygame, "WINDOWEXPOSED", None)

        if event.type in (focus_gain, shown, exposed):
            self._apply_borderless_state()
            return
        if window_event_type is not None and event.type == window_event_type:
            event_code = getattr(event, "event", None)
            if event_code in (focus_gain, shown, exposed):
                self._apply_borderless_state()
                return
        if event.type not in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            return

        pos = getattr(event, "pos", None)
        if pos is None or len(pos) != 2:
            return
        
        try:
            ww, wh = self.window.size
        except Exception:
            return

        x, y = pos

        if event.type == pygame.MOUSEBUTTONDOWN and getattr(event, "button", None) == 1:
            # event.pos for Window events is relative to the window
            if 0 <= x <= ww and 0 <= y <= wh:
                if x >= ww - self.HANDLE_SIZE and y >= wh - self.HANDLE_SIZE:
                    self._resize_active = True
                    self._drag_active = False
                else:
                    self._drag_active = True
                    self._resize_active = False
            return

        if event.type == pygame.MOUSEBUTTONUP and getattr(event, "button", None) == 1:
            if self._drag_active or self._resize_active:
                self._persist_geometry()
            self._drag_active = False
            self._resize_active = False
            return

        if event.type == pygame.MOUSEMOTION:
            rel = getattr(event, "rel", (0, 0))
            dx, dy = rel
            if self._drag_active:
                if dx != 0 or dy != 0:
                    wx, wy = self.window.position
                    self.window.position = (wx + dx, wy + dy)
                return
            if self._resize_active:
                if dx != 0 or dy != 0:
                    ww, wh = self.window.size
                    new_w = max(200, ww + dx)
                    new_h = max(120, wh + dy)
                    self.window.size = (new_w, new_h)
                return

    def _persist_geometry(self) -> None:
        if self._use_mock_renderer or not hasattr(self, "window"):
            return
        try:
            size = getattr(self.window, "size", None)
            position = getattr(self.window, "position", None)
            if size and position:
                w, h = int(size[0]), int(size[1])
                x, y = int(position[0]), int(position[1])

                if w > 150 and h > 100:
                    geom = f"{w}x{h}+{x}+{y}"
                    self.config.set("delta_window_geometry", geom)
                    logger.info("Persisted overlay geometry: %s", geom)
                else:
                    logger.info("Skipped persisting suspicious geometry: %dx%d at %d,%d", w, h, x, y)
        except Exception:
            logger.info("Unable to persist overlay geometry", exc_info=True)

    def _is_recoverable_renderer_error(self, exc: Exception) -> bool:
        message = str(exc)
        return "CreateTexture" in message and "INVALIDCALL" in message

    def _recreate_renderer(self) -> bool:
        if self._use_mock_renderer or self._destroyed:
            return False
        try:
            if hasattr(self, "renderer"):
                destroy = getattr(self.renderer, "destroy", None)
                if callable(destroy):
                    destroy()
        except Exception:
            logger.debug("Failed to destroy renderer during recovery", exc_info=True)
        try:
            self.renderer = sdl2_video.Renderer(self.window, accelerated=True, vsync=False)
            # Device/reset flows can drop style bits on Windows.
            self._apply_borderless_state()
            self._set_always_on_top_fallback()
            return True
        except Exception:
            logger.error("Failed to recreate SDL2 renderer", exc_info=True)
            return False

    def _present_surface(self, surface: pygame.Surface, width: int, height: int) -> None:
        if self._compositor is not None:
            # Windows: composite with per-pixel alpha so the background fills stay
            # see-through while data marks remain opaque.
            self._compositor.present(surface)
            return
        for attempt in range(2):
            try:
                texture = sdl2_video.Texture.from_surface(self.renderer, surface)
                self.renderer.clear()
                texture.draw(dstrect=(0, 0, width, height))
                self.renderer.present()
                destroy = getattr(texture, "destroy", None)
                if callable(destroy):
                    try:
                        destroy()
                    except Exception:
                        logger.info("Failed to destroy SDL2 texture", exc_info=True)
                self._renderer_invalid_logged = False
                return
            except Exception as exc:
                if not self._is_recoverable_renderer_error(exc):
                    raise
                if not self._renderer_invalid_logged:
                    logger.warning(
                        "Renderer became invalid after focus/window state change; attempting recovery"
                    )
                    self._renderer_invalid_logged = True
                if attempt == 0 and self._recreate_renderer():
                    continue
                return

    def render(self, ref_time_str: str = "") -> None:
        """Render the cached series and process window events."""
        if self._destroyed:
            return
        self._raise_if_fatal_error()
        width, height = self._get_surface_size()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid overlay size: {width}x{height}")

        t_span = self.window_dist + self.future_dist
        if t_span <= 0:
            raise ValueError("window_dist + future_dist must be positive")

        layout_surface = self._ensure_layout_surface(width, height, ref_time_str)
        surface = self._ensure_frame_surface(width, height)
        # Reset to fully transparent before compositing this frame: the frame
        # surface is reused, and the semi-transparent background would otherwise
        # accumulate alpha (and stale data would ghost) across source-over blits.
        surface.fill((0, 0, 0, 0))
        surface.blit(layout_surface, (0, 0))

        if self._current_latest_distance is not None:
            self._draw_cached_data(surface, width, height)
        else:
            self._clear_data()

        self._draw_delta_bars(surface, width, height)
        self._draw_segment_delta_overlay(surface)
        self._draw_forecast_time(surface, height)

        if self._use_mock_renderer:
            return

        self._present_surface(surface, width, height)

    def _graph_bands(self, height: int) -> OverlayBands:
        h_content = height - 2 * self.MARGIN - self.FOOTER_HEIGHT - 2 * self.BAR_BAND_HEIGHT
        if h_content <= 0:
            raise ValueError(f"Window height too small for layout: {h_content}")

        top_h = (h_content - self.GAP) // 2
        bottom_h = h_content - self.GAP - top_h

        time_graph = Band(self.MARGIN, top_h)
        time_bar = Band(time_graph.bottom, self.BAR_BAND_HEIGHT)
        speed_graph = Band(
            time_bar.bottom + self.GAP + self.SPEED_SECTION_OFFSET, bottom_h
        )
        speed_bar = Band(speed_graph.bottom, self.BAR_BAND_HEIGHT)
        return OverlayBands(
            time_graph=time_graph,
            time_bar=time_bar,
            speed_graph=speed_graph,
            speed_bar=speed_bar,
            footer=Band(speed_bar.bottom, self.FOOTER_HEIGHT),
        )

    def _draw_background(self, surface: pygame.Surface, width: int, height: int) -> None:
        w_content = width - 2 * self.MARGIN
        x_start = self.MARGIN
        bands = self._graph_bands(height)

        surface.fill(self._background)

        for band, color in ((bands.time_graph, self._time_bg), (bands.speed_graph, self._speed_bg)):
            pygame.draw.rect(
                surface,
                color,
                pygame.Rect(
                    x_start + self.LEFT_MARGIN,
                    band.origin_y,
                    w_content - self.LEFT_MARGIN,
                    band.height,
                ),
            )
            pygame.draw.rect(
                surface,
                self._axis_bg,
                pygame.Rect(x_start, band.origin_y, self.LEFT_MARGIN, band.height),
            )

        pygame.draw.rect(surface, self._border_color, pygame.Rect(0, 0, width - 1, height - 1), width=1)

    def _header_positions(self, top_origin_y: int) -> dict[str, int]:
        title_x = self.MARGIN + self.LEFT_MARGIN + 10
        label_line = self._label_font.get_linesize()
        ref_label_y = top_origin_y + 10
        forecast_label_y = ref_label_y + label_line + 6
        gap = 10
        return {
            "x": title_x,
            "reference_label_y": ref_label_y,
            "forecast_label_y": forecast_label_y,
            "gap": gap,
            "value_x": title_x + self._label_font.size(self.REFERENCE_LABEL)[0] + gap,
        }

    def _draw_layout(self, surface: pygame.Surface, width: int, height: int, ref_time_str: str = "") -> None:
        bands = self._graph_bands(height)
        top_origin_y = bands.time_graph.origin_y
        bottom_origin_y = bands.speed_graph.origin_y
        bottom_h = bands.speed_graph.height

        self._draw_graph_layout(surface, width, top_origin_y, bands.time_graph.height, self.TIME_SCALE, "s", is_int=False)
        self._draw_abs_graph_layout(surface, width, bottom_origin_y, bottom_h, self.speed_scale_max, "km/h")
        self._draw_delta_bar_track(surface, width, bands.time_bar)
        self._draw_delta_bar_track(surface, width, bands.speed_bar)

        header = self._header_positions(top_origin_y)
        reference_time = ref_time_str if ref_time_str else "--"
        self._draw_text(surface, self.REFERENCE_LABEL, (header["x"], header["reference_label_y"]), self._time_color, self._label_font, anchor="nw")
        self._draw_text(surface, reference_time, (header["value_x"], header["reference_label_y"]), self._time_color, self._title_font, anchor="nw")
        forecast_label = "FORECAST"
        self._draw_text(surface, forecast_label, (header["x"], header["forecast_label_y"]), self._time_color, self._label_font, anchor="nw")

        footer_text = f"SPEED"
        self._draw_text(surface, footer_text, (header["x"], bottom_origin_y + 10), self._speed_color, self._label_font, anchor="nw")

        t_span = self.window_dist + self.future_dist
        if t_span > 0:
            ratio = self.window_dist / t_span
            available_width = width - 2 * self.MARGIN - self.LEFT_MARGIN
            x_start = self.MARGIN + self.LEFT_MARGIN
            now_x = x_start + ratio * available_width
            pygame.draw.line(surface, self._grid_color, (now_x, top_origin_y), (now_x, bottom_origin_y + bottom_h), width=1)
            self._draw_text(surface, "HERE →", (now_x - 5, bottom_origin_y + bottom_h - 15), self._text_color, self._label_font, anchor="se")

    @staticmethod
    def _segment_has_time(acc: Optional[dict]) -> bool:
        """True when a segment accumulator holds a usable averaged time."""
        return (
            acc is not None
            and acc.get("time_count", 0) > 0
            and acc.get("time_avg") is not None
        )

    def _compute_forecast_time(self) -> Optional[float]:
        if self._reference_lap_time_s is None:
            return None
        if self._segment_count <= 0 or not self._segment_accumulators:
            return None
        if self._hold_forecast_until_frame:
            if self._frames_on_lap < 3:
                return self._last_forecast_time
            self._hold_forecast_until_frame = False

        # Ascending, so the last entry is the furthest segment reached and the one
        # before it carries the delta to extrapolate from.
        timed_segments = [
            seg_idx
            for seg_idx in range(self._segment_count)
            if self._segment_has_time(self._segment_accumulators.get(seg_idx))
        ]
        if len(timed_segments) < 2:
            return None

        done_segments = len(timed_segments) - 1
        delta_time = self._segment_accumulators[timed_segments[-2]]["time_avg"]
        if not math.isfinite(delta_time):
            return None
        scale = self._segment_count / done_segments
        forecast_time = self._reference_lap_time_s + (delta_time * scale)
        if not math.isfinite(forecast_time) or forecast_time <= 0:
            return None
        self._last_forecast_time = forecast_time
        return forecast_time

    def _draw_forecast_time(self, surface: pygame.Surface, height: int) -> None:
        header = self._header_positions(self._graph_bands(height).time_graph.origin_y)
        forecast_time = self._compute_forecast_time()
        forecast_text = self._format_time(forecast_time) if forecast_time is not None else "--"
        self._draw_text(surface, forecast_text, (header["value_x"], header["forecast_label_y"]), self._time_color, self._title_font, anchor="nw")

    def _draw_graph_layout(self, surface: pygame.Surface, width: int, origin_y: int, height: int, scale: float, unit: str, is_int: bool) -> None:
        center_y = origin_y + height // 2
        half_h = max(1.0, height / 2.0)
        y_scale_factor = (half_h * 0.9)

        line_start_x = self.MARGIN + self.LEFT_MARGIN
        line_end_x = width - self.MARGIN
        text_x = self.MARGIN + self.LEFT_MARGIN - 5

        pygame.draw.line(surface, self._axis_color, (line_start_x, center_y), (line_end_x, center_y), width=1)

        zero_label = "+0 km/h" if is_int else "+0.0 s"
        self._draw_text(surface, zero_label, (text_x, center_y), self._text_color, self._axis_label_font, anchor="e")

        steps = [0.5, 1.0]
        for step in steps:
            val = scale * step
            px_offset = step * y_scale_factor

            y_pos = center_y - px_offset
            label_pos = f"+{int(val)} {unit}" if is_int else f"+{val:.1f} {unit}"
            pygame.draw.line(surface, self._grid_color, (line_start_x, y_pos), (line_end_x, y_pos), width=1)
            self._draw_text(surface, label_pos, (text_x, y_pos), self._text_color, self._axis_label_font, anchor="e")

            y_neg = center_y + px_offset
            label_neg = f"-{int(val)} {unit}" if is_int else f"-{val:.1f} {unit}"
            pygame.draw.line(surface, self._grid_color, (line_start_x, y_neg), (line_end_x, y_neg), width=1)
            self._draw_text(surface, label_neg, (text_x, y_neg), self._text_color, self._axis_label_font, anchor="e")

    def _draw_abs_graph_layout(self, surface: pygame.Surface, width: int, origin_y: int, height: int, max_val: float, unit: str) -> None:
        if max_val is None or max_val <= 0:
            raise ValueError(f"Invalid max_val for absolute layout: {max_val}")
        line_start_x = self.MARGIN + self.LEFT_MARGIN
        line_end_x = width - self.MARGIN
        text_x = self.MARGIN + self.LEFT_MARGIN - 5

        h_usable = height * 0.9
        y_bottom = origin_y + height - (height - h_usable) / 2.0
        y_top = origin_y + (height - h_usable) / 2.0

        pygame.draw.line(surface, self._axis_color, (line_start_x, y_bottom), (line_end_x, y_bottom), width=1)
        self._draw_text(surface, f"0 {unit}", (text_x, y_bottom), self._text_color, self._axis_label_font, anchor="e")

        pygame.draw.line(surface, self._grid_color, (line_start_x, y_top), (line_end_x, y_top), width=1)
        self._draw_text(surface, f"{int(max_val)} {unit}", (text_x, y_top), self._text_color, self._axis_label_font, anchor="e")

        steps = [0.25, 0.5, 0.75]
        for step in steps:
            val = max_val * step
            y_pos = y_bottom - (step * h_usable)
            pygame.draw.line(surface, self._grid_color, (line_start_x, y_pos), (line_end_x, y_pos), width=1)
            self._draw_text(surface, f"{int(val)} {unit}", (text_x, y_pos), self._text_color, self._axis_label_font, anchor="e")

    def _bar_track_rect(self, width: int, band: Band) -> pygame.Rect:
        x_start = self.MARGIN + self.LEFT_MARGIN
        return pygame.Rect(
            x_start,
            band.origin_y + (band.height - self.BAR_THICKNESS) // 2,
            width - self.MARGIN - x_start,
            self.BAR_THICKNESS,
        )

    def _draw_delta_bar_track(self, surface: pygame.Surface, width: int, band: Band) -> None:
        """The empty bar: its span is the scale the fill is read against."""
        track = self._bar_track_rect(width, band)
        pygame.draw.rect(surface, self._bar_track_color, track)
        pygame.draw.line(
            surface,
            self._axis_color,
            (track.centerx, track.top),
            (track.centerx, track.bottom - 1),
            width=1,
        )

    @staticmethod
    def _bar_deflection(advantage: float, scale: float, knee: float) -> float:
        """Where an advantage sits on the bar, as a signed fraction of a half.

        Logarithmic mapping: roughly linear up to the knee, compressing above it.
        """
        if scale <= 0:
            raise ValueError(f"Invalid delta bar scale: {scale}")
        if knee <= 0:
            raise ValueError(f"Invalid delta bar knee: {knee}")
        magnitude = min(abs(advantage), scale)
        fraction = math.log1p(magnitude / knee) / math.log1p(scale / knee)
        return math.copysign(fraction, advantage)

    def _draw_delta_bar(
        self,
        surface: pygame.Surface,
        width: int,
        band: Band,
        advantage: Optional[float],
        scale: float,
        knee: float,
        ahead_color: tuple[int, int, int],
        behind_color: tuple[int, int, int],
    ) -> None:
        """Fill the bar from its centre: right when ahead, left when behind."""
        if advantage is None or not math.isfinite(advantage):
            return
        track = self._bar_track_rect(width, band)
        deflection = self._bar_deflection(advantage, scale, knee)
        extent = int(abs(deflection) * (track.width / 2.0))
        if extent < 1:
            return
        ahead = deflection > 0
        pygame.draw.rect(
            surface,
            ahead_color if ahead else behind_color,
            pygame.Rect(
                track.centerx if ahead else track.centerx - extent,
                track.top,
                extent,
                track.height,
            ),
        )

    def _draw_bar_ticks(
        self,
        surface: pygame.Surface,
        width: int,
        band: Band,
        scale: float,
        knee: float,
        ticks: Sequence[float],
    ) -> None:
        """Draw graduations over the fill so a compressed bar stays readable."""
        track = self._bar_track_rect(width, band)
        half = track.width / 2.0
        for value in ticks:
            if value >= scale:
                continue
            offset = int(self._bar_deflection(value, scale, knee) * half)
            if offset < 1:
                continue
            for x in (track.centerx - offset, track.centerx + offset):
                pygame.draw.line(
                    surface, self._axis_color, (x, track.top), (x, track.bottom - 1), width=1
                )

    def _draw_delta_bars(self, surface: pygame.Surface, width: int, height: int) -> None:
        bands = self._graph_bands(height)
        time_scale = self._time_bar_scale()
        speed_scale = self._speed_bar_scale()
        self._draw_delta_bar(
            surface,
            width,
            bands.time_bar,
            self._time_advantage(),
            time_scale,
            self.TIME_BAR_KNEE_S,
            self._time_ahead_color,
            self._time_behind_color,
        )
        self._draw_delta_bar(
            surface,
            width,
            bands.speed_bar,
            self._speed_advantage(),
            speed_scale,
            self.SPEED_BAR_KNEE_KPH,
            self._speed_ahead_color,
            self._speed_behind_color,
        )
        self._draw_bar_ticks(
            surface, width, bands.time_bar, time_scale, self.TIME_BAR_KNEE_S, self.TIME_BAR_TICKS_S
        )
        self._draw_bar_ticks(
            surface,
            width,
            bands.speed_bar,
            speed_scale,
            self.SPEED_BAR_KNEE_KPH,
            self.SPEED_BAR_TICKS_KPH,
        )

    @staticmethod
    def _reference_at_distance(series: Sequence[float], distance: float) -> float:
        """Read a per-segment reference series at an arbitrary distance.

        Each segment's average sits at its midpoint; between midpoints the
        reference is interpolated linearly.
        """
        count = len(series)
        if count <= 0:
            raise ValueError("Reference series is empty")
        position = distance / SEGMENT_LENGTH_M - 0.5
        if position <= 0.0:
            return series[0]
        if position >= count - 1:
            return series[count - 1]
        low = int(position)
        frac = position - low
        return series[low] * (1.0 - frac) + series[low + 1] * frac

    def _observe_bar_signals(
        self, lap_time_rel: float, lap_dist: float, speed_kph: float, delta_time: float
    ) -> None:
        """Feed the delta bars from the frame itself, smoothed by a fixed-time-constant low-pass filter."""
        if speed_kph > self._lap_max_speed_kph:
            self._lap_max_speed_kph = speed_kph
        speed_advantage = speed_kph - self._reference_at_distance(
            self._reference_segment_speed, lap_dist
        )
        time_advantage = -delta_time

        gap = (
            None
            if self._last_bar_signal_time_s is None
            else lap_time_rel - self._last_bar_signal_time_s
        )
        self._last_bar_signal_time_s = lap_time_rel
        if gap is None or gap <= 0.0 or gap > self.BAR_SMOOTHING_RESET_GAP_S:
            self._smoothed_speed_advantage = speed_advantage
            self._smoothed_time_advantage = time_advantage
            return
        alpha = 1.0 - math.exp(-gap / self.BAR_SMOOTHING_TAU_S)
        self._smoothed_speed_advantage += alpha * (
            speed_advantage - self._smoothed_speed_advantage
        )
        self._smoothed_time_advantage += alpha * (
            time_advantage - self._smoothed_time_advantage
        )

    def _speed_advantage(self) -> Optional[float]:
        """Filtered km/h the player carries over the reference; None until a frame is seen."""
        return self._smoothed_speed_advantage

    def _time_advantage(self) -> Optional[float]:
        """Seconds the player holds in hand: the running delta, sign flipped."""
        return self._smoothed_time_advantage

    def _time_bar_scale(self) -> float:
        """Full deflection is half a reference lap, so the bar cannot peg out."""
        if self._reference_lap_time_s is None:
            return self.TIME_SCALE
        return self._reference_lap_time_s / 2.0

    def _speed_bar_scale(self) -> float:
        """Full deflection is the fastest the car has been seen going, with the reference's top speed as floor."""
        scale = self._lap_max_speed_kph
        if self._reference_max_speed_kph is not None:
            scale = max(scale, self._reference_max_speed_kph)
        if scale <= 0:
            return self.SPEED_DELTA_SCALE
        return scale

    def _clear_data(self) -> None:
        self._last_render_context = None
        self._cached_draw_data = None

    def _clear_bar_signals(self) -> None:
        """Drop the filtered bar state so the next lap starts from its own data."""
        self._smoothed_speed_advantage = None
        self._smoothed_time_advantage = None
        self._last_bar_signal_time_s = None
        self._lap_max_speed_kph = 0.0

    def _clear_current_lap_buffers(self) -> None:
        self._clear_bar_signals()
        self._cached_speed_points = []
        self._cached_speed_tc_flags = []
        self._cached_ref_speed_points = []
        self._cached_time_points = []
        self._cached_brake_points = []
        self._cached_player_brake_points = []
        self._cached_player_brake_abs_flags = []

    def _clear_previous_lap_buffers(self) -> None:
        self._prev_speed_points = []
        self._prev_ref_speed_points = []
        self._prev_time_points = []
        self._prev_brake_points = []

    def _init_colors(self) -> None:
        a = self.BACKGROUND_ALPHA
        self._background = (*self._hex_to_rgb("#0b0f19"), a)
        self._axis_bg = (*self._hex_to_rgb("#111620"), a)
        self._time_bg = (*self._hex_to_rgb("#0d1b26"), a)
        self._speed_bg = (*self._hex_to_rgb("#0d2016"), a)
        self._border_color = self._hex_to_rgb("#2c3b4b")
        self._axis_color = self._hex_to_rgb("#3f5466")
        self._grid_color = self._hex_to_rgb("#1f2a33")
        self._speed_color = self._hex_to_rgb("#5bd48b")
        self._ref_speed_color = self._hex_to_rgb("#888888")
        self._time_color = self._hex_to_rgb("#6bd3ff")
        self._text_color = self._hex_to_rgb("#a9b7c6")

        self._speed_color_muted = self._hex_to_rgb("#2b6642")
        self._ref_speed_color_muted = self._hex_to_rgb("#444444")
        self._time_color_muted = self._hex_to_rgb("#32637a")

        self._brake_color = self._hex_to_rgb("#aa2222")
        self._brake_color_muted = self._hex_to_rgb("#550000")
        self._player_brake_color = self._hex_to_rgb("#ff0000")
        # Shared ABS/TC intervention highlight; same yellow family as _overlay_min_color.
        self._aid_active_color = self._hex_to_rgb("#ffd447")

        # Delta bars: one hue pair per graph so a glance at the colour alone
        # says which quantity is being read, lime and purple meaning faster.
        self._bar_track_color = (*self._hex_to_rgb("#101822"), a)
        self._speed_ahead_color = self._hex_to_rgb("#a8ff3c")
        self._speed_behind_color = self._hex_to_rgb("#ff4d4d")
        self._time_ahead_color = self._hex_to_rgb("#b06bff")
        self._time_behind_color = self._hex_to_rgb("#ff9a3c")

        self._overlay_entry_color = self._hex_to_rgb("#ff4d4d")
        self._overlay_min_color = self._hex_to_rgb("#ffd447")
        self._overlay_exit_color = self._hex_to_rgb("#4dff88")
        # Dim: the brackets group the numbers, they are not data themselves.
        self._bracket_color = self._hex_to_rgb("#8a8a94")

        # Phase markers keep the corner's own colour scale: braking red through
        # apex yellow to exit green, with acceleration blue once the car is
        # straight and the corner is over.
        self.PHASE_MARK_COLORS = {
            MARK_BRAKING: self._overlay_entry_color,
            MARK_ENTRY: self._overlay_min_color,
            MARK_EXIT: self._overlay_exit_color,
            MARK_ACCELERATION: self._hex_to_rgb("#4dd2ff"),
        }

    def _init_fonts(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        base_font_size = 14
        axis_label_size = 12
        overlay_number_size = 15
        self._font = pygame.font.SysFont("Segoe UI", base_font_size)
        self._label_font = pygame.font.SysFont("Segoe UI", base_font_size)
        self._axis_label_font = pygame.font.SysFont("Segoe UI", axis_label_size)
        self._title_font = pygame.font.SysFont("Segoe UI", base_font_size, bold=True)
        self._overlay_number_font = pygame.font.SysFont("Segoe UI", overlay_number_size, bold=True)

    def _reset_cached_series(self) -> None:
        self._clear_current_lap_buffers()
        self._clear_previous_lap_buffers()
        self._segment_accumulators = {}
        self._segment_count = 0
        self._read_lap = None
        self._reference_segment_speed = []
        self._reference_segment_time = []
        self._reference_segment_brake = []
        self._reference_cache_lap = None
        self._current_latest_distance = None
        self._reference_lap_time_s = None
        self._reference_max_speed_kph = None
        self._last_forecast_time = None
        self._hold_forecast_until_frame = False
        self._frames_on_lap = 0
        self._cached_draw_data = None

    @staticmethod
    def _fresh_segment_accumulator() -> dict:
        return {
            "speed_sum": 0.0,
            "speed_count": 0,
            "speed_avg": None,
            "time_sum": 0.0,
            "time_count": 0,
            "time_avg": None,
            "brake_sum": 0.0,
            "brake_count": 0,
            "brake_avg": None,
            "abs_any": False,
            "tc_any": False,
            "last_distance": None,
        }

    def _reset_segment_accumulators(self) -> None:
        # The segment delta report and ledger read these accumulators, so wipe
        # them together when the lap retires.
        self._active_benchmark = None
        self._pending_group_start = None
        self._completed_span = None
        self._segment_delta_report = None
        self._lap_delta_ledger = LapDeltaLedger(
            self._segment_count, self._segment_cumulative_delta
        )
        if self._segment_count <= 0:
            self._segment_accumulators = {}
            return
        self._segment_accumulators = {
            idx: self._fresh_segment_accumulator() for idx in range(self._segment_count)
        }

    def _retire_lap(self, last_lap_len: float) -> None:
        """Account for the finished lap before resetting accumulators, then hand the graph to the next lap."""
        lap_delta = self._lap_running_delta()
        if lap_delta is not None:
            self._lap_delta_ledger.account(lap_delta)
        self._hold_forecast_until_frame = True
        self._promote_cached_to_previous(last_lap_len)
        self._reset_segment_accumulators()
        self._clear_current_lap_buffers()
        self._frames_on_lap = 0

    def _lap_running_delta(self) -> Optional[float]:
        """The running delta at the furthest point the lap reached, or None when nothing is measurable."""
        if self._current_latest_distance is None or self._segment_count <= 0:
            return None
        return self._segment_cumulative_delta(
            self._clamp_segment_index(
                int(self._current_latest_distance / SEGMENT_LENGTH_M)
            )
        )

    def _clamp_segment_index(self, seg_idx: int) -> int:
        if self._segment_count <= 0:
            raise ValueError("Segment cache not initialized")
        if seg_idx < 0:
            raise ValueError(f"Segment index out of bounds: {seg_idx}")
        if seg_idx >= self._segment_count:
            return self._segment_count - 1
        return seg_idx

    def _zero_segment_accumulator(self, seg_idx: int) -> None:
        if self._segment_count <= 0:
            raise ValueError("Segment cache not initialized")
        if seg_idx < 0 or seg_idx >= self._segment_count:
            raise ValueError(f"Segment index out of bounds: {seg_idx}")
        acc = self._segment_accumulators.get(seg_idx)
        if acc is None:
            raise ValueError(f"Missing segment accumulator for index {seg_idx}")
        acc.clear()
        acc.update(self._fresh_segment_accumulator())



    def _ensure_reference_segment_cache(self, reference_lap: "SegmentedLap") -> None:
        ref_segments = getattr(reference_lap, "segments", None)
        if not ref_segments:
            raise ValueError("Reference lap has no segments")
        num_segments = len(ref_segments)
        if num_segments <= 0:
            raise ValueError("Reference lap has no segments")
        if (
            self._reference_cache_lap is reference_lap
            and self._segment_count == num_segments
            and self._reference_segment_speed
        ):
            return

        self._reference_cache_lap = reference_lap
        self._reference_curve_model = None
        self._segment_count = num_segments
        self._reference_segment_speed = []
        self._reference_segment_time = []
        self._reference_segment_brake = []
        for idx, seg in enumerate(ref_segments):
            if seg is None:
                raise ValueError(f"Missing reference segment for index {idx}")
            samples = getattr(seg, "samples", None)
            if samples is None or samples <= 0:
                raise ValueError(f"Reference segment {idx} has no samples")
            speed = getattr(seg, "speed", None)
            elapsed_time = getattr(seg, "elapsed_time", None)
            brake = getattr(seg, "brake", None)
            if speed is None:
                raise ValueError(f"Reference segment {idx} missing speed")
            if elapsed_time is None:
                raise ValueError(f"Reference segment {idx} missing elapsed_time")
            if brake is None:
                raise ValueError(f"Reference segment {idx} missing brake")
            if not math.isfinite(speed):
                raise ValueError(f"Reference segment {idx} non-finite speed: {speed}")
            if not math.isfinite(elapsed_time):
                raise ValueError(f"Reference segment {idx} non-finite elapsed_time: {elapsed_time}")
            if not math.isfinite(brake):
                raise ValueError(f"Reference segment {idx} non-finite brake: {brake}")
            if speed < 0:
                raise ValueError(f"Reference segment {idx} negative speed: {speed}")
            if elapsed_time < 0:
                raise ValueError(f"Reference segment {idx} negative elapsed_time: {elapsed_time}")
            if brake < 0:
                raise ValueError(f"Reference segment {idx} negative brake: {brake}")
            self._reference_segment_speed.append(speed)
            self._reference_segment_time.append(elapsed_time / 1000.0)
            self._reference_segment_brake.append(brake)

        self._reset_segment_accumulators()
        self._clear_current_lap_buffers()
        self._clear_previous_lap_buffers()
        self._current_latest_distance = None
        self._read_lap = None
        self._last_forecast_time = None
        self._hold_forecast_until_frame = False
        self._frames_on_lap = 0

    def _take_new_frames(self, player_lap: "PlayerTelemetryLap") -> None:
        """Take the frames appended to the lap since the last update; a lap not read before, from its start."""
        frames = player_lap.frames
        # Read once: the tracking thread keeps appending, and the frames taken
        # must be exactly the ones counted as read.
        frame_count = len(frames)
        if frame_count == 0:
            raise ValueError("No frames available for player")
        if player_lap is self._read_lap:
            start_index = self._last_processed_frame_index
        else:
            start_index = 0
            if frame_count > 1:
                f0 = frames[0]
                f1 = frames[1]
                if f0.speed_kph is None or f1.speed_kph is None:
                    raise ValueError("Missing speed_kph in initial frames")
                if f0.speed_kph < 1.0 and f1.speed_kph > 20.0:
                    start_index = 1
        self._take_frames(frames, start_index, frame_count)
        self._read_lap = player_lap
        self._last_processed_frame_index = frame_count

    def _take_frames(
        self, frames: Sequence["PlayerTelemetry"], start_index: int, end_index: int
    ) -> None:
        """Add frames to the graph's lap, retiring it at the frame that crosses the line.

        A frame more than a segment behind the previous one is back over the line.
        """
        for i in range(start_index, end_index):
            frame = frames[i]
            if frame.time_from_lap_start_ms is None:
                raise ValueError("Missing time_from_lap_start_ms in telemetry frame")
            if frame.speed_kph is None:
                raise ValueError("Missing speed_kph in telemetry frame")
            if frame.lap_distance_meters is None:
                raise ValueError("Missing lap_distance_meters in telemetry frame")
            if not math.isfinite(frame.time_from_lap_start_ms):
                raise ValueError(f"Non-finite time_from_lap_start_ms: {frame.time_from_lap_start_ms}")
            if not math.isfinite(frame.lap_distance_meters):
                raise ValueError(f"Non-finite lap_distance_meters: {frame.lap_distance_meters}")
            if frame.lap_distance_meters < 0:
                raise ValueError(f"Negative lap_distance_meters: {frame.lap_distance_meters}")
            if not math.isfinite(frame.speed_kph):
                raise ValueError(f"Non-finite speed_kph: {frame.speed_kph}")
            if frame.speed_kph < 0:
                raise ValueError(f"Negative speed_kph: {frame.speed_kph}")
            if frame.time_from_lap_start_ms < 0:
                raise ValueError(f"Negative time_from_lap_start_ms: {frame.time_from_lap_start_ms}")

            lap_time_rel = frame.time_from_lap_start_ms / 1000.0
            lap_dist = frame.lap_distance_meters
            if self._current_latest_distance is not None and lap_dist + SEGMENT_LENGTH_M < self._current_latest_distance:
                self._retire_lap(self._current_latest_distance)
            seg_idx = self._clamp_segment_index(
                int(lap_dist / SEGMENT_LENGTH_M)
            )

            ref_time = self._reference_at_distance(self._reference_segment_time, lap_dist)
            delta_time = lap_time_rel - ref_time
            if seg_idx == 0:
                delta_time = 0.0
            self._observe_bar_signals(lap_time_rel, lap_dist, frame.speed_kph, delta_time)

            acc = self._segment_accumulators.get(seg_idx)
            if acc is None:
                raise ValueError(f"Missing segment accumulator for index {seg_idx}")
            acc["speed_sum"] += frame.speed_kph
            acc["speed_count"] += 1
            acc["time_sum"] += delta_time
            acc["time_count"] += 1
            acc["speed_avg"] = acc["speed_sum"] / acc["speed_count"]
            acc["time_avg"] = acc["time_sum"] / acc["time_count"]
            if frame.brake is not None:
                if not math.isfinite(frame.brake):
                    raise ValueError(f"Non-finite brake: {frame.brake}")
                if frame.brake < 0:
                    raise ValueError(f"Negative brake: {frame.brake}")
                acc["brake_sum"] += frame.brake
                acc["brake_count"] += 1
                acc["brake_avg"] = acc["brake_sum"] / acc["brake_count"]
            if frame.abs_active:
                acc["abs_any"] = True
            if frame.tc_active:
                acc["tc_any"] = True
            acc["last_distance"] = lap_dist
            self._current_latest_distance = lap_dist
            self._frames_on_lap += 1



    def _build_series_points(
        self,
        current_segment_index: int,
        latest_distance: float,
    ) -> tuple[
        list[tuple[float, float]],
        list[bool],
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[bool],
    ]:
        if self._segment_count <= 0:
            raise ValueError("Segment cache not initialized")
        current_segment_index = self._clamp_segment_index(current_segment_index)

        speed_points: list[tuple[float, float]] = []
        speed_tc_flags: list[bool] = []
        time_points: list[tuple[float, float]] = []
        ref_speed_points: list[tuple[float, float]] = []
        brake_points: list[tuple[float, float]] = []
        player_brake_points: list[tuple[float, float]] = []
        player_brake_abs_flags: list[bool] = []
        for seg_idx in range(current_segment_index + 1):
            acc = self._segment_accumulators.get(seg_idx)
            if acc is None:
                raise ValueError(f"Missing segment accumulator for index {seg_idx}")
            dist = acc["last_distance"]
            if dist is None:
                continue
            speed_avg = acc["speed_avg"]
            if speed_avg is not None:
                if not math.isfinite(speed_avg):
                    raise ValueError(f"Non-finite speed average for segment {seg_idx}: {speed_avg}")
                speed_points.append((dist, speed_avg))
                speed_tc_flags.append(acc["tc_any"])
            time_avg = acc["time_avg"]
            if time_avg is not None:
                if not math.isfinite(time_avg):
                    raise ValueError(f"Non-finite time average for segment {seg_idx}: {time_avg}")
                time_points.append((dist, time_avg))
            brake_avg = acc["brake_avg"]
            if brake_avg is not None:
                if not math.isfinite(brake_avg):
                    raise ValueError(f"Non-finite brake average for segment {seg_idx}: {brake_avg}")
                player_brake_points.append((dist, brake_avg))
                player_brake_abs_flags.append(acc["abs_any"])
            ref_speed_points.append((dist, self._reference_segment_speed[seg_idx]))
            brake_points.append((dist, self._reference_segment_brake[seg_idx]))

        accumulated_dist = 0.0
        seg_idx = current_segment_index + 1
        while accumulated_dist < self.future_dist:
            actual_idx = seg_idx % self._segment_count
            future_d = latest_distance + accumulated_dist + SEGMENT_LENGTH_M
            ref_speed_points.append((future_d, self._reference_segment_speed[actual_idx]))
            brake_points.append((future_d, self._reference_segment_brake[actual_idx]))
            accumulated_dist += SEGMENT_LENGTH_M
            seg_idx += 1
            if accumulated_dist > self.future_dist * 1.5:
                break

        return (
            speed_points,
            speed_tc_flags,
            time_points,
            ref_speed_points,
            brake_points,
            player_brake_points,
            player_brake_abs_flags,
        )

    def _draw_series_points(self, surface: pygame.Surface, points: Optional[list[tuple[float, float]]], color: tuple[int, int, int], width_px: int = 2) -> None:
        if points and len(points) >= 2:
            pygame.draw.lines(surface, color, False, points, width_px)

    @staticmethod
    def _split_flag_runs(
        points: Sequence[Tuple[float, float]],
        flags: Sequence[bool],
    ) -> list[tuple[bool, list[tuple[float, float]]]]:
        """Split an index-aligned series into runs of constant flag, sharing endpoints for continuity."""
        if len(points) != len(flags):
            raise ValueError(f"Series/flag length mismatch: {len(points)} points vs {len(flags)} flags")
        runs: list[tuple[bool, list[tuple[float, float]]]] = []
        for point, flag in zip(points, flags):
            if runs and runs[-1][0] == flag:
                runs[-1][1].append(point)
            else:
                run_points = [runs[-1][1][-1]] if runs else []
                run_points.append(point)
                runs.append((flag, run_points))
        return runs

    def _build_draw_cache(self, width: int, height: int, latest_distance: float) -> dict:
        if latest_distance is None or not math.isfinite(latest_distance):
            raise ValueError(f"Invalid latest_distance for render cache: {latest_distance}")
        t_span = self.window_dist + self.future_dist
        if t_span <= 0:
            raise ValueError("window_dist + future_dist must be positive")

        t_min = latest_distance - self.window_dist
        bands = self._graph_bands(height)
        top_origin_y = bands.time_graph.origin_y
        top_h = bands.time_graph.height
        bottom_origin_y = bands.speed_graph.origin_y
        bottom_h = bands.speed_graph.height

        context = {
            "t_min": t_min,
            "t_span": t_span,
            "bands": bands,
            "latest_distance": latest_distance,
        }

        def coords_to_points(coords: list[float]) -> list[tuple[float, float]]:
            if len(coords) < 4:
                return []
            return [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]

        def build_points(points: Optional[Sequence[Tuple[float, float]]], mode: str) -> list[tuple[float, float]]:
            if not points:
                return []
            if mode == "abs":
                coords = self._series_coords_abs(points, t_min, t_span, width, bottom_origin_y, bottom_h, self.speed_scale_max)
            elif mode == "delta":
                coords = self._series_coords(points, t_min, t_span, width, top_origin_y, top_h, self.TIME_SCALE)
            elif mode == "ratio":
                coords = self._series_coords_01(points, t_min, t_span, width, bottom_origin_y, bottom_h)
            else:
                raise ValueError(f"Unknown series coord mode: {mode}")
            return coords_to_points(coords)

        def build_flagged_runs(
            series: Sequence[Tuple[float, float]],
            flags: Sequence[bool],
            mode: str,
        ) -> list[tuple[bool, list[tuple[float, float]]]]:
            return [
                (flag, build_points(run_points, mode))
                for flag, run_points in self._split_flag_runs(series, flags)
            ]

        points = {
            "prev_brake": build_points(self._prev_brake_points, "ratio"),
            "brake": build_points(self._cached_brake_points, "ratio"),
            "player_brake_runs": build_flagged_runs(
                self._cached_player_brake_points, self._cached_player_brake_abs_flags, "ratio"
            ),
            "prev_time": build_points(self._prev_time_points, "delta"),
            "prev_ref_speed": build_points(self._prev_ref_speed_points, "abs"),
            "prev_speed": build_points(self._prev_speed_points, "abs"),
            "time": build_points(self._cached_time_points, "delta"),
            "ref_speed": build_points(self._cached_ref_speed_points, "abs"),
            "speed_runs": build_flagged_runs(
                self._cached_speed_points, self._cached_speed_tc_flags, "abs"
            ),
        }

        return {
            "width": width,
            "height": height,
            "latest_distance": latest_distance,
            "speed_scale_max": self.speed_scale_max,
            "t_span": t_span,
            "context": context,
            "points": points,
        }

    def _draw_cached_data(self, surface: pygame.Surface, width: int, height: int) -> None:
        latest_distance = self._current_latest_distance
        if latest_distance is None:
            raise ValueError("latest_distance is required for cached render")
        cache = self._cached_draw_data
        if (
            cache is None
            or cache.get("width") != width
            or cache.get("height") != height
            or cache.get("latest_distance") != latest_distance
            or cache.get("speed_scale_max") != self.speed_scale_max
            or cache.get("t_span") != (self.window_dist + self.future_dist)
        ):
            cache = self._build_draw_cache(width, height, latest_distance)
            self._cached_draw_data = cache

        self._last_render_context = cache["context"]
        points = cache["points"]

        def draw_flagged_runs(
            runs: list[tuple[bool, list[tuple[float, float]]]],
            base_color: tuple[int, int, int],
        ) -> None:
            for flag, run_points in runs:
                color = self._aid_active_color if flag else base_color
                self._draw_series_points(surface, run_points, color)

        self._draw_series_points(surface, points.get("prev_brake"), self._brake_color_muted)
        self._draw_series_points(surface, points.get("brake"), self._brake_color)
        draw_flagged_runs(points["player_brake_runs"], self._player_brake_color)
        self._draw_series_points(surface, points.get("prev_time"), self._time_color_muted)
        self._draw_series_points(surface, points.get("prev_ref_speed"), self._ref_speed_color_muted)
        self._draw_series_points(surface, points.get("prev_speed"), self._speed_color_muted)
        self._draw_series_points(surface, points.get("time"), self._time_color)
        self._draw_series_points(surface, points.get("ref_speed"), self._ref_speed_color)
        draw_flagged_runs(points["speed_runs"], self._speed_color)

    def set_track_info(self, track_info: "SegmentedTrack") -> None:
        if track_info is None:
            raise ValueError("track_info is required")
        self._track_info = track_info

    def _apply_anchor(self, rect: pygame.Rect, x: float, y: float, anchor: str) -> pygame.Rect:
        new_rect = rect.copy()
        if anchor in ("nw", "w", "sw"):
            new_rect.x = int(x)
        elif anchor in ("n", "center", "s"):
            new_rect.centerx = int(x)
        else:  # e variants
            new_rect.right = int(x)

        if anchor in ("nw", "n", "ne"):
            new_rect.y = int(y)
        elif anchor in ("w", "center", "e"):
            new_rect.centery = int(y)
        else:  # south
            new_rect.bottom = int(y)
        return new_rect

    def _draw_text(
        self,
        surface: pygame.Surface,
        text: str,
        pos: Tuple[float, float],
        color: tuple[int, int, int],
        font: pygame.font.Font,
        anchor: str = "nw",
    ) -> pygame.Rect:
        text_surface = font.render(text, True, color)
        rect = text_surface.get_rect()
        rect = self._apply_anchor(rect, pos[0], pos[1], anchor)
        surface.blit(text_surface, rect)
        return rect

    def _segment_cumulative_delta(self, segment_index: int) -> Optional[float]:
        """Player's running delta to the reference at a segment, None if undriven."""
        acc = self._segment_accumulators.get(segment_index)
        if acc is None or not acc["time_count"]:
            return None
        return acc["time_avg"]

    def _segment_player_speed(self, segment_index: int) -> Optional[float]:
        acc = self._segment_accumulators.get(segment_index)
        if acc is None or not acc["speed_count"]:
            return None
        return acc["speed_avg"]

    def _update_segment_delta_report(
        self, reference_lap: "SegmentedLap", latest_distance: float
    ) -> None:
        """Latch the sequence report once the driver crosses out of a sequence, holding it down the straight."""
        self._build_completed_span(reference_lap, latest_distance)

        benchmark = reference_lap.get_sector_benchmark_at_distance(latest_distance)
        if benchmark is None:
            return
        if benchmark is self._active_benchmark:
            self._retire_report_after_entry(benchmark, latest_distance)
            return
        completed = self._active_benchmark
        self._active_benchmark = benchmark
        if completed is None:
            return

        start = self._pending_group_start or braking_point(completed.segments)
        if start is None:
            return
        span = sequence_span(start, self._segment_count)
        if span.segments[-1].index != completed.sector_end.index:
            # This corner is chained to the next one; the driver has not
            # finished the sequence, so there is nothing to report yet.
            self._pending_group_start = start
            return
        self._pending_group_start = None
        self._completed_span = span
        # Costs nothing when the driver is still on the span's last segment,
        # and spares a tick's wait when the frame already puts them past it.
        self._build_completed_span(reference_lap, latest_distance)

    def _build_completed_span(
        self, reference_lap: "SegmentedLap", latest_distance: float
    ) -> None:
        """Report a finished span once its last segment stops taking frames, when its mean is whole."""
        if self._completed_span is None:
            return
        span_end = self._completed_span.segments[-1].index
        if self._clamp_segment_index(int(latest_distance / SEGMENT_LENGTH_M)) == span_end:
            return

        span = self._completed_span
        self._completed_span = None
        self._segment_delta_report = build_segment_delta_report(
            span=span,
            cumulative_delta=self._segment_cumulative_delta,
            player_speed_kph=self._segment_player_speed,
            curve_model=self._ensure_reference_curve_model(reference_lap),
        )
        if self._segment_delta_report is not None:
            self._lap_delta_ledger.record(self._segment_delta_report)

    def _retire_report_after_entry(
        self, benchmark: "SectorBenchmark", latest_distance: float
    ) -> None:
        """Blank the strip once the driver is through the next corner's entry, so updates are visible."""
        if self._segment_delta_report is None:
            return
        segment_index = int(latest_distance / SEGMENT_LENGTH_M)
        entry_end = benchmark.corner_stack_start_idx
        for offset, segment in enumerate(benchmark.segments):
            if segment.phase in (PHASE_BRAKING, PHASE_ENTRY):
                entry_end = offset
        for offset, segment in enumerate(benchmark.segments):
            if segment.index == segment_index:
                if offset > entry_end:
                    self._segment_delta_report = None
                return

    def _ensure_reference_curve_model(
        self, reference_lap: "SegmentedLap"
    ) -> InputCurveModel:
        """This car's acceleration curve, fitted once per reference lap on first use."""
        if self._reference_curve_model is None:
            self._reference_curve_model = build_input_curve_model(
                list(reference_lap.segments)
            )
        return self._reference_curve_model

    def _delta_color(self, delta_s: float) -> tuple[int, int, int]:
        return self._overlay_exit_color if delta_s < 0 else self._overlay_entry_color

    def _draw_phase_mark(
        self,
        surface: pygame.Surface,
        mark: str,
        x: float,
        baseline_y: float,
        filled: bool = True,
    ) -> float:
        """Draw one phase marker as a triangle; returns its right edge.

        Drawn because the font lacks distinct triangle glyphs; hollow marks a forecast.
        """
        size = self.PHASE_MARK_SIZE
        left = x
        top = baseline_y - size - 2
        right = left + size
        bottom = top + size
        middle_y = top + size / 2
        middle_x = left + size / 2
        points = {
            MARK_BRAKING: [(right, top), (right, bottom), (left, middle_y)],
            MARK_ENTRY: [(left, top), (right, top), (middle_x, bottom)],
            MARK_EXIT: [(left, bottom), (right, bottom), (middle_x, top)],
            MARK_ACCELERATION: [(left, top), (left, bottom), (right, middle_y)],
        }.get(mark)
        if points is None:
            raise ValueError(f"Unknown phase mark: {mark}")
        pygame.draw.polygon(
            surface, self.PHASE_MARK_COLORS[mark], points, 0 if filled else 1
        )
        return right

    def _draw_segment_delta_overlay(self, surface: pygame.Surface) -> None:
        """Per-phase time deltas for the sequence just finished, plus the straight."""
        report = self._segment_delta_report
        if report is None or not self._last_render_context:
            return

        y_pos = self._last_render_context["bands"].footer.bottom - 4
        x_pos = self.MARGIN + 4

        def draw_text(
            text: str,
            color: tuple[int, int, int],
            x: float,
            font: Optional[pygame.font.Font] = None,
            gap: int = 8,
        ) -> float:
            resolved_font = font or self._label_font
            rect = self._draw_text(surface, text, (x, y_pos), color, resolved_font, anchor="sw")
            return (rect.right if rect else x) + gap

        # The sequence total leads: one number for whether the corner as a
        # whole, straight included, was worth anything.
        total = report.total_delta_s
        x_pos = draw_text("(", self._text_color, x_pos, gap=2)
        x_pos = draw_text(
            f"{total:+.2f}s", self._delta_color(total), x_pos, self._overlay_number_font, gap=2
        )
        x_pos = draw_text(")", self._text_color, x_pos, gap=14)

        # Brackets only once there is more than one corner to tell apart;
        # around a lone corner they would be noise.
        bracketed = report.corner_count > 1

        for group in report.groups:
            if bracketed and group.is_corner:
                x_pos = draw_text("[", self._bracket_color, x_pos, gap=6)
            for run in group.runs:
                x_pos = self._draw_phase_mark(surface, run.mark, x_pos, y_pos) + 4
                x_pos = draw_text(
                    f"{run.delta_s:+.2f}",
                    self._delta_color(run.delta_s),
                    x_pos,
                    self._overlay_number_font,
                    gap=12,
                )
            if bracketed and group.is_corner:
                x_pos = draw_text("]", self._bracket_color, x_pos - 6, gap=14)

        straight = report.straight
        if straight is None:
            return
        # Marked by its icon alone: the straight is always last and the label
        # only crowded a line the driver reads at speed. Hollow, because this
        # one is forecast from the exit speed rather than measured.
        x_pos = self._draw_phase_mark(
            surface, MARK_ACCELERATION, x_pos + 14, y_pos, filled=False
        ) + 4
        draw_text(
            f"{straight.delta_s:+.2f}",
            self._delta_color(straight.delta_s),
            x_pos,
            self._overlay_number_font,
        )

    def _series_coords_abs(
        self,
        points: Sequence[Tuple[float, float]],
        t_min: float,
        t_span: float,
        width: int,
        origin_y: int,
        height: int,
        max_val: float
    ) -> list[float]:
        if t_span <= 0:
            raise ValueError("t_span must be positive")
        if max_val is None or max_val <= 0:
            raise ValueError(f"Invalid max_val for abs coords: {max_val}")
        coords: list[float] = []
        
        h_usable = height * 0.9
        y_bottom = origin_y + height - (height - h_usable)/2.0
        
        available_width = width - 2 * self.MARGIN - self.LEFT_MARGIN
        x_start = self.MARGIN + self.LEFT_MARGIN

        for t, value in points:
            if t is None or value is None or not math.isfinite(t) or not math.isfinite(value):
                continue
            if t < t_min: continue

            x = x_start + ((t - t_min) / t_span) * available_width
            
            # value is 0..max_val
            y = y_bottom - (value / max_val) * h_usable
            
            coords.extend([x, y])
        return coords

    def _series_coords_01(
        self,
        points: Sequence[Tuple[float, float]],
        t_min: float,
        t_span: float,
        width: int,
        origin_y: int,
        height: int,
    ) -> list[float]:
        if t_span <= 0:
            raise ValueError("t_span must be positive")
        coords: list[float] = []

        min_y = origin_y + 1
        max_y = origin_y + height - 1

        available_width = width - 2 * self.MARGIN - self.LEFT_MARGIN
        x_start = self.MARGIN + self.LEFT_MARGIN

        for t, value in points:
            if t is None or value is None or not math.isfinite(t) or not math.isfinite(value):
                continue
            if t < t_min: continue

            x = x_start + ((t - t_min) / t_span) * available_width

            # value is 0..1
            # 0 -> max_y (bottom), 1 -> min_y (top)
            y = max_y - value * (max_y - min_y)
            y = max(min_y, min(max_y, y))

            coords.extend([x, y])
        return coords

    def _series_coords(
        self,
        points: Sequence[Tuple[float, float]],
        t_min: float,
        t_span: float,
        width: int,
        origin_y: int,
        height: int,
        scale: float,
    ) -> list[float]:
        if t_span <= 0:
            raise ValueError("t_span must be positive")
        if scale is None or scale <= 0:
            raise ValueError(f"Invalid scale for series coords: {scale}")
        coords: list[float] = []
        half_h = max(1.0, height / 2.0)
        y_scale_factor = (half_h * 0.9)
        center_y = origin_y + half_h

        min_y = origin_y + 1  # +1/-1 to keep line inside border
        max_y = origin_y + height - 1

        # Effective graphing area width
        # Width - 2*MARGIN (total padding) - LEFT_MARGIN (axis column)
        available_width = width - 2 * self.MARGIN - self.LEFT_MARGIN
        x_start = self.MARGIN + self.LEFT_MARGIN

        for t, value in points:
            if t is None or value is None or not math.isfinite(t) or not math.isfinite(value):
                continue
            if t < t_min:
                continue

            x = x_start + ((t - t_min) / t_span) * available_width
            
            raw_y = center_y - (value / scale) * y_scale_factor
            y = max(min_y, min(max_y, raw_y))

            coords.extend([x, y])
        return coords

    def _promote_cached_to_previous(self, last_lap_len: float) -> None:
        """Build previous-lap series aligned to segment indices, with missing segments as NaN."""
        if last_lap_len <= 0:
            self._clear_previous_lap_buffers()
            return

        def clamp_and_index(points: list[tuple[float, float]]) -> dict[int, float]:
            indexed: dict[int, float] = {}
            for dist, value in points:
                if dist is None or value is None:
                    continue
                if not math.isfinite(dist) or not math.isfinite(value):
                    continue
                if dist > last_lap_len:
                    continue  # drop future projection samples
                seg_idx = int(dist / SEGMENT_LENGTH_M)
                indexed[seg_idx] = value
            return indexed

        speed_by_idx = clamp_and_index(self._cached_speed_points)
        ref_speed_by_idx = clamp_and_index(self._cached_ref_speed_points)
        time_by_idx = clamp_and_index(self._cached_time_points)
        brake_by_idx = clamp_and_index(self._cached_brake_points)
        max_seg_idx = int(math.ceil(last_lap_len / SEGMENT_LENGTH_M))

        prev_speed_points: list[tuple[float, float]] = []
        prev_ref_speed_points: list[tuple[float, float]] = []
        prev_time_points: list[tuple[float, float]] = []
        prev_brake_points: list[tuple[float, float]] = []

        for seg_idx in range(max_seg_idx + 1):
            dist_for_plot = seg_idx * SEGMENT_LENGTH_M - last_lap_len
            prev_speed_points.append((dist_for_plot, speed_by_idx.get(seg_idx, math.nan)))
            prev_ref_speed_points.append((dist_for_plot, ref_speed_by_idx.get(seg_idx, math.nan)))
            prev_time_points.append((dist_for_plot, time_by_idx.get(seg_idx, math.nan)))
            prev_brake_points.append((dist_for_plot, brake_by_idx.get(seg_idx, math.nan)))

        self._prev_speed_points = prev_speed_points
        self._prev_ref_speed_points = prev_ref_speed_points
        self._prev_time_points = prev_time_points
        self._prev_brake_points = prev_brake_points
