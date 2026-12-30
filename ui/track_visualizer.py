# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import math
from collections.abc import Mapping
from enum import Enum
from typing import Optional, Sequence, Tuple
from uuid import UUID

import pygame

from ui.text_cache import TextCache

from models.session import (
    RaceType,
    SessionDriverEntry,
    SessionFlag,
    SessionStatus,
    SessionType,
    TelemetrySession,
)
from models.telemetry import DriverTelemetry, PlayerTelemetry
from models.core import ControllerDataAccess
from models.track import (
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_END,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    SegmentedLap,
    SegmentedTrack,
)
from models.track.constants import WETNESS_BUCKETS
from models.core.tick_with_driver import ITickWithDriver
from ui.layout import LayoutHelper, PanelRects
from coaching.pit_planner import RaceStrategy
from coaching.session_length import resolve_session_length

logger = logging.getLogger(__name__)

DriverInfo = Mapping[str, DriverTelemetry]

UNRANKED_POSITION = 999

# Shown in place of a session length that is not known yet. LMU resolves the
# scheduled length from an asynchronous REST probe, so a pre-session frame can
# legitimately carry session_total=None for a poll or two.
UNKNOWN_SESSION_TOTAL_TEXT = "--"

# The header countdown is rendered for every discipline, not only races.
SESSION_COUNTDOWN_PREFIX = "SESSION REMAINING"


def _race_order_key(telemetry: DriverTelemetry) -> tuple[int, int]:
    """Sort key for race order: race position (unranked drivers last), then lap number."""
    position = telemetry.race_position if telemetry.race_position is not None else UNRANKED_POSITION
    return (position, telemetry.lap_number or 0)


class TowerViewMode(str, Enum):
    """View modes for the timing tower."""
    LEADERS = "Leaders"
    AROUND_ME = "Around Me"
    BATTLES = "Battles"


class MarkerType(str, Enum):
    """Marker types for driver dots on the map.

    Precedence is decided in _determine_marker_type, not by enum order:
    pit > crashed > yellow > player > class/lap relation.
    """
    PLAYER = "Player"  # The player's own car (white)
    CRASHED = "Crashed"  # Driver is crashed (red)
    YELLOW = "Yellow"  # Yellow flag zone (yellow)
    RACING_WITH = "Racing With"  # Same class, racing (white)
    NOT_RACING_AHEAD = "Not Racing Ahead"  # Different class or lap ahead (gray)
    NOT_RACING_BEHIND = "Not Racing Behind"  # Lap behind (blue)
    PIT = "Pit"  # Driver in pit (dark gray, supersedes red/yellow)
    MUTED = "Muted"  # Default/fallback color


MARKER_COLORS = {
    MarkerType.PLAYER: (230, 230, 230),
    MarkerType.CRASHED: (200, 60, 60),
    MarkerType.YELLOW: (230, 210, 80),
    MarkerType.RACING_WITH: (230, 230, 230),
    MarkerType.NOT_RACING_AHEAD: (140, 140, 140),
    MarkerType.NOT_RACING_BEHIND: (80, 140, 220),
    MarkerType.PIT: (70, 70, 70),
    MarkerType.MUTED: (140, 140, 140),
}

ZOOM_BUBBLE_MIN_WIDTH = 300  # Activate zoom bubble when map panel width < this
ZOOM_BUBBLE_MIN_HEIGHT = 300  # Activate zoom bubble when map panel height < this
ZOOM_BUBBLE_RADIUS = 80  # Radius of zoom bubble in pixels

HEADER_BG = (38, 38, 42)
HEADER_TEXT = (170, 170, 170)
YELLOW_ACCENT = (255, 200, 80)


def _abbreviate_driver_name(name: str) -> str:
    parts = [part for part in name.split() if part]
    if len(parts) < 2:
        return name
    first = parts[0]
    last = parts[-1]
    if not first:
        return name
    return f"{first[0]}. {last}"

def _get_focused_drivers(
    ranked_drivers: list[Tuple[str, DriverTelemetry, int]],
    player_driver_id: str | None,
    max_rows: int,
) -> list[Tuple[str, DriverTelemetry, int]]:
    """Leader plus a window of ranked_drivers centered on the player."""
    if not ranked_drivers:
        return []
        
    if max_rows <= 0:
        return []
        
    leader = ranked_drivers[0]

    if len(ranked_drivers) <= max_rows:
        return ranked_drivers

    others = ranked_drivers[1:]
    slots_available = max_rows - 1
    
    if slots_available <= 0:
        return [leader]
        
    player_index_in_others = -1
    if player_driver_id:
        for i, (did, _, _) in enumerate(others):
            if did == player_driver_id:
                player_index_in_others = i
                break
    
    if player_index_in_others == -1:
        return [leader] + others[:slots_available]
        
    half_window = slots_available // 2

    start_idx = player_index_in_others - half_window
    end_idx = start_idx + slots_available

    if end_idx > len(others):
        end_idx = len(others)
        start_idx = max(0, end_idx - slots_available)
        
    if start_idx < 0:
        start_idx = 0
        end_idx = min(len(others), slots_available)
        
    window = others[start_idx:end_idx]
    return [leader] + window

class TimingTowerRenderer:
    """Renders a timing tower panel showing driver positions and lap data."""
    
    def __init__(
        self,
        font: pygame.font.Font,
        font_small: pygame.font.Font,
    ) -> None:
        if font is None:
            raise ValueError("font is required")
        if font_small is None:
            raise ValueError("font_small is required")
        
        self._font = font
        self._font_small = font_small
        self._text_cache = TextCache()
        self._view_mode = TowerViewMode.LEADERS
        self._leaders_count = 10
        self._pos_width = max(28, self._font_small.size("00")[0] + 6)
        gap_sample = max(
            self._font_small.size("999.999")[0],
            self._font_small.size("99 LAPS")[0],
        )
        self._gap_width = max(60, gap_sample + 8)
    
    def _format_lap_time(self, time_seconds: float | None) -> str:
        """Format lap time from seconds to m:ss.sss."""
        if time_seconds is None:
            return "—"
        if time_seconds <= 0:
            return "—"
        minutes = int(time_seconds // 60)
        remainder = time_seconds - minutes * 60
        return f"{minutes}:{remainder:06.3f}"
    
    def _get_display_name(self, telemetry: object) -> str:
        """Get display name preferring driver_name, falling back to driver_id or car_name."""
        driver_name = getattr(telemetry, "driver_name", None)
        if driver_name:
            return driver_name
        driver_id = getattr(telemetry, "driver_id", None)
        if driver_id:
            return driver_id
        return getattr(telemetry, "car_name", "")

    def _truncate_text(self, text: str, font: pygame.font.Font, max_width: int) -> str:
        if max_width <= 0:
            return ""
        if font.size(text)[0] <= max_width:
            return text
        ellipsis = "..."
        ellipsis_width = font.size(ellipsis)[0]
        if ellipsis_width >= max_width:
            return ellipsis
        trimmed = text
        while trimmed and font.size(trimmed)[0] + ellipsis_width > max_width:
            trimmed = trimmed[:-1]
        return trimmed + ellipsis

    def _fit_driver_name(self, name: str, max_width: int) -> str:
        if max_width <= 0:
            return ""
        if self._font_small.size(name)[0] <= max_width:
            return name
        abbreviated = _abbreviate_driver_name(name)
        if abbreviated != name and self._font_small.size(abbreviated)[0] <= max_width:
            return abbreviated
        return self._truncate_text(abbreviated, self._font_small, max_width)

    def _filter_drivers(
        self,
        drivers: DriverInfo,
        player_driver_id: str | None,
        max_rows: int | None = None,
    ) -> list[Tuple[str, DriverTelemetry, int]]:
        """
        Filter drivers based on the current view mode and assign race ranks.
        
        Args:
            drivers: All driver telemetry data
            player_driver_id: The player's driver ID for Around Me mode
            max_rows: Maximum number of rows to display (None for no limit)
            
        Returns:
            List of (driver_id, telemetry, rank) tuples filtered for the view mode.
            Rank is 1-based index from sorting all drivers by race_position.
        """
        if not drivers:
            return []
        
        driver_list = list(drivers.items())
        
        sorted_all = sorted(
            driver_list,
            key=lambda x: _race_order_key(x[1])
        )

        ranked_drivers = [
            (did, tel, i + 1) 
            for i, (did, tel) in enumerate(sorted_all)
        ]
        
        if self._view_mode == TowerViewMode.LEADERS:
            limit = max_rows if max_rows is not None else self._leaders_count
            return _get_focused_drivers(ranked_drivers, player_driver_id, limit)

        elif self._view_mode == TowerViewMode.AROUND_ME:
            limit = max_rows if max_rows is not None else self._leaders_count
            return _get_focused_drivers(ranked_drivers, player_driver_id, limit)

        
        elif self._view_mode == TowerViewMode.BATTLES:
            if player_driver_id is None or player_driver_id not in drivers:
                sorted_drivers = ranked_drivers
                limit = max_rows if max_rows is not None else self._leaders_count
                return sorted_drivers[:limit]
            
            player_telemetry = drivers[player_driver_id]
            player_dist = player_telemetry.lap_distance_meters
            player_lap = player_telemetry.lap_number
            
            def on_track_distance(telemetry):
                if telemetry.lap_number != player_lap:
                    lap_diff = abs(telemetry.lap_number - player_lap)
                    return lap_diff * OFF_LAP_DISTANCE_PENALTY_M
                return abs(telemetry.lap_distance_meters - player_dist)
            
            sorted_by_distance = sorted(
                ranked_drivers,
                key=lambda x: on_track_distance(x[1])
            )
            
            result = []
            for item in sorted_by_distance:
                result.append(item)
                if len(result) >= BATTLES_ROW_COUNT:
                    break
            return result
        
        limit = max_rows if max_rows is not None else self._leaders_count
        return ranked_drivers[:limit]
    
    def _calculate_gaps(
        self,
        filtered_drivers: list[Tuple[str, object]],
        drivers: DriverInfo,
        player_driver_id: str | None,
        session_info: Optional[TelemetrySession] = None,
    ) -> tuple[dict[str, float], dict[str, int]]:
        """
        Calculate gap to player (preferred) or leader for each driver.
        
        Args:
            filtered_drivers: List of (driver_id, telemetry, rank) tuples
            drivers: All driver telemetry data
            player_driver_id: The player's driver ID for gap calculation
            session_info: Session info to determine gap mode (Best Lap for non-Race)
            
        Returns:
            Tuple of gap and lap-difference dictionaries
        """
        gaps: dict[str, float] = {}
        lap_diffs: dict[str, int] = {}
        
        if not filtered_drivers:
            return gaps, lap_diffs
        
        use_best_lap = False
        if session_info and session_info.session_type != SessionType.RACE:
            use_best_lap = True

        anchor_id = None
        anchor_telemetry = None
        if use_best_lap:
            # Non-race: Anchor to leader (Rank 1 is always first in filtered list)
            anchor_id, anchor_telemetry, _ = filtered_drivers[0]
        elif player_driver_id and player_driver_id in drivers:
            anchor_id = player_driver_id
            anchor_telemetry = drivers[player_driver_id]
        else:
            anchor_id, anchor_telemetry, _ = filtered_drivers[0]

        anchor_lap = anchor_telemetry.lap_number if anchor_telemetry else None
        anchor_lap_time = anchor_telemetry.time_from_lap_start_ms if anchor_telemetry else None
        anchor_best_lap = anchor_telemetry.best_lap_time if anchor_telemetry else None
        
        for driver_id, telemetry, _ in filtered_drivers:
            if driver_id == anchor_id:
                gaps[driver_id] = 0.0
                continue

            if use_best_lap:
                driver_best = telemetry.best_lap_time
                if anchor_best_lap is not None and driver_best is not None:
                    # Best lap times are in seconds
                    gaps[driver_id] = abs(driver_best - anchor_best_lap)
                continue

            if anchor_lap is not None and telemetry.lap_number is not None:
                lap_diff = telemetry.lap_number - anchor_lap
                if lap_diff != 0:
                    lap_diffs[driver_id] = lap_diff
                    continue

            driver_lap_time = telemetry.time_from_lap_start_ms
            if anchor_lap_time is not None and driver_lap_time is not None:
                gaps[driver_id] = abs(driver_lap_time - anchor_lap_time) / 1000.0
        
        return gaps, lap_diffs
    
    def render(
        self,
        screen: pygame.Surface,
        panel_rect: pygame.Rect,
        drivers: DriverInfo,
        player_driver_id: str | None,
        session_info: Optional[TelemetrySession] = None,
        driver_roster: Optional[list[SessionDriverEntry]] = None,
        player_info_height: int | None = None,
        header_text_top: int | None = None,
    ) -> None:
        """Render the timing tower panel matching mockup design."""
        if screen is None:
            raise ValueError("screen is required")
        if drivers is None:
            raise ValueError("drivers is required")

        line_height = self._font_small.get_linesize()
        row_height = line_height + 6
        header_height = line_height + 4
        padding = 8
        mode_height = line_height
        column_padding = 6
        dot_radius = 4
        
        y_start = panel_rect.y + padding
        if player_info_height is not None:
            y_start += player_info_height + padding
        if header_text_top is not None:
            header_text_offset = header_text_top - (y_start + (header_height - line_height) // 2)
            y_start += header_text_offset
        
        content_height = panel_rect.bottom - padding - y_start - header_height - mode_height
        max_visible_rows = max(1, content_height // row_height)
        
        if drivers:
            filtered_drivers = self._filter_drivers(drivers, player_driver_id, max_visible_rows)
            gaps, lap_diffs = self._calculate_gaps(filtered_drivers, drivers, player_driver_id, session_info)
        elif driver_roster:
            roster_sorted = sorted(driver_roster, key=lambda entry: entry.grid_order)
            ranked_drivers = [
                (entry.driver_id, entry, idx + 1)
                for idx, entry in enumerate(roster_sorted)
            ]
            roster_player_id = next(
                (entry.driver_id for entry in roster_sorted if entry.is_player),
                None,
            )
            filtered_drivers = _get_focused_drivers(
                ranked_drivers,
                player_driver_id or roster_player_id,
                max_visible_rows,
            )
            gaps, lap_diffs = {}, {}
        else:
            filtered_drivers = []
            gaps, lap_diffs = {}, {}


        available_width = panel_rect.width - (padding * 2)
        pos_width = self._pos_width
        gap_width = self._gap_width
        driver_width = max(0, available_width - pos_width - gap_width - (column_padding * 2))

        x_pos = panel_rect.x + padding
        x_driver = x_pos + pos_width + column_padding
        x_gap = panel_rect.right - padding - gap_width
        dot_offset = dot_radius * 2 + 6
        name_x = x_driver + dot_offset
        name_width = max(0, driver_width - dot_offset)


        header_bg = HEADER_BG
        header_text = HEADER_TEXT
        header_rect = pygame.Rect(panel_rect.x, y_start, panel_rect.width, header_height)
        pygame.draw.rect(screen, header_bg, header_rect)
        header_y = y_start + (header_height - line_height) // 2

        pos_label, _ = self._text_cache.get(self._font_small, "POS", header_text)
        pos_label_x = x_pos + (pos_width - pos_label.get_width()) // 2
        screen.blit(pos_label, (pos_label_x, header_y))

        driver_label, _ = self._text_cache.get(self._font_small, "DRIVER", header_text)
        screen.blit(driver_label, (name_x, header_y))

        gap_label, _ = self._text_cache.get(self._font_small, "GAP", header_text)
        gap_label_x = x_gap + gap_width - gap_label.get_width()
        screen.blit(gap_label, (gap_label_x, header_y))

        pygame.draw.line(
            screen,
            LayoutHelper.BORDER_COLOR,
            (panel_rect.x, y_start + header_height),
            (panel_rect.right, y_start + header_height),
            width=1,
        )

        y = y_start + header_height + 2

        mode_y = panel_rect.bottom - padding - mode_height

        for driver_id, telemetry, rank in filtered_drivers:
            if y + row_height > mode_y:
                break

            is_player = telemetry.is_player
            if is_player:
                bg_color = (45, 50, 60)  # Lighter for player
            else:
                bg_color = (28, 28, 30)  # Match panel background

            row_rect = pygame.Rect(
                panel_rect.x,
                y,
                panel_rect.width,
                row_height,
            )
            pygame.draw.rect(screen, bg_color, row_rect)

            pos_text = str(rank)
            pos_surf, _ = self._text_cache.get(self._font_small, pos_text, (160, 160, 160))
            pos_x = x_pos + pos_width - pos_surf.get_width() - 2
            screen.blit(pos_surf, (pos_x, y + (row_height - pos_surf.get_height()) // 2))

            dot_y = y + row_height // 2
            pygame.draw.circle(screen, (80, 200, 80), (x_driver + dot_radius + 2, dot_y), dot_radius)

            driver_name = self._get_display_name(telemetry)
            driver_name = self._fit_driver_name(driver_name, name_width)
            driver_color = (220, 220, 220) if is_player else (180, 180, 180)
            driver_surf, _ = self._text_cache.get(self._font_small, driver_name, driver_color)
            screen.blit(driver_surf, (name_x, y + (row_height - driver_surf.get_height()) // 2))

            gap = gaps.get(driver_id)
            lap_diff = lap_diffs.get(driver_id)
            if lap_diff is not None:
                laps = abs(lap_diff)
                lap_label = "LAP" if laps == 1 else "LAPS"
                gap_text = f"{laps} {lap_label}"
                gap_color = (160, 160, 160)
            elif gap is not None:
                gap_text = f"{gap:.3f}"
                gap_color = (160, 160, 160)
            else:
                gap_text = "--"
                gap_color = (120, 120, 120)

            gap_surf = self._font_small.render(gap_text, True, gap_color)
            gap_x = x_gap + gap_width - gap_surf.get_width()
            screen.blit(gap_surf, (gap_x, y + (row_height - gap_surf.get_height()) // 2))

            y += row_height

        mode_text = f"Mode: {self._view_mode.value}"
        mode_surface, _ = self._text_cache.get(self._font_small, mode_text, (120, 120, 120))
        screen.blit(mode_surface, (panel_rect.x + padding, mode_y))

# Color constants for car status panel
COLOR_BLUE = (50, 100, 200)
COLOR_GREEN = (50, 200, 100)
COLOR_AMBER = (200, 150, 50)
COLOR_RED = (200, 50, 50)
COLOR_TEXT = (200, 200, 200)
COLOR_TEXT_DIM = (120, 120, 120)

# Temperature thresholds for color coding (in Celsius)
TYRE_TEMP_COLD_THRESHOLD = 70.0
TYRE_TEMP_OPTIMAL_LOW = 85.0
TYRE_TEMP_OPTIMAL_HIGH = 105.0
TYRE_TEMP_HOT_THRESHOLD = 120.0

# Pressure thresholds for color coding (in kPa)
TYRE_PRESSURE_LOW_THRESHOLD = 28.0
TYRE_PRESSURE_OPTIMAL_LOW = 30.0
TYRE_PRESSURE_OPTIMAL_HIGH = 34.0
TYRE_PRESSURE_HIGH_THRESHOLD = 36.0

# Brake temperature thresholds for color coding (in Celsius)
BRAKE_TEMP_COLD_THRESHOLD = 200.0
BRAKE_TEMP_OPTIMAL_LOW = 300.0
BRAKE_TEMP_OPTIMAL_HIGH = 500.0
BRAKE_TEMP_HOT_THRESHOLD = 700.0

# Wheel labels
WHEEL_LABELS = ["FL", "FR", "RL", "RR"]

# Crash-detection heuristic thresholds
CRASH_SPEED_DELTA_KPH = 35  # Speed drop (kph) vs reference segment to flag a crash
CRASH_SPEED_RATIO = 0.5  # Speed as a fraction of reference below which to flag a crash
CRASH_ANGLE_DEG = 30  # Velocity-vs-track-tangent angle (degrees) to flag a crash
CRASH_SPEED_GATE_KPH = 40.0  # Base low-speed gate (kph) for the angle-based crash check
CRASH_GATE_REF_FRACTION = 0.7  # Fraction of reference segment speed used for the low-speed gate

# Battles / off-lap timing-tower sorting
OFF_LAP_DISTANCE_PENALTY_M = 10_000  # Synthetic on-track distance (m) per lap of difference
BATTLES_ROW_COUNT = 7  # Drivers shown in the Battles view (including the player)


class CarStatusRenderer:
    """Renders car status panel with tire and brake data per corner."""
    
    def __init__(
        self,
        font: pygame.font.Font,
        font_small: pygame.font.Font,
    ) -> None:
        if font is None:
            raise ValueError("font is required")
        if font_small is None:
            raise ValueError("font_small is required")
        
        
        self._font = font
        self._font_small = font_small
        self._text_cache = TextCache()
    
    def _band_color(
        self,
        value: float | None,
        cold: float,
        optimal_low: float,
        optimal_high: float,
        hot: float,
    ) -> Tuple[int, int, int]:
        """Map a value onto the cold/optimal/hot color band."""
        if value is None:
            return COLOR_TEXT_DIM
        if value < cold:
            return COLOR_BLUE
        elif value < optimal_low:
            return COLOR_AMBER
        elif value <= optimal_high:
            return COLOR_GREEN
        elif value < hot:
            return COLOR_AMBER
        else:
            return COLOR_RED
    
    def _get_tyre_temp_color(self, temp_c: float | None) -> Tuple[int, int, int]:
        return self._band_color(
            temp_c,
            TYRE_TEMP_COLD_THRESHOLD,
            TYRE_TEMP_OPTIMAL_LOW,
            TYRE_TEMP_OPTIMAL_HIGH,
            TYRE_TEMP_HOT_THRESHOLD,
        )
    
    def _get_tyre_pressure_color(self, pressure_kpa: float | None) -> Tuple[int, int, int]:
        return self._band_color(
            pressure_kpa,
            TYRE_PRESSURE_LOW_THRESHOLD,
            TYRE_PRESSURE_OPTIMAL_LOW,
            TYRE_PRESSURE_OPTIMAL_HIGH,
            TYRE_PRESSURE_HIGH_THRESHOLD,
        )
    
    def _get_brake_temp_color(self, temp_c: float | None) -> Tuple[int, int, int]:
        return self._band_color(
            temp_c,
            BRAKE_TEMP_COLD_THRESHOLD,
            BRAKE_TEMP_OPTIMAL_LOW,
            BRAKE_TEMP_OPTIMAL_HIGH,
            BRAKE_TEMP_HOT_THRESHOLD,
        )
    
    def _format_temp(self, temp_c: float | None) -> str:
        if temp_c is None:
            return "—"
        return f"{temp_c:.0f}°C"
    
    def _format_pressure(self, pressure_kpa: float | None) -> str:
        if pressure_kpa is None:
            return "—"
        pressure_psi = pressure_kpa * 0.145038
        return f"{pressure_psi:.1f} PSI"
    
    def render(
        self,
        screen: pygame.Surface,
        panel_rect: pygame.Rect,
        player_telemetry: Optional[PlayerTelemetry],
    ) -> None:
        """
        Render car status panel.
        
        Args:
            screen: Surface to draw on
            panel_rect: Rectangle defining the car status panel area
            player_telemetry: Player telemetry data (may be None)
        """
        if screen is None:
            raise ValueError("screen is required")
        
        padding = 8
        line_height = self._font_small.get_linesize()
        row_height = line_height + 6
        y = panel_rect.y + padding
        x = panel_rect.x + padding
        
        wheels = player_telemetry.wheels if player_telemetry else None

        if not wheels:
            no_data_text, _ = self._text_cache.get(self._font, "No data", COLOR_TEXT_DIM)
            screen.blit(no_data_text, (x, y))
            return

        label_texts = ["Pressure:", "Tyre Temp:", "Brake Temp:"]
        label_width = max(self._font_small.size(text)[0] for text in label_texts)
        label_column_width = label_width + 8

        wheel_count = len(WHEEL_LABELS)

        available_wheel_width = panel_rect.width - (padding * 2) - label_column_width
        if available_wheel_width <= 0:
            return

        column_gap = 10
        total_gap_width = column_gap * (wheel_count - 1)
        if available_wheel_width <= total_gap_width:
            column_gap = 0
            column_width = max(1, available_wheel_width // wheel_count)
        else:
            column_width = max(1, (available_wheel_width - total_gap_width) // wheel_count)

        header_x = x + label_column_width
        for i, label in enumerate(WHEEL_LABELS):
            label_surf, _ = self._text_cache.get(self._font_small, label, COLOR_TEXT)
            column_start = header_x + i * (column_width + column_gap)
            column_right = column_start + column_width
            label_x = column_right - label_surf.get_width()
            label_y = y + (row_height - label_surf.get_height()) // 2
            screen.blit(label_surf, (label_x, label_y))

        y += row_height
        
        pressure_label, _ = self._text_cache.get(self._font_small, "Pressure:", COLOR_TEXT)
        pressure_y = y + (row_height - pressure_label.get_height()) // 2
        screen.blit(pressure_label, (x, pressure_y))
        
        for i, wheel in enumerate(wheels):
            pressure = wheel.tyre_pressure_kpa
            color = self._get_tyre_pressure_color(pressure)
            pressure_text = self._format_pressure(pressure)
            pressure_surf = self._font_small.render(pressure_text, True, color)
            column_start = header_x + i * (column_width + column_gap)
            column_right = column_start + column_width
            label_x = column_right - pressure_surf.get_width()
            pressure_y = y + (row_height - pressure_surf.get_height()) // 2
            screen.blit(pressure_surf, (label_x, pressure_y))

        y += row_height
        
        temp_label, _ = self._text_cache.get(self._font_small, "Tyre Temp:", COLOR_TEXT)
        temp_y = y + (row_height - temp_label.get_height()) // 2
        screen.blit(temp_label, (x, temp_y))
        
        for i, wheel in enumerate(wheels):
            temp = wheel.tyre_overall_temp_celsius
            color = self._get_tyre_temp_color(temp)
            temp_text = self._format_temp(temp)
            temp_surf = self._font_small.render(temp_text, True, color)
            column_start = header_x + i * (column_width + column_gap)
            column_right = column_start + column_width
            label_x = column_right - temp_surf.get_width()
            temp_y = y + (row_height - temp_surf.get_height()) // 2
            screen.blit(temp_surf, (label_x, temp_y))

        y += row_height
        
        brake_label, _ = self._text_cache.get(self._font_small, "Brake Temp:", COLOR_TEXT)
        brake_y = y + (row_height - brake_label.get_height()) // 2
        screen.blit(brake_label, (x, brake_y))
        
        for i, wheel in enumerate(wheels):
            temp = wheel.brake_temp_celsius
            color = self._get_brake_temp_color(temp)
            temp_text = self._format_temp(temp)
            temp_surf = self._font_small.render(temp_text, True, color)
            column_start = header_x + i * (column_width + column_gap)
            column_right = column_start + column_width
            label_x = column_right - temp_surf.get_width()
            brake_y = y + (row_height - temp_surf.get_height()) // 2
            screen.blit(temp_surf, (label_x, brake_y))


class DetailTableRenderer:
    """Renders detail table panel as a leader-plus-player window of drivers sorted by race position."""
    
    # Minimum dimensions for showing full table
    MIN_WIDTH_FOR_TABLE = 200
    MIN_HEIGHT_FOR_TABLE = 80
    
    def __init__(
        self,
        font: pygame.font.Font,
        font_small: pygame.font.Font,
    ) -> None:
        if font is None:
            raise ValueError("font is required")
        if font_small is None:
            raise ValueError("font_small is required")
        
        self._font = font
        self._font_small = font_small
        self._min_driver_width = 60
        self._col_pos_width = max(28, self._font_small.size("00")[0] + 6)
        self._col_last_width = int(max(62, self._font_small.size("0:00.000")[0] + 6) * 1.2)
        self._col_best_width = int(max(62, self._font_small.size("0:00.000")[0] + 6) * 1.2)
        self._col_pit_width = max(28, self._font_small.size("--")[0] + 6)
    
    def _format_lap_time(self, time_seconds: float | None) -> str:
        """Format lap time from seconds to m:ss.sss."""
        if time_seconds is None:
            return "—"
        if time_seconds <= 0:
            return "—"
        minutes = int(time_seconds // 60)
        remainder = time_seconds - minutes * 60
        return f"{minutes}:{remainder:06.3f}"
    
    def _get_display_name(self, telemetry: object) -> str:
        """Get display name preferring driver_name, falling back to driver_id or car_name."""
        driver_name = getattr(telemetry, "driver_name", None)
        if driver_name:
            return driver_name
        driver_id = getattr(telemetry, "driver_id", None)
        if driver_id:
            return driver_id
        return getattr(telemetry, "car_name", "")

    def _truncate_text(self, text: str, font: pygame.font.Font, max_width: int) -> str:
        if max_width <= 0:
            return ""
        if font.size(text)[0] <= max_width:
            return text
        ellipsis = "..."
        ellipsis_width = font.size(ellipsis)[0]
        if ellipsis_width >= max_width:
            return ellipsis
        trimmed = text
        while trimmed and font.size(trimmed)[0] + ellipsis_width > max_width:
            trimmed = trimmed[:-1]
        return trimmed + ellipsis

    def _fit_driver_name(self, name: str, max_width: int) -> str:
        if max_width <= 0:
            return ""
        if self._font_small.size(name)[0] <= max_width:
            return name
        abbreviated = _abbreviate_driver_name(name)
        if abbreviated != name and self._font_small.size(abbreviated)[0] <= max_width:
            return abbreviated
        return self._truncate_text(abbreviated, self._font_small, max_width)

    def _get_sorted_drivers(
        self,
        drivers: DriverInfo,
    ) -> list[Tuple[str, DriverTelemetry, int]]:
        """Sort drivers by race position and return with rank."""
        if not drivers:
            return []
        
        driver_list = list(drivers.items())
        sorted_drivers = sorted(
            driver_list,
            key=lambda x: _race_order_key(x[1])
        )
        return [(did, tel, i + 1) for i, (did, tel) in enumerate(sorted_drivers)]
    
    def render(
        self,
        screen: pygame.Surface,
        panel_rect: pygame.Rect,
        drivers: DriverInfo,
        driver_roster: Optional[list[SessionDriverEntry]] = None,
    ) -> None:
        """Render detail table panel."""
        if screen is None:
            raise ValueError("screen is required")
        if drivers is None:
            raise ValueError("drivers is required")

        line_height = self._font_small.get_linesize()
        row_height = line_height + 6
        header_height = line_height + 4
        padding = 8
        column_padding = 12

        fixed_width = (
            self._col_pos_width
            + self._col_last_width
            + self._col_best_width
            + self._col_pit_width
        )
        required_width = (
            fixed_width
            + (column_padding * 4)
            + (padding * 2)
            + self._min_driver_width
        )

        if (panel_rect.width < max(self.MIN_WIDTH_FOR_TABLE, required_width) or
            panel_rect.height < self.MIN_HEIGHT_FOR_TABLE):
            collapsed_text = self._font_small.render("Detail", True, COLOR_TEXT_DIM)
            text_rect = collapsed_text.get_rect(center=panel_rect.center)
            screen.blit(collapsed_text, text_rect)
            return

        if drivers:
            sorted_drivers = self._get_sorted_drivers(drivers)
        elif driver_roster:
            roster_sorted = sorted(driver_roster, key=lambda entry: entry.grid_order)
            sorted_drivers = [
                (entry.driver_id, entry, idx + 1)
                for idx, entry in enumerate(roster_sorted)
            ]
        else:
            sorted_drivers = []

        if not sorted_drivers:
            no_data_text = self._font.render("No drivers", True, COLOR_TEXT_DIM)
            text_rect = no_data_text.get_rect(center=panel_rect.center)
            screen.blit(no_data_text, text_rect)
            return

        col_pos_width = self._col_pos_width
        col_last_width = self._col_last_width
        col_best_width = self._col_best_width
        col_pit_width = self._col_pit_width

        available_width = panel_rect.width - 2 * padding - (column_padding * 4)
        col_driver_width = max(self._min_driver_width, available_width - fixed_width)

        x_pos = panel_rect.x + padding
        x_driver = x_pos + col_pos_width + column_padding
        x_last = x_driver + col_driver_width + column_padding
        x_best = x_last + col_last_width + column_padding
        x_pit = x_best + col_best_width + column_padding

        header_bg = HEADER_BG
        header_text = HEADER_TEXT
        header_y = panel_rect.y + padding
        header_rect = pygame.Rect(panel_rect.x, header_y, panel_rect.width, header_height)
        pygame.draw.rect(screen, header_bg, header_rect)
        text_y = header_y + (header_height - line_height) // 2
        pygame.draw.line(
            screen,
            LayoutHelper.BORDER_COLOR,
            (panel_rect.x, header_y + header_height),
            (panel_rect.right, header_y + header_height),
            width=1,
        )

        def draw_header(label: str, x: int, width: int, align: str = "left") -> None:
            label_surf = self._font_small.render(label, True, header_text)
            if align == "right":
                label_x = x + width - label_surf.get_width()
            elif align == "center":
                label_x = x + (width - label_surf.get_width()) // 2
            else:
                label_x = x
            screen.blit(label_surf, (label_x, text_y))

        draw_header("POS", x_pos, col_pos_width, align="right")
        draw_header("DRIVER", x_driver, col_driver_width, align="left")
        draw_header("LAST", x_last, col_last_width, align="right")
        draw_header("BEST", x_best, col_best_width, align="right")
        draw_header("PIT", x_pit, col_pit_width, align="right")

        y = header_y + header_height + 2

        content_height = panel_rect.bottom - padding - y
        max_visible_rows = max(1, content_height // row_height)

        player_driver_id = None
        for did, tel, _ in sorted_drivers:
            if tel.is_player:
                player_driver_id = did
                break

        # Use focused driver list (Leader + Player Window)
        visible_drivers = _get_focused_drivers(sorted_drivers, player_driver_id, max_visible_rows)


        for driver_id, telemetry, rank in visible_drivers:
            row_y = y

            is_player = telemetry.is_player
            if is_player:
                row_bg = pygame.Rect(
                    panel_rect.x + padding,
                    row_y,
                    panel_rect.width - 2 * padding,
                    row_height,
                )
                pygame.draw.rect(screen, (50, 60, 80), row_bg)

            pos_text = str(rank)
            pos_surf = self._font_small.render(pos_text, True, COLOR_TEXT)
            pos_x = x_pos + col_pos_width - pos_surf.get_width()
            screen.blit(pos_surf, (pos_x, row_y + (row_height - pos_surf.get_height()) // 2))

            driver_text = self._get_display_name(telemetry)
            driver_text = self._fit_driver_name(driver_text, col_driver_width)
            driver_surf = self._font_small.render(driver_text, True, COLOR_TEXT)
            screen.blit(driver_surf, (x_driver, row_y + (row_height - driver_surf.get_height()) // 2))

            last_text = self._format_lap_time(getattr(telemetry, "last_lap_time", None))
            last_surf = self._font_small.render(last_text, True, COLOR_TEXT)
            last_x = x_last + col_last_width - last_surf.get_width()
            screen.blit(last_surf, (last_x, row_y + (row_height - last_surf.get_height()) // 2))

            best_text = self._format_lap_time(getattr(telemetry, "best_lap_time", None))
            best_surf = self._font_small.render(best_text, True, COLOR_TEXT)
            best_x = x_best + col_best_width - best_surf.get_width()
            screen.blit(best_surf, (best_x, row_y + (row_height - best_surf.get_height()) // 2))

            # Pit count (not available in telemetry)
            pit_surf = self._font_small.render("—", True, COLOR_TEXT_DIM)
            pit_x = x_pit + col_pit_width - pit_surf.get_width()
            screen.blit(pit_surf, (pit_x, row_y + (row_height - pit_surf.get_height()) // 2))

            y += row_height


PHASE_MAP = {
    PHASE_ACCELERATION: "Acceleration",
    PHASE_BRAKING: "Braking",
    PHASE_ENTRY: "Entry",
    PHASE_EXIT: "Exit",
    PHASE_MAX_ROT: "Max Rotation",
    PHASE_TRANSITION: "Transition",
    PHASE_END: "End",
}


class TrackVisualizer(ITickWithDriver):
    """Read-only UI renderer for track visualization; all data comes from ControllerDataAccess getters."""

    def __init__(
        self,
        width: int,
        height: int,
        font: pygame.font.Font,
        font_small: pygame.font.Font,
        *,
        data_access: ControllerDataAccess,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if font is None:
            raise ValueError("font is required")
        if font_small is None:
            raise ValueError("font_small is required")
        if data_access is None:
            raise ValueError("data_access is required")

        self._width = width
        self._height = height
        self._font = font
        self._font_small = font_small
        self._scale = -1.0
        self._shift_x = 0.0
        self._shift_y = 0.0
        self._session_id: Optional[object] = None
        self._track_surface: Optional[pygame.Surface] = None
        self._track_cache_key: Optional[tuple] = None
        self._track_start_points: list[Optional[Tuple[float, float]]] = []
        self._latest_driver_info: DriverInfo = {}
        self._data_access = data_access
        self._timing_tower_renderer = TimingTowerRenderer(font, font_small)
        self._car_status_renderer = CarStatusRenderer(font, font_small)
        self._detail_table_renderer = DetailTableRenderer(font, font_small)
        self._multiplier_buttons: dict[str, pygame.Rect] = {}
        self._copy_buttons: dict[str, pygame.Rect] = {}
        self._session_total_time_adjust_seconds = 0.0
        self._session_total_lap_adjust = 0
        self._session_adjust_session_id: Optional[object] = None
        self._last_session_info: Optional[TelemetrySession] = None

    def reset(self) -> None:
        self._scale = -1.0
        self._shift_x = 0.0
        self._shift_y = 0.0
        self._session_id = None
        self._track_surface = None
        self._track_cache_key = None
        self._track_start_points = []
        self._latest_driver_info = {}
        self._multiplier_buttons.clear()
        self._copy_buttons.clear()
        self._session_total_time_adjust_seconds = 0.0
        self._session_total_lap_adjust = 0
        self._session_adjust_session_id = None
        self._last_session_info = None

    def resize(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self._width = width
        self._height = height
        self._scale = -1.0
        self._invalidate_track_cache()

    def tick_with_driver_info(self, driver_info: DriverInfo, current_session: TelemetrySession) -> None:
        if driver_info is None:
            raise ValueError("driver_info is required")
        if not isinstance(driver_info, Mapping):
            raise TypeError("driver_info must be a mapping of driver telemetry")
        self._latest_driver_info = driver_info

    def handle_click(self, pos: Tuple[int, int]) -> Optional[str]:
        logger.info(f"handle_click called with pos={pos}, buttons={list(self._multiplier_buttons.keys())}")
        for action, rect in self._multiplier_buttons.items():
            logger.debug(f"Checking {action}: rect={rect}, collides={rect.collidepoint(pos)}")
            if rect.collidepoint(pos):
                logger.info(f"Button clicked: {action} at {pos}")
                return action
        
        for action, rect in self._copy_buttons.items():
            if rect.collidepoint(pos):
                logger.info(f"Copy Button clicked: {action} at {pos}")
                return action
        
        logger.info("No button clicked")
        return None

    def apply_session_total_adjustment(self, action: str) -> Optional[TelemetrySession]:
        """Return the session with its adjusted total for the controller; UI stays read-only."""
        if self._last_session_info is None:
            raise RuntimeError("Session info not available for session total adjustment")
        session = self._last_session_info
        if session.race_type is None:
            raise RuntimeError("Race type missing while adjusting session total")
        # Nothing to adjust while the length is still unknown: there is no base
        # to offset from, and inventing one would silently manufacture a race
        # length the sim never reported.
        if session.session_total is None and session.overloaded_session_total is None:
            logger.info("Ignoring session total adjustment %r: session length not known yet", action)
            return None
        adjustment = self._resolve_session_total_adjustment(action, session.race_type)
        if session.race_type == RaceType.TIME:
            base_total = self._get_time_total_base(session)
            candidate = base_total + self._session_total_time_adjust_seconds + adjustment
            min_total = self._minimum_time_total_seconds()
            if candidate < min_total:
                self._session_total_time_adjust_seconds = min_total - base_total
            else:
                self._session_total_time_adjust_seconds += adjustment
            adjusted_total = self._get_adjusted_session_total(session)
            # Update local copy only - controller handles connector mutation
            session.overloaded_session_total = adjusted_total
            self._session_total_time_adjust_seconds = 0.0
            return session
        elif session.race_type == RaceType.LAP:
            candidate = self._session_total_lap_adjust + int(adjustment)
            if candidate < 0:
                self._session_total_lap_adjust = 0
            else:
                self._session_total_lap_adjust = candidate
            adjusted_total = self._get_adjusted_session_total(session)
            # Update local copy only - controller handles connector mutation
            session.overloaded_session_total = adjusted_total
            self._session_total_lap_adjust = 0
            return session
        else:
            raise ValueError(f"Unknown race type while adjusting session total: {session.race_type}")
    
    def _get_display_name(self, telemetry: DriverTelemetry) -> str:
        """Get display name preferring driver_name, falling back to driver_id or car_name."""
        if telemetry.driver_name:
            return telemetry.driver_name
        if telemetry.driver_id:
            return telemetry.driver_id
        return telemetry.car_name

    def _shorten_name(self, name: str, max_chars: int) -> str:
        if len(name) <= max_chars:
            return name
        abbreviated = _abbreviate_driver_name(name)
        if len(abbreviated) <= max_chars:
            return abbreviated
        if max_chars <= 3:
            return name[:max_chars]
        return name[:max_chars - 3] + "..."

    def _invalidate_track_cache(self) -> None:
        self._track_surface = None
        self._track_cache_key = None
        self._track_start_points = []

    @staticmethod
    def _marker_direction(
        telemetry: DriverTelemetry, scale: float
    ) -> Optional[Tuple[float, float]]:
        """Screen-space unit vector the car points; heading if available, else velocity, else None."""
        hx = getattr(telemetry, "heading_x", None)
        hz = getattr(telemetry, "heading_z", None)
        if hx is None or hz is None or math.hypot(hx, hz) <= 1e-6:
            hx, hz = telemetry.velocity_x, telemetry.velocity_z
        sx = hx * scale
        sy = hz * scale
        mag = math.hypot(sx, sy)
        if mag <= 1e-9:
            return None
        return sx / mag, sy / mag

    @staticmethod
    def _draw_marker(
        surface: pygame.Surface,
        center: Tuple[int, int],
        radius: int,
        color: Tuple[int, int, int],
        direction: Optional[Tuple[float, float]],
    ) -> None:
        """Draw a driver marker as an equilateral triangle whose tip points along
        ``direction`` (screen-space unit vector), or a circle when direction is
        unknown."""
        cx, cy = center
        if direction is None or radius <= 0:
            pygame.draw.circle(surface, color, (int(cx), int(cy)), max(1, int(radius)))
            return
        ux, uy = direction
        vertices = []
        for offset in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
            ca, sa = math.cos(offset), math.sin(offset)
            rx = ux * ca - uy * sa
            ry = ux * sa + uy * ca
            vertices.append((cx + radius * rx, cy + radius * ry))
        pygame.draw.polygon(surface, color, vertices)

    @staticmethod
    def _is_crashed(
        telemetry: DriverTelemetry,
        reference_segments: list,
        player_class_uuid: Optional[UUID],
    ) -> bool:
        """Detect a crashed car: large speed drop vs reference, or heading mismatch at low speed."""
        is_crashed = False
        if reference_segments and telemetry.lap_distance_meters is not None:
            segment_index = int(
                telemetry.lap_distance_meters / SegmentedTrack.SEGMENT_LENGTH
            ) % len(reference_segments)
            segment = reference_segments[segment_index]

            if (segment and segment.speed is not None and
                telemetry.class_uuid == player_class_uuid):
                speed_delta = segment.speed - telemetry.speed_kph
                speed_ratio = telemetry.speed_kph / max(segment.speed, 1.0)
                if speed_delta > CRASH_SPEED_DELTA_KPH and speed_ratio < CRASH_SPEED_RATIO:
                    is_crashed = True

            if not is_crashed and segment and segment.angle is not None:
                vel_x = telemetry.velocity_x
                vel_z = telemetry.velocity_z
                vel_speed = math.hypot(vel_x, vel_z)

                if vel_speed > 0.1:  # Only calculate if moving
                    vel_norm_x = vel_x / vel_speed
                    vel_norm_z = vel_z / vel_speed

                    # Segment direction (tangent) - from normal (rotate 90 deg)
                    # normal is perpendicular to track direction
                    # tangent direction is (-normal_dz, normal_dx)
                    segment_tangent_x = -segment.normal_dz
                    segment_tangent_z = segment.normal_dx

                    tangent_speed = math.hypot(segment_tangent_x, segment_tangent_z)
                    if tangent_speed > 0:
                        seg_norm_x = segment_tangent_x / tangent_speed
                        seg_norm_z = segment_tangent_z / tangent_speed

                        dot = vel_norm_x * seg_norm_x + vel_norm_z * seg_norm_z
                        # Clamp dot to [-1, 1] for acos
                        dot = max(-1.0, min(1.0, dot))
                        angle_rad = math.acos(dot)
                        angle_deg = math.degrees(angle_rad)
                        speed_gate = CRASH_SPEED_GATE_KPH
                        if segment.speed is not None:
                            speed_gate = max(speed_gate, segment.speed * CRASH_GATE_REF_FRACTION)
                        if angle_deg > CRASH_ANGLE_DEG and telemetry.speed_kph < speed_gate:
                            is_crashed = True
        return is_crashed

    def _determine_marker_type(
        self,
        telemetry: DriverTelemetry,
        session_info: Optional[TelemetrySession],
        player_class_uuid: Optional[UUID],
        reference_segments: list,
        player_telemetry: Optional[DriverTelemetry],
    ) -> MarkerType:
        """Marker type by precedence: pit > crashed > yellow > player > racing status/lap relation."""

        
        # Pit - supersedes crashed/yellow/racing status. A car crawling into its
        # box looks like a crash (low speed, heading off the racing-line tangent),
        # so the pit check must precede crash detection.
        if telemetry.is_in_pit:
            return MarkerType.PIT

        if self._is_crashed(telemetry, reference_segments, player_class_uuid):
            return MarkerType.CRASHED

        if session_info and session_info.flag == SessionFlag.YELLOW:
            return MarkerType.YELLOW
        
        # Player - after yellow/crashed checks so player can receive those sizes
        if telemetry.is_player:
            return MarkerType.PLAYER
        
        if player_telemetry is not None:
            if player_class_uuid is not None and telemetry.class_uuid != player_class_uuid:
                return MarkerType.NOT_RACING_AHEAD

            if telemetry.class_uuid == player_class_uuid:
                if telemetry.lap_number > player_telemetry.lap_number:
                    return MarkerType.NOT_RACING_AHEAD
                elif telemetry.lap_number < player_telemetry.lap_number:
                    return MarkerType.NOT_RACING_BEHIND
                else:
                    return MarkerType.RACING_WITH

        return MarkerType.MUTED

    def _render_zoom_bubble(
        self,
        surface: pygame.Surface,
        map_panel: pygame.Rect,
        player_telemetry: Optional[PlayerTelemetry],
    ) -> None:
        """Render a zoom bubble around the player when the map panel is small."""
        if player_telemetry is None:
            return
        
        if (map_panel.width >= ZOOM_BUBBLE_MIN_WIDTH and
            map_panel.height >= ZOOM_BUBBLE_MIN_HEIGHT):
            return

        bubble_radius = ZOOM_BUBBLE_RADIUS
        bubble_center_x = map_panel.right - bubble_radius - 10
        bubble_center_y = map_panel.bottom - bubble_radius - 10
        
        bubble_rect = pygame.Rect(
            bubble_center_x - bubble_radius,
            bubble_center_y - bubble_radius,
            bubble_radius * 2,
            bubble_radius * 2,
        )
        pygame.draw.circle(surface, (40, 40, 45), (bubble_center_x, bubble_center_y), bubble_radius)
        pygame.draw.circle(surface, (80, 80, 90), (bubble_center_x, bubble_center_y), bubble_radius, 2)
        
        label_surf = self._font_small.render("ZOOM", True, (150, 150, 150))
        label_rect = label_surf.get_rect(center=(bubble_center_x, bubble_center_y - bubble_radius - 10))
        surface.blit(label_surf, label_rect)
        
        zoom_surface = pygame.Surface((bubble_radius * 2, bubble_radius * 2), pygame.SRCALPHA)
        zoom_surface.fill((30, 30, 35, 150))
        
        # Draw player indicator in bubble (aligned with muted marker palette),
        # pointing along the player's heading. Zoom magnifies uniformly, so the
        # map scale gives the correct screen direction.
        self._draw_marker(
            zoom_surface,
            (bubble_radius, bubble_radius),
            8,
            MARKER_COLORS[MarkerType.PLAYER],
            self._marker_direction(player_telemetry, self._scale),
        )
        
        surface.blit(zoom_surface, bubble_rect.topleft)

    def _ensure_track_cache(self, reference_lap: Optional[SegmentedLap]) -> None:
        if reference_lap is None:
            self._invalidate_track_cache()
            return

        panels = LayoutHelper.compute_rects(self._width, self._height)

        cache_key = (
            id(reference_lap),
            self._scale,
            self._shift_x,
            self._shift_y,
            panels.map_panel.width,
            panels.map_panel.height,
        )
        if self._track_surface is not None and self._track_cache_key == cache_key:
            return

        surface, start_points = self._build_track_surface(reference_lap)
        self._track_surface = surface
        self._track_start_points = start_points
        self._track_cache_key = cache_key

    def _build_track_surface(
        self,
        reference_lap: SegmentedLap,
    ) -> tuple[pygame.Surface, list[Optional[Tuple[float, float]]]]:
        reference_segments = reference_lap.segments if reference_lap else None
        if reference_segments is None:
            raise ValueError("reference_lap missing segments for rendering")

        panels = LayoutHelper.compute_rects(self._width, self._height)

        surface = pygame.Surface((panels.map_panel.width, panels.map_panel.height))
        surface.fill(LayoutHelper.MAP_BG)
        
        grid_color = (55, 55, 60)
        grid_spacing = 50  # pixels between grid lines

        for x in range(0, panels.map_panel.width, grid_spacing):
            pygame.draw.line(surface, grid_color, (x, 0), (x, panels.map_panel.height), 1)

        for y in range(0, panels.map_panel.height, grid_spacing):
            pygame.draw.line(surface, grid_color, (0, y), (panels.map_panel.width, y), 1)
        
        start_points: list[Optional[Tuple[float, float]]] = [None] * len(reference_segments)

        for i in range(len(reference_segments)):
            current_segment = reference_segments[i]
            if current_segment.samples == 0:
                continue
            if current_segment.position is None:
                continue
            start_x = current_segment.position.x * self._scale + self._shift_x
            start_y = current_segment.position.z * self._scale + self._shift_y

            color = (255, 255, 255) if i == 0 else (64, 64, 64)
            pygame.draw.line(
                surface,
                color,
                (start_x, start_y),
                (
                    start_x + current_segment.normal_dx * current_segment.angle * 100,
                    start_y + current_segment.normal_dz * current_segment.angle * 100,
                ),
                2,
            )

        for i in range(len(reference_segments)):
            current_segment = reference_segments[i]
            color_segment = None
            if reference_segments and i < len(reference_segments):
                if reference_segments[i].samples > 0:
                    color_segment = reference_segments[i]
            next_segment = current_segment.next_segment
            if current_segment.position is None:
                continue
            if next_segment.position is None:
                next_segment = current_segment

            start_x, start_y = current_segment.position.x, current_segment.position.z
            end_x, end_y = next_segment.position.x, next_segment.position.z

            start_x = start_x * self._scale + self._shift_x
            start_y = start_y * self._scale + self._shift_y
            end_x = end_x * self._scale + self._shift_x
            end_y = end_y * self._scale + self._shift_y

            start_points[i] = (start_x, start_y)

            speed = current_segment.speed or 0
            intensity = int(64 + (speed * 127 / 200))
            intensity = max(0, min(255, intensity))
            line_width = 4
            if color_segment:
                if color_segment.speed < 75:
                    band = "under_75"
                elif 75 <= color_segment.speed <= 150:
                    band = "75_to_150"
                else:
                    band = "above_150"
                line_width = 2
                if reference_lap and getattr(reference_lap, "accel_data", None):
                    accel_data = reference_lap.accel_data.get(band, {})
                    line_width += (
                        0.25
                        * (abs(color_segment.accel_data_lon) + 1)
                        / (accel_data.get("longitudinal", 0) + 1)
                    )
                    line_width += (
                        0.25
                        * (abs(color_segment.accel_data_lat) + 1)
                        / (accel_data.get("lateral", 0) + 1)
                    )

                if line_width < 1:
                    line_width = 1

                if color_segment.phase == PHASE_ACCELERATION:
                    color = (intensity, intensity, intensity)
                elif color_segment.phase == PHASE_BRAKING:
                    color = (intensity, 0, 0)
                elif color_segment.phase == PHASE_ENTRY:
                    color = (intensity, intensity, 0)
                elif color_segment.phase == PHASE_EXIT:
                    color = (0, intensity, 0)
                elif color_segment.phase == PHASE_MAX_ROT:
                    color = (0, 0, intensity)
                elif color_segment.phase == PHASE_TRANSITION:
                    color = (intensity, 0, intensity)
                else:
                    color = (0, intensity, intensity)
            else:
                color = (intensity, intensity, intensity)

            pygame.draw.line(
                surface,
                color,
                (start_x, start_y),
                (end_x, end_y),
                int(line_width),
            )

        return surface, start_points

    def _find_hovered_segment(self, mouse_pos: Tuple[int, int], hover_threshold: float) -> Optional[int]:
        hovered_segment_index = None
        for i, point in enumerate(self._track_start_points):
            if point is None:
                continue
            dist = math.dist(mouse_pos, point)
            if dist < hover_threshold:
                hovered_segment_index = i
        return hovered_segment_index

    def _render_waiting_for_data(self, screen: pygame.Surface) -> None:
        """Render a full-screen waiting state when telemetry is unavailable."""
        screen.fill(LayoutHelper.MAP_BG)
        message = self._font.render("Waiting for data...", True, (230, 230, 230))
        message_x = (self._width - message.get_width()) // 2
        message_y = (self._height - message.get_height()) // 2
        screen.blit(message, (message_x, message_y))

    def _render_idle_placeholder(self, screen: pygame.Surface, panels: PanelRects) -> None:
        """Render panel placeholders/guides in IDLE state without accessing data."""
        screen.fill(LayoutHelper.MAP_BG)

        panel_color = LayoutHelper.BORDER_COLOR

        pygame.draw.rect(screen, panel_color, panels.header, width=1)
        header_text = self._font.render("No Active Session Detected", True, (150, 150, 150))
        screen.blit(header_text, (panels.header.x + 10, panels.header.y + 10))
        
        pygame.draw.rect(screen, panel_color, panels.strategy, width=1)
        strategy_text = self._font.render("Strategy", True, (150, 150, 150))
        screen.blit(strategy_text, (panels.strategy.x + 10, panels.strategy.y + 10))
        
        pygame.draw.rect(screen, panel_color, panels.map_panel, width=1)

        grid_color = (55, 55, 60)
        grid_spacing = 50
        map_rect = panels.map_panel
        for x in range(map_rect.x, map_rect.right, grid_spacing):
            pygame.draw.line(screen, grid_color, (x, map_rect.y), (x, map_rect.bottom), 1)
        for y in range(map_rect.y, map_rect.bottom, grid_spacing):
            pygame.draw.line(screen, grid_color, (map_rect.x, y), (map_rect.right, y), 1)
        
        map_text = self._font.render("Map", True, (150, 150, 150))
        map_text_x = map_rect.centerx - map_text.get_width() // 2
        map_text_y = map_rect.centery - map_text.get_height() // 2
        screen.blit(map_text, (map_text_x, map_text_y))
        
        pygame.draw.rect(screen, panel_color, panels.timing_tower, width=1)
        tower_text = self._font.render("Timing Tower", True, (150, 150, 150))
        screen.blit(tower_text, (panels.timing_tower.x + 10, panels.timing_tower.y + 10))
        
        pygame.draw.rect(screen, panel_color, panels.footer_left, width=1)
        footer_left_text = self._font_small.render("Car Status", True, (150, 150, 150))
        screen.blit(footer_left_text, (panels.footer_left.x + 10, panels.footer_left.y + 10))
        
        pygame.draw.rect(screen, panel_color, panels.footer_right, width=1)
        footer_right_text = self._font_small.render("Detail Table", True, (150, 150, 150))
        screen.blit(footer_right_text, (panels.footer_right.x + 10, panels.footer_right.y + 10))

    def render(
        self,
        screen: pygame.Surface,
        *,
        mouse_pos: Tuple[int, int],
        fps_value: float,
        pit_strategy: Optional[RaceStrategy],
        fuel_multiplier: float = 1.0,
        tire_multiplier: float = 1.0,
        has_last_lap_data: bool = False,
        has_fast_lap_data: bool = False,
        session_status: SessionStatus
    ) -> bool:
        # Click targets are rebuilt every frame; clear them up front so the
        # button dicts always match the frame currently on screen, even on the
        # IDLE / waiting-for-data early returns below.
        self._multiplier_buttons.clear()
        self._copy_buttons.clear()

        panels = LayoutHelper.compute_rects(self._width, self._height)

        # IDLE state: render placeholder without accessing data
        if not session_status.is_live:
            self._render_idle_placeholder(screen, panels)
            self._draw_copy_buttons(screen, panels, has_last_lap_data, has_fast_lap_data)
            return False

        track_info = self._data_access.get_track_info()
        session_info = self._data_access.get_session_info()
        drivers: DriverInfo = self._data_access.get_driver_snapshot()
        # The timing tower and detail-table panels read _latest_driver_info;
        # mirror the snapshot so every panel shares one source of truth.
        self._latest_driver_info = drivers
        if session_info is None:
            self._render_waiting_for_data(screen)
            self._draw_copy_buttons(screen, panels, has_last_lap_data, has_fast_lap_data)
            return False

        hovered_segment_index = None
        hover_threshold = 10

        reference_lap = track_info.reference_lap if track_info else None

        reference_segments = reference_lap.segments if reference_lap else []

        if session_info:
            self._last_session_info = session_info
            if self._session_adjust_session_id != session_info.session_id:
                self._reset_session_total_adjustments(session_info.session_id)
            current_sid = session_info.session_id
            if self._session_id != current_sid:
                logger.info(
                    "CTRL - Session changed from %s to %s. Resetting track scale.",
                    self._session_id,
                    current_sid,
                )
                self._session_id = current_sid
                self._scale = -1.0
                self._invalidate_track_cache()

        if self._scale == -1.0:
            self._calculate_track_visualization_bounds(track_info)
            self._invalidate_track_cache()

        self._draw_panels(
            screen,
            panels,
            session_info,
            pit_strategy,
            session_status,
            fuel_multiplier=fuel_multiplier,
            tire_multiplier=tire_multiplier,
            has_last_lap_data=has_last_lap_data,
            has_fast_lap_data=has_fast_lap_data,
        )

        map_surface = pygame.Surface((panels.map_panel.width, panels.map_panel.height))
        map_surface.fill(LayoutHelper.MAP_BG)

        if reference_segments and self._scale != -1.0:
            self._ensure_track_cache(reference_lap)
            if self._track_surface:
                # Track surface is already sized to map panel, blit at origin
                map_surface.blit(self._track_surface, (0, 0))
            map_mouse_pos = (
                mouse_pos[0] - panels.map_panel.x,
                mouse_pos[1] - panels.map_panel.y,
            )
            hovered_segment_index = self._find_hovered_segment(map_mouse_pos, hover_threshold)

        player_class_uuid: Optional[UUID] = None
        player_driver_id: Optional[str] = None
        player_telemetry: Optional[PlayerTelemetry] = None
        for driver_id, telemetry in drivers.items():
            if telemetry.is_player:
                player_class_uuid = telemetry.class_uuid
                player_driver_id = driver_id
                player_telemetry = telemetry
                break

        default_radius = 8
        use_circular = self._scale == -1.0 or not reference_segments
        
        # Calculate circle radius for circular mode with validation
        CIRCLE_MARGIN = 10  # pixels
        if use_circular:
            min_dimension = min(panels.map_panel.width, panels.map_panel.height)
            circle_radius = (min_dimension // 2) - CIRCLE_MARGIN
            if circle_radius <= 0:
                raise ValueError(
                    f"Map panel too small for circular visualization: "
                    f"{panels.map_panel.width}x{panels.map_panel.height}. "
                    f"Minimum dimension must be > {CIRCLE_MARGIN * 2} pixels."
                )
            
            center_x = panels.map_panel.width // 2
            center_y = panels.map_panel.height // 2
            pygame.draw.circle(
                map_surface,
                LayoutHelper.BORDER_COLOR,
                (center_x, center_y),
                circle_radius,
                2
            )
        
        # Collect driver positions and draw driver dots in a single pass
        driver_positions: dict[str, Tuple[int, int]] = {}
        
        for telemetry in drivers.values():
            if use_circular:
                track_length = None
                if session_info is not None and session_info.track_length_meters:
                    track_length = session_info.track_length_meters
                
                if track_length is None:
                    raise ValueError(
                        "Circular visualization mode requires track_length_meters in session_info"
                    )
                if telemetry.lap_distance_meters is None:
                    raise ValueError(
                        f"Driver '{telemetry.driver_id}' missing lap_distance_meters "
                        "required for circular visualization"
                    )
                if track_length <= 0:
                    raise ValueError(
                        f"Invalid track_length: {track_length}. Must be positive."
                    )
                
                angle = (
                    telemetry.lap_distance_meters / track_length
                ) * 2 * math.pi - math.pi / 2
                center_x = panels.map_panel.width // 2
                center_y = panels.map_panel.height // 2
                x = circle_radius * math.cos(angle) + center_x
                y = circle_radius * math.sin(angle) + center_y
                # Circular mode has no world orientation; point along travel
                # around the ring (tangent to the circle).
                marker_direction = (-math.sin(angle), math.cos(angle))
            else:
                if telemetry.position_x is None or telemetry.position_z is None:
                    raise ValueError(
                        f"Driver '{telemetry.driver_id}' missing position_x or position_z "
                        "required for non-circular visualization"
                    )
                x = telemetry.position_x * self._scale + self._shift_x
                y = telemetry.position_z * self._scale + self._shift_y
                marker_direction = self._marker_direction(telemetry, self._scale)

            x_int, y_int = int(x), int(y)
            driver_positions[telemetry.driver_id] = (x_int, y_int)

            marker_type = self._determine_marker_type(
                telemetry,
                session_info,
                player_class_uuid,
                reference_segments,
                player_telemetry,
            )
            
            color = MARKER_COLORS[marker_type]

            dot_radius = default_radius

            if marker_type == MarkerType.CRASHED:
                dot_radius = default_radius * 3
            elif marker_type == MarkerType.YELLOW:
                dot_radius = default_radius * 2
            elif telemetry.is_player:
                dot_radius = default_radius * 1.5


            # Draw driver markers on map_surface for both modes as triangles
            # pointing along the car's direction (heading for the player).
            # Coordinates are already in map surface local space (shift values center within panel)
            self._draw_marker(
                map_surface,
                (x_int, y_int),
                int(dot_radius),
                color,
                marker_direction,
            )


        screen.blit(map_surface, (panels.map_panel.x, panels.map_panel.y))

        if player_telemetry and not use_circular and driver_positions:
            if driver_positions.get(player_driver_id or ""):
                self._render_zoom_bubble(
                    screen,
                    panels.map_panel,
                    player_telemetry,
                )

        if hovered_segment_index is not None and reference_segments:
            segment_data = reference_segments[hovered_segment_index]
            self._render_tooltip(segment_data, mouse_pos, hovered_segment_index, screen)

        state_letter = {
            False: "-",
            True: session_status.stage.value[0],
        }[session_status.is_live]
        
        state_color = (180, 180, 180)  # Light gray
        state_text = self._font.render(state_letter, True, state_color)
        state_x = self._width - state_text.get_width() - 10
        state_y = self._height - state_text.get_height() - 10
        screen.blit(state_text, (state_x, state_y))

        return True

    def _draw_panels(
        self,
        screen: pygame.Surface,
        panels: PanelRects,
        session_info: TelemetrySession,
        pit_strategy: Optional[RaceStrategy],
        session_status: SessionStatus,
        *,
        fuel_multiplier: float = 1.0,
        tire_multiplier: float = 1.0,
        has_last_lap_data: bool = False,
        has_fast_lap_data: bool = False,
    ) -> None:
        """
        Draw panel backgrounds and render content matching mockup design.

        Args:
            screen: Surface to draw on
            panels: PanelRects containing all panel rectangles
            session_info: Session information for rendering
            pit_strategy: Pit strategy data for rendering
        """
        LayoutHelper.draw_panel_background(
            screen,
            panels.header,
            LayoutHelper.HEADER_BG,
            LayoutHelper.BORDER_COLOR,
        )
        self._render_header_content(
            screen,
            panels.header,
            session_info,
            fuel_multiplier,
            tire_multiplier,
            session_status=session_status,
        )

        LayoutHelper.draw_panel_background(
            screen,
            panels.strategy,
            LayoutHelper.STRATEGY_BG,
            LayoutHelper.BORDER_COLOR,
        )
        
        player_driver_id = None
        player_telemetry = None
        for driver_id, telemetry in self._latest_driver_info.items():
            if telemetry.is_player:
                player_driver_id = driver_id
                player_telemetry = telemetry
                break
        
        self._render_strategy_content(
            screen,
            panels.strategy,
            player_telemetry,
            pit_strategy,
            session_info,
            fuel_multiplier=fuel_multiplier,
            tire_multiplier=tire_multiplier,
            session_status=session_status,
        )

        tower_header_text_top = None
        if panels.strategy.height > 0:
            line_height = self._font_small.get_linesize()
            tower_header_text_top = panels.strategy.y + (panels.strategy.height - line_height) // 2

        LayoutHelper.draw_panel_background(
            screen,
            panels.timing_tower,
            LayoutHelper.TIMING_TOWER_BG,
            LayoutHelper.BORDER_COLOR,
        )
        
        driver_roster = None
        if session_status.is_pre and session_info and session_info.driver_roster:
            driver_roster = session_info.driver_roster
            if session_info.simulator_name == "Le Mans Ultimate":
                player_entry = next((entry for entry in driver_roster if entry.is_player), None)
                if player_entry is None:
                    raise ValueError("LMU roster missing player entry for class filtering")
                driver_roster = [
                    entry
                    for entry in driver_roster
                    if entry.class_uuid == player_entry.class_uuid
                ]
                if not driver_roster:
                    raise ValueError("LMU roster class filtering produced empty roster")

        self._timing_tower_renderer.render(
            screen,
            panels.timing_tower,
            self._latest_driver_info,
            player_driver_id,
            session_info=session_info,
            driver_roster=driver_roster,
            header_text_top=tower_header_text_top,
        )

        LayoutHelper.draw_panel_background(
            screen,
            panels.footer_left,
            LayoutHelper.FOOTER_LEFT_BG,
            LayoutHelper.BORDER_COLOR,
        )
        self._car_status_renderer.render(
            screen,
            panels.footer_left,
            player_telemetry,
        )

        LayoutHelper.draw_panel_background(
            screen,
            panels.footer_right,
            LayoutHelper.FOOTER_RIGHT_BG,
            LayoutHelper.BORDER_COLOR,
        )
        self._detail_table_renderer.render(
            screen,
            panels.footer_right,
            self._latest_driver_info,
            driver_roster=driver_roster,
        )
        
        self._draw_copy_buttons(screen, panels, has_last_lap_data, has_fast_lap_data)

    def _draw_copy_buttons(
        self,
        screen: pygame.Surface,
        panels: PanelRects,
        has_last_lap_data: bool,
        has_fast_lap_data: bool,
    ) -> None:
        """Draw "Copy Last Lap" / "Copy Fast Lap" at the bottom of the tyre panel, including IDLE screens."""
        button_height = 45
        button_y = self._height - button_height - 10  # 10px margin from bottom
        button_padding = 5
        button_gap = 15
        
        button_bg_color = (0, 0, 0)
        button_text_color = (220, 220, 220)
        button_hover_text_color = (255, 255, 255)
        yellow_accent = YELLOW_ACCENT
        yellow_accent_hover = (255, 230, 150) # Brighter yellow on hover

        btn1_text = "Copy Last Lap"
        btn2_text = "Copy Fast Lap"

        size_surf1 = self._font_small.render(btn1_text, True, button_text_color)
        size_surf2 = self._font_small.render(btn2_text, True, button_text_color)

        btn1_width = size_surf1.get_width() + button_padding * 6
        btn2_width = size_surf2.get_width() + button_padding * 6

        total_width = btn1_width + button_gap + btn2_width
        start_x = panels.footer_left.centerx - (total_width // 2)
        
        mouse_pos = pygame.mouse.get_pos()

        def draw_copy_button(rect: pygame.Rect, text: str, action: str, has_data: bool = True):
            is_hover = rect.collidepoint(mouse_pos)

            pygame.draw.rect(screen, button_bg_color, rect, border_radius=4)

            if has_data:
                border_col = yellow_accent_hover if is_hover else yellow_accent
            else:
                border_col = (120, 120, 120)  # Light gray when no data
            pygame.draw.rect(screen, border_col, rect, width=2, border_radius=4)

            text_col = button_hover_text_color if is_hover else button_text_color
            text_surf = self._font_small.render(text, True, text_col)
            text_rect = text_surf.get_rect(center=rect.center)
            screen.blit(text_surf, text_rect)
            
            self._copy_buttons[action] = rect

        btn1_rect = pygame.Rect(start_x, button_y, btn1_width, button_height)
        draw_copy_button(btn1_rect, btn1_text, "copy_last_lap", has_last_lap_data)

        btn2_rect = pygame.Rect(start_x + btn1_width + button_gap, button_y, btn2_width, button_height)
        draw_copy_button(btn2_rect, btn2_text, "copy_fast_lap", has_fast_lap_data)
    
    def _calculate_gap_to_ahead(
        self,
        driver_telemetry: DriverTelemetry,
        ahead_telemetry: DriverTelemetry,
    ) -> tuple[Optional[float], Optional[int]]:
        """Gap to the car ahead as (gap_seconds, lap_difference); one is None depending on lap parity."""
        if ahead_telemetry.lap_number is None or driver_telemetry.lap_number is None:
            return None, None
        
        lap_diff = ahead_telemetry.lap_number - driver_telemetry.lap_number
        
        if lap_diff != 0:
            return None, lap_diff

        if (ahead_telemetry.time_from_lap_start_ms is None or
            driver_telemetry.time_from_lap_start_ms is None):
            return None, None
        
        gap_seconds = abs(ahead_telemetry.time_from_lap_start_ms - driver_telemetry.time_from_lap_start_ms) / 1000.0
        return gap_seconds, None
    
    def _render_header_content(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        session: TelemetrySession,
        fuel_multiplier: float = 1.0,
        tire_multiplier: float = 1.0,
        *,
        session_status: SessionStatus,
    ) -> None:
        """Render header bar content for active/countdown states."""
        self._multiplier_buttons.clear()

        def best_lap_or_inf(item: tuple[str, DriverTelemetry]) -> float:
            candidate = item[1].best_lap_time
            if candidate is None or candidate <= 0:
                return 999999.0
            return candidate

        if not self._latest_driver_info:
            sorted_drivers: list[tuple[str, DriverTelemetry]] = []
        else:
            sorted_drivers = sorted(
                [(did, tel) for did, tel in self._latest_driver_info.items()],
                key=lambda x: _race_order_key(x[1]),
            )

        player_telemetry: DriverTelemetry | None = None
        player_index = -1
        player_class_uuid: UUID | None = None
        for idx, (_, tel) in enumerate(sorted_drivers):
            if tel.is_player:
                player_telemetry = tel
                player_index = idx
                player_class_uuid = tel.class_uuid
                break

        player_class_pos = None
        if player_class_uuid is not None:
            same_class_drivers = [
                (did, tel) for did, tel in sorted_drivers if tel.class_uuid == player_class_uuid
            ]
            for idx, (_, tel) in enumerate(same_class_drivers):
                if tel.is_player:
                    player_class_pos = idx + 1
                    break

        x = rect.x + 10
        y = rect.y + (rect.height - self._font.get_height()) // 2

        if sorted_drivers and player_index >= 0 and player_class_uuid is not None and player_telemetry is not None:
            same_class_drivers = [
                (did, tel) for did, tel in sorted_drivers if tel.class_uuid == player_class_uuid
            ]

            if (session_status.is_running or session_status.is_checkered):
                def format_gap_value(gap_seconds: float | None, lap_diff: int | None) -> str:
                    if lap_diff is not None:
                        laps = abs(lap_diff)
                        lap_label = "LAP" if laps == 1 else "LAPS"
                        return f"+{laps} {lap_label}"
                    if gap_seconds is None:
                        return "--"
                    return f"+{gap_seconds:.3f}"

                leader_gap_seconds: float | None = None
                leader_lap_diff: int | None = None
                next_gap_seconds: float | None = None
                next_lap_diff: int | None = None
                prev_gap_seconds: float | None = None
                prev_lap_diff: int | None = None

                if session.session_type == SessionType.RACE:
                    if same_class_drivers:
                        _, leader_tel = same_class_drivers[0]
                        if leader_tel.is_player:
                            leader_gap_seconds = 0.0
                        else:
                            leader_gap_seconds, leader_lap_diff = self._calculate_gap_to_ahead(
                                player_telemetry,
                                leader_tel,
                            )

                        player_same_class_index = -1
                        for idx, (_, tel) in enumerate(same_class_drivers):
                            if tel.is_player:
                                player_same_class_index = idx
                                break

                        if player_same_class_index > 0:
                            _, ahead_tel = same_class_drivers[player_same_class_index - 1]
                            next_gap_seconds, next_lap_diff = self._calculate_gap_to_ahead(
                                player_telemetry,
                                ahead_tel,
                            )

                        if (
                            player_same_class_index >= 0
                            and player_same_class_index < len(same_class_drivers) - 1
                        ):
                            _, behind_tel = same_class_drivers[player_same_class_index + 1]
                            prev_gap_seconds, prev_lap_diff = self._calculate_gap_to_ahead(
                                behind_tel,
                                player_telemetry,
                            )
                else:
                    time_sorted = sorted(same_class_drivers, key=best_lap_or_inf)
                    player_time_index = -1
                    for idx, (_, tel) in enumerate(time_sorted):
                        if tel.is_player:
                            player_time_index = idx
                            break

                    player_best = player_telemetry.best_lap_time
                    has_player_best = player_best is not None and player_best > 0

                    if time_sorted and has_player_best:
                        leader_best = time_sorted[0][1].best_lap_time
                        if leader_best is not None and leader_best > 0:
                            leader_gap_seconds = max(0.0, player_best - leader_best)

                    if player_time_index > 0 and has_player_best:
                        ahead_best = time_sorted[player_time_index - 1][1].best_lap_time
                        if ahead_best is not None and ahead_best > 0:
                            next_gap_seconds = max(0.0, player_best - ahead_best)

                    if (
                        player_time_index >= 0
                        and player_time_index < len(time_sorted) - 1
                        and has_player_best
                    ):
                        behind_best = time_sorted[player_time_index + 1][1].best_lap_time
                        if behind_best is not None and behind_best > 0:
                            prev_gap_seconds = max(0.0, behind_best - player_best)

                for label, value, color in [
                    (
                        "LEADER GAP",
                        format_gap_value(leader_gap_seconds, leader_lap_diff),
                        (255, 220, 150),
                    ),
                    (
                        "NEXT GAP",
                        format_gap_value(next_gap_seconds, next_lap_diff),
                        (200, 220, 200),
                    ),
                    (
                        "PREV GAP",
                        format_gap_value(prev_gap_seconds, prev_lap_diff),
                        (200, 200, 220),
                    ),
                ]:
                    summary_surf = self._font.render(f"{label} {value}", True, color)
                    screen.blit(summary_surf, (x, y))
                    x += summary_surf.get_width() + 20
            else:
                is_race = session.session_type == SessionType.RACE

                if not is_race:
                    start_sorted = sorted(same_class_drivers, key=best_lap_or_inf)

                    p_idx_time = -1
                    for i, (_, tel) in enumerate(start_sorted):
                        if tel.is_player:
                            p_idx_time = i
                            break

                    if start_sorted:
                        _, leader_tel = start_sorted[0]
                        leader_name = self._shorten_name(self._get_display_name(leader_tel), 12)
                        if leader_tel.best_lap_time and leader_tel.best_lap_time < 999999.0:
                            l_time_str = self._format_lap_time(leader_tel.best_lap_time)
                            leader_text = f"LEADER {leader_name} {l_time_str}"
                        else:
                            leader_text = f"LEADER {leader_name} --:--.---"

                        surf = self._font.render(leader_text, True, (255, 220, 150))
                        screen.blit(surf, (x, y))
                        x += surf.get_width() + 20

                    if p_idx_time > 0:
                        _, ahead_tel = start_sorted[p_idx_time - 1]
                        ahead_name = self._shorten_name(self._get_display_name(ahead_tel), 12)

                        if (
                            player_telemetry.best_lap_time
                            and player_telemetry.best_lap_time < 999999.0
                            and ahead_tel.best_lap_time
                            and ahead_tel.best_lap_time < 999999.0
                        ):
                            gap_val = player_telemetry.best_lap_time - ahead_tel.best_lap_time
                            ahead_text = f"AHEAD {ahead_name} -{gap_val:.3f}"
                        else:
                            ahead_text = f"AHEAD {ahead_name} --"

                        surf = self._font.render(ahead_text, True, (200, 220, 200))
                        screen.blit(surf, (x, y))
                        x += surf.get_width() + 20
                    else:
                        ahead_text = "AHEAD --"
                        surf = self._font.render(ahead_text, True, (200, 220, 200))
                        screen.blit(surf, (x, y))
                        x += surf.get_width() + 20

                    if p_idx_time >= 0 and p_idx_time < len(start_sorted) - 1:
                        _, behind_tel = start_sorted[p_idx_time + 1]
                        behind_name = self._shorten_name(self._get_display_name(behind_tel), 12)

                        if (
                            player_telemetry.best_lap_time
                            and player_telemetry.best_lap_time < 999999.0
                            and behind_tel.best_lap_time
                            and behind_tel.best_lap_time < 999999.0
                        ):
                            gap_val = behind_tel.best_lap_time - player_telemetry.best_lap_time
                            behind_text = f"BEHIND {behind_name} +{gap_val:.3f}"
                        else:
                            behind_text = f"BEHIND {behind_name} --"

                        surf = self._font.render(behind_text, True, (200, 200, 220))
                        screen.blit(surf, (x, y))
                        x += surf.get_width() + 20
                    else:
                        behind_text = "BEHIND --"
                        surf = self._font.render(behind_text, True, (200, 200, 220))
                        screen.blit(surf, (x, y))
                        x += surf.get_width() + 20
                else:
                    if not same_class_drivers:
                        x += 20
                    else:
                        _, leader_tel = same_class_drivers[0]
                        leader_name = self._shorten_name(self._get_display_name(leader_tel), 12)

                        if leader_tel.is_player:
                            leader_text = f"LEADER {leader_name}"
                        else:
                            gap_seconds, lap_diff = self._calculate_gap_to_ahead(player_telemetry, leader_tel)
                            if lap_diff is not None:
                                laps = abs(lap_diff)
                                lap_label = "LAP" if laps == 1 else "LAPS"
                                leader_text = f"LEADER {leader_name} +{laps} {lap_label}"
                            elif gap_seconds is not None:
                                leader_text = f"LEADER {leader_name} +{gap_seconds:.3f}"
                            else:
                                leader_text = f"LEADER {leader_name} --"

                        surf = self._font.render(leader_text, True, (255, 220, 150))
                        screen.blit(surf, (x, y))
                        x += surf.get_width() + 20

                        player_same_class_index = -1
                        for idx, (_, tel) in enumerate(same_class_drivers):
                            if tel.is_player:
                                player_same_class_index = idx
                                break

                        if player_same_class_index > 0:
                            _, ahead_tel = same_class_drivers[player_same_class_index - 1]
                            ahead_name = self._shorten_name(self._get_display_name(ahead_tel), 12)

                            gap_seconds, lap_diff = self._calculate_gap_to_ahead(player_telemetry, ahead_tel)
                            if lap_diff is not None:
                                laps = abs(lap_diff)
                                lap_label = "LAP" if laps == 1 else "LAPS"
                                ahead_text = f"AHEAD {ahead_name} +{laps} {lap_label}"
                            elif gap_seconds is not None:
                                ahead_text = f"AHEAD {ahead_name} +{gap_seconds:.3f}"
                            else:
                                ahead_text = f"AHEAD {ahead_name} --"

                            surf = self._font.render(ahead_text, True, (200, 220, 200))
                            screen.blit(surf, (x, y))
                            x += surf.get_width() + 20
                        else:
                            ahead_text = "AHEAD --"
                            surf = self._font.render(ahead_text, True, (200, 220, 200))
                            screen.blit(surf, (x, y))
                            x += surf.get_width() + 20

                        if player_same_class_index >= 0 and player_same_class_index < len(same_class_drivers) - 1:
                            _, behind_tel = same_class_drivers[player_same_class_index + 1]
                            behind_name = self._shorten_name(self._get_display_name(behind_tel), 12)

                            gap_seconds, lap_diff = self._calculate_gap_to_ahead(behind_tel, player_telemetry)
                            if lap_diff is not None:
                                laps = abs(lap_diff)
                                lap_label = "LAP" if laps == 1 else "LAPS"
                                behind_text = f"BEHIND {behind_name} +{laps} {lap_label}"
                            elif gap_seconds is not None:
                                behind_text = f"BEHIND {behind_name} +{gap_seconds:.3f}"
                            else:
                                behind_text = f"BEHIND {behind_name} --"

                            surf = self._font.render(behind_text, True, (200, 200, 220))
                            screen.blit(surf, (x, y))
                            x += surf.get_width() + 20
                        elif player_same_class_index >= 0:
                            behind_text = "BEHIND --"
                            surf = self._font.render(behind_text, True, (200, 200, 220))
                            screen.blit(surf, (x, y))
                            x += surf.get_width() + 20

        def draw_session_total_controls(start_x: int, total_text: str, *, highlight_total: bool) -> int:
            """Draw session total with --/-/+ /++ adjustment controls and return new x."""
            yellow_accent = YELLOW_ACCENT
            button_font = self._font_small
            mouse_pos = pygame.mouse.get_pos()
            base_h = self._font.get_height()
            button_gap = 4

            def draw_adjust_button(label: str, action: str, x_pos: int) -> int:
                text_surf = button_font.render(label, True, (200, 200, 200))
                btn_h = text_surf.get_height() + 4
                btn_w = max(btn_h, text_surf.get_width() + 8)
                btn_y = y + (base_h - btn_h) // 2
                rect_btn = pygame.Rect(x_pos, btn_y, btn_w, btn_h)
                hit_rect = rect_btn.inflate(4, 4)
                is_hover = hit_rect.collidepoint(mouse_pos)
                pygame.draw.rect(screen, yellow_accent, rect_btn, width=1, border_radius=4)
                if is_hover:
                    text_surf = button_font.render(label, True, (255, 255, 255))
                text_rect = text_surf.get_rect(center=rect_btn.center)
                screen.blit(text_surf, text_rect)
                self._multiplier_buttons[action] = hit_rect
                return x_pos + btn_w + button_gap

            current_x = draw_adjust_button("--", "session_total_dec_large", start_x)
            current_x = draw_adjust_button("-", "session_total_dec_small", current_x)
            total_surf = self._font.render(
                total_text,
                True,
                (0, 0, 0) if highlight_total else (220, 220, 220),
            )
            total_w = total_surf.get_width()
            total_h = total_surf.get_height()
            total_rect = pygame.Rect(
                current_x,
                y + (base_h - total_h) // 2 - 2,
                total_w + 8,
                total_h + 4,
            )
            if highlight_total:
                pygame.draw.rect(screen, yellow_accent, total_rect, border_radius=4)
                screen.blit(total_surf, total_surf.get_rect(center=total_rect.center))
            else:
                screen.blit(total_surf, (current_x, y))
            current_x += total_rect.width + button_gap
            current_x = draw_adjust_button("+", "session_total_inc_small", current_x)
            current_x = draw_adjust_button("++", "session_total_inc_large", current_x)
            return current_x

        if session_status.is_pre:
            if session.race_type is None:
                raise RuntimeError("Race type missing while rendering session label in header")
            session_label = session.session_type.value.upper()
            label_surf = self._font.render(session_label, True, (220, 220, 220))
            screen.blit(label_surf, (x, y))
            x += label_surf.get_width() + 12
            # The scheduled length can still be in flight (LMU's REST probe
            # answers asynchronously), so render a placeholder rather than
            # refusing to draw the pre-session header at all.
            adjusted_total = self._get_adjusted_session_total(session)
            if session.race_type == RaceType.LAP:
                total_text = UNKNOWN_SESSION_TOTAL_TEXT if adjusted_total is None else f"{int(adjusted_total)} LAPS"
                x = draw_session_total_controls(x, total_text, highlight_total=False)
                laps_label_surf = self._font.render("LAPS", True, (220, 220, 220))
                screen.blit(laps_label_surf, (x, y))
                x += laps_label_surf.get_width() + 20
                x += 20
            elif session.race_type == RaceType.TIME:
                total_text = (
                    UNKNOWN_SESSION_TOTAL_TEXT
                    if adjusted_total is None
                    else self._format_session_time(adjusted_total)
                )
                x = draw_session_total_controls(x, total_text, highlight_total=True)
                minutes_label_surf = self._font.render("MINUTES", True, (220, 220, 220))
                screen.blit(minutes_label_surf, (x, y))
                x += minutes_label_surf.get_width() + 20
                x += 20
            else:
                raise ValueError(f"Unknown race type: {session.race_type}")
        elif (session_status.is_running or session_status.is_checkered):
            if session.race_type is None:
                raise RuntimeError("Race type missing while rendering active race countdown in header")

            adjusted_total = self._get_adjusted_session_total(session)
            if session.session_progress is None:
                raise RuntimeError("Session progress missing while rendering countdown in header")
            if adjusted_total is None:
                countdown_text = f"{SESSION_COUNTDOWN_PREFIX} {UNKNOWN_SESSION_TOTAL_TEXT}"
            elif session.race_type == RaceType.LAP:
                # Through the resolver, not by hand: session_progress is a
                # 1-BASED CURRENT LAP on every producer (ac_connector writes
                # `completed_laps + 1`, lmu and acc write lap_number).
                laps_remaining = resolve_session_length(
                    race_type=session.race_type,
                    session_total=adjusted_total,
                    overloaded_total=None,
                    session_progress=session.session_progress,
                ).remaining_laps
                countdown_text = f"{SESSION_COUNTDOWN_PREFIX} {laps_remaining} LAPS"
            elif session.race_type == RaceType.TIME:
                remaining_seconds = max(0.0, adjusted_total - session.session_progress)
                countdown_text = f"{SESSION_COUNTDOWN_PREFIX} {self._format_session_time(remaining_seconds)}"
            else:
                raise ValueError(f"Unknown race type: {session.race_type}")

            countdown_surf = self._font.render(countdown_text, True, (255, 220, 150))
            screen.blit(countdown_surf, (x, y))
            x += countdown_surf.get_width() + 20

        if session_status.is_live:
            right_x = rect.right - 10
            font = self._font_small
            mouse_pos = pygame.mouse.get_pos()

            def draw_control_rtl(key_prefix: str, value: float, right_edge: int) -> int:
                """Draw control from right to left, return new right edge."""
                yellow_accent = YELLOW_ACCENT

                inc_btn_text = "+"
                inc_surf = font.render(inc_btn_text, True, (200, 200, 200))
                inc_h = inc_surf.get_height() + 4
                min_w = int(inc_h * 0.95)
                inc_w = min_w

                right_edge -= inc_w
                inc_rect = pygame.Rect(right_edge, y - 2, inc_w, inc_h)
                hit_rect_inc = inc_rect.inflate(4, 4)
                is_hover_inc = hit_rect_inc.collidepoint(mouse_pos)

                pygame.draw.rect(screen, yellow_accent, inc_rect, width=1, border_radius=4)
                if is_hover_inc:
                    inc_surf = font.render(inc_btn_text, True, (255, 255, 255))

                text_rect_inc = inc_surf.get_rect(center=inc_rect.center)
                screen.blit(inc_surf, text_rect_inc)
                self._multiplier_buttons[f"{key_prefix}_inc"] = hit_rect_inc
                right_edge -= 8

                val_text = f"{value:.1f}x"
                val_surf = font.render(val_text, True, (0, 0, 0))
                val_w = val_surf.get_width() + 12
                val_h = val_surf.get_height() + 6

                right_edge -= val_w
                bg_rect = pygame.Rect(right_edge, y - 3, val_w, val_h)
                pygame.draw.rect(screen, yellow_accent, bg_rect, border_radius=4)
                val_text_rect = val_surf.get_rect(center=bg_rect.center)
                screen.blit(val_surf, val_text_rect)
                right_edge -= 8

                dec_btn_text = "-"
                dec_surf = font.render(dec_btn_text, True, (200, 200, 200))
                dec_h = dec_surf.get_height() + 4
                dec_w = min_w

                right_edge -= dec_w
                dec_rect = pygame.Rect(right_edge, y - 2, dec_w, dec_h)
                hit_rect = dec_rect.inflate(4, 4)
                is_hover = hit_rect.collidepoint(mouse_pos)

                pygame.draw.rect(screen, yellow_accent, dec_rect, width=1, border_radius=4)
                if is_hover:
                    dec_surf = font.render(dec_btn_text, True, (255, 255, 255))

                text_rect = dec_surf.get_rect(center=(dec_rect.center[0], dec_rect.center[1] - 1))
                screen.blit(dec_surf, text_rect)
                self._multiplier_buttons[f"{key_prefix}_dec"] = hit_rect

                return right_edge

            right_x = draw_control_rtl("tire", tire_multiplier, right_x)
            right_x -= 8
            tire_label = font.render("TIRE:", True, (255, 220, 150))
            right_x -= tire_label.get_width()
            screen.blit(tire_label, (right_x, y))
            right_x -= 20

            if not (session_status.is_running or session_status.is_checkered):
                right_x = draw_control_rtl("fuel", fuel_multiplier, right_x)
                right_x -= 8
                fuel_label = font.render("FUEL:", True, (255, 220, 150))
                right_x -= fuel_label.get_width()
                screen.blit(fuel_label, (right_x, y))
                right_x -= 20

            if player_telemetry:
                if session.track_temp_bucket is None:
                    raise RuntimeError("Track temperature bucket missing while rendering temperature display in header")
                if session.track_wetness_bucket is None:
                    raise RuntimeError("Track wetness bucket missing while rendering wetness display in header")
                temp_text = self._temperature_bucket_name(session.track_temp_bucket)
                wetness_text = self._wetness_bucket_name(session.track_wetness_bucket)
                weather_text = f"{temp_text} {wetness_text}"
                temp_surf = self._font.render(weather_text, True, (220, 220, 220))
                right_x -= temp_surf.get_width()
                screen.blit(temp_surf, (right_x, y))
                right_x -= 15

                pos_text = f"P{player_class_pos or '?'}"
                pos_surf = self._font.render(pos_text, True, (255, 255, 255))
                right_x -= pos_surf.get_width()
                screen.blit(pos_surf, (right_x, y))
    
    def _render_strategy_content(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        player_telemetry: Optional[DriverTelemetry],
        pit_strategy: Optional[RaceStrategy],
        session_info: Optional[TelemetrySession],
        fuel_multiplier: float = 1.0,
        tire_multiplier: float = 1.0,
        *,
        session_status: SessionStatus,
    ) -> None:
        """Render strategy strip with evenly spaced fields within the panel."""
        if pit_strategy is not None and not isinstance(pit_strategy, RaceStrategy):
            raise TypeError(f"pit_strategy must be RaceStrategy, got {type(pit_strategy).__name__}")

        padding = 10
        font = self._font_small
        text_color = (220, 220, 220)
        
        strategy = pit_strategy
        
        current_x = rect.x + padding
        y = rect.y + (rect.height - font.get_height()) // 2

        if session_status.is_pre:
            if strategy and strategy.stints:
                first_stint = strategy.stints[0]
                fuel_liters = math.ceil(first_stint.start_fuel_liters)
                compound = first_stint.compound.upper()
                message = f"LOAD {fuel_liters:>3} LITER OF FUEL, START ON {compound:<25}"
                surf = font.render(message, True, text_color)
                screen.blit(surf, (current_x, y))
            return

        if not (session_status.is_running or session_status.is_checkered):
            return

        current_lap = 0
        if player_telemetry:
            current_lap = player_telemetry.lap_number or 0

        cumulative_laps = 0
        current_stint_idx = -1
        if strategy:
            for i, stint in enumerate(strategy.stints):
                if current_lap < cumulative_laps + stint.laps:
                    current_stint_idx = i
                    break
                cumulative_laps += stint.laps

            if current_stint_idx == -1 and strategy.stints:
                current_stint_idx = len(strategy.stints) - 1

        fuel_liters = player_telemetry.fuel_liters if player_telemetry else None
        fuel_capacity = player_telemetry.fuel_capacity_liters if player_telemetry else None
        if fuel_liters is not None:
            if fuel_capacity is not None:
                fuel_text = f"FUEL {fuel_liters:.1f}/{fuel_capacity:.0f} LITERS"
            else:
                fuel_text = f"FUEL {fuel_liters:.1f} LITERS"
        elif strategy and strategy.stints:
            planned_fuel = math.ceil(strategy.stints[0].start_fuel_liters)
            fuel_text = f"FUEL {planned_fuel:.0f} LITERS"
        else:
            fuel_text = "FUEL —"

        if strategy is None or current_stint_idx < 0 or not strategy.stints:
            current_stint = None
        else:
            current_stint = strategy.stints[current_stint_idx]

        # PIT IN (lap forecast for next pit)
        if strategy is None:
            pit_in_text = " PIT IN — LAPS"
        elif current_stint_idx + 1 >= len(strategy.stints):
            pit_in_text = " RACE TO END"
        else:
            next_stint = strategy.stints[current_stint_idx + 1]
            cumulative_laps_before_next = sum(s.laps for s in strategy.stints[:current_stint_idx + 1])
            pit_lap = cumulative_laps_before_next
            laps_until_pit = pit_lap - current_lap
            if laps_until_pit > 1:
                pit_in_text = f" PIT IN {laps_until_pit} LAPS"
            else:
                pit_in_text = " PIT NEXT LAP"

        # LAPS FUEL SAVING (classification from current_stint.fuel_saving_factor)
        if current_stint is not None:
            fuel_saving_factor = max(current_stint.fuel_saving_factor, current_stint.extra_fuel_saving_factor)
            if fuel_saving_factor == 0.0:
                fuel_saving_text = " FUEL SAVING NONE"
            elif fuel_saving_factor <= 0.045:
                fuel_saving_text = " FUEL SAVING MINIMAL"
            elif fuel_saving_factor <= 0.075:
                fuel_saving_text = " FUEL SAVING MEDIUM"
            else:
                fuel_saving_text = " FUEL SAVING SEVERE"
        else:
            fuel_saving_text = " FUEL SAVING —"

        # TAKE ON (fuel for next stint)
        if strategy is None :
            take_on_text = " FILL TO — LITERS"
        elif current_stint_idx + 1 >= len(strategy.stints):
            take_on_text = ""
        else:
            next_stint = strategy.stints[current_stint_idx + 1]
            take_on_text = f" FILL TO {next_stint.start_fuel_liters:.0f} LITERS"

        # TYRE (based on is_tyre_change_stop + compound)
        if strategy is None:
            tyre_text = "TYRE —"
        elif current_stint_idx + 1 >= len(strategy.stints):
            tyre_text = ""
        else:
            next_stint = strategy.stints[current_stint_idx + 1]
            if next_stint.is_tyre_change_stop:
                tyre_text = f" CHANGE TO {next_stint.compound.upper()}"
            else:
                tyre_text = " NO TYRE CHANGE"

        def build_strategy_texts(compact_level: int) -> list[str]:
            if compact_level == 0:
                return [fuel_text, pit_in_text, fuel_saving_text, take_on_text, tyre_text]
            short_pit = pit_in_text.replace("PIT IN", "PIT")
            short_take = take_on_text.replace("TAKE ON", "TAKE").replace(" LITERS", "L")
            short_fuel_saving = (
                fuel_saving_text
                .replace("LAPS FUEL SAVING ", "SAVE ")
                .replace("MINIMAL", "MIN")
                .replace("MEDIUM", "MED")
                .replace("SEVERE", "SEV")
            )
            short_tyre = tyre_text.replace("TYRE CHANGE TO ", "TYRE ").replace("TYRE CHANGE", "TYRE CHG")
            if compact_level == 1:
                short_fuel = fuel_text.replace(" LITERS", "L")
            else:
                short_fuel = fuel_text.replace("FUEL ", "F ").replace(" LITERS", "L")
            return [short_fuel, short_pit, short_fuel_saving, short_take, short_tyre]

        available_width = rect.width - padding * 2
        y = rect.y + (rect.height - font.get_height()) // 2
        gap_options = [16, 10, 6, 2]
        texts = build_strategy_texts(0)
        chosen_gap = gap_options[-1]

        def total_width_for(text_items: list[str], gap: int) -> int:
            text_width = sum(font.size(text)[0] for text in text_items)
            return text_width + gap * (len(text_items) - 1)

        for compact_level in range(3):
            texts = build_strategy_texts(compact_level)
            for gap in gap_options:
                if total_width_for(texts, gap) <= available_width:
                    chosen_gap = gap
                    break
            if total_width_for(texts, chosen_gap) <= available_width:
                break

        x = rect.x + padding
        for text in texts:
            surf = font.render(text, True, text_color)
            screen.blit(surf, (x, y))
            x += surf.get_width() + 0


    def _reset_session_total_adjustments(self, session_id: object) -> None:
        self._session_total_time_adjust_seconds = 0.0
        self._session_total_lap_adjust = 0
        self._session_adjust_session_id = session_id

    def _resolve_session_total_adjustment(self, action: str, race_type: RaceType) -> float:
        """Resolve a session total adjustment delta based on action and race type."""
        if race_type == RaceType.TIME:
            if action == "session_total_dec_large":
                return -1800.0
            if action == "session_total_dec_small":
                return -300.0
            if action == "session_total_inc_small":
                return 300.0
            if action == "session_total_inc_large":
                return 1800.0
        if race_type == RaceType.LAP:
            if action == "session_total_dec_large":
                return -10.0
            if action == "session_total_dec_small":
                return -1.0
            if action == "session_total_inc_small":
                return 1.0
            if action == "session_total_inc_large":
                return 10.0
        raise ValueError(f"Unsupported session total adjustment action: {action}")

    def _get_adjusted_session_total(self, session: TelemetrySession) -> Optional[float]:
        """Return session total including user adjustments, or None when the length is not known yet.

        An unknown length is a transient state; callers render a placeholder.
        """
        if session.race_type is None:
            raise RuntimeError("Race type missing while getting adjusted session total")
        base_total = session.overloaded_session_total
        if base_total is None:
            base_total = session.session_total
        if base_total is None:
            return None
        if session.race_type == RaceType.TIME:
            base_total = self._get_time_total_base(session, base_total)
            total = base_total + self._session_total_time_adjust_seconds
            return max(self._minimum_time_total_seconds(), total)
        if session.race_type == RaceType.LAP:
            total = base_total + float(self._session_total_lap_adjust)
            return max(0.0, total)
        raise ValueError(f"Unknown race type: {session.race_type}")

    def _minimum_time_total_seconds(self) -> float:
        return 300.0

    def _get_time_total_base(self, session: TelemetrySession, base_total: float | None = None) -> float:
        resolved_total = base_total
        if resolved_total is None:
            resolved_total = session.overloaded_session_total
        if resolved_total is None:
            resolved_total = session.session_total
        if resolved_total is None:
            raise RuntimeError("Session total missing while getting time total base")
        return max(self._minimum_time_total_seconds(), resolved_total)

    def _format_session_time(self, time_seconds: float) -> str:
        """Format time as MM:SS, or HH:MM:SS for sessions longer than 59 minutes."""
        total_seconds = max(0, int(time_seconds))
        if total_seconds >= 3600:
            hours = total_seconds // 3600
            minutes = (total_seconds % 3600) // 60
            seconds = total_seconds % 60
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes:02d}:{seconds:02d}"

    def _calculate_track_visualization_bounds(
        self,
        track_info: Optional[SegmentedTrack],
    ) -> None:
        border = 20
        if not track_info or not track_info.reference_lap:
            return
        segments = track_info.reference_lap.segments

        valid_segments = [s for s in segments if s.position]
        if not valid_segments:
            return

        panels = LayoutHelper.compute_rects(self._width, self._height)
        map_width = panels.map_panel.width
        map_height = panels.map_panel.height

        min_x = min(s.position.x for s in valid_segments)
        max_x = max(s.position.x for s in valid_segments)
        min_y = min(s.position.z for s in valid_segments)
        max_y = max(s.position.z for s in valid_segments)

        scale_x = (map_width - 2 * border) / (max_x - min_x)
        scale_y = (map_height - 2 * border) / (max_y - min_y)

        self._scale = scale_x if scale_x < scale_y else scale_y

        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2

        self._shift_x = (map_width / 2) - (center_x * self._scale)
        self._shift_y = (map_height / 2) - (center_y * self._scale)

    def _render_tooltip(
        self,
        segment_data: object,
        position: Sequence[int],
        segment_index: int,
        screen: pygame.Surface,
    ) -> None:
        if not segment_data:
            return

        bg_color = (40, 40, 40, 200)
        text_color = (255, 255, 255)
        padding = 5
        line_spacing = 2

        lines = []
        lines.append(
            f"Speed: {segment_data.speed:.1f} kph"
            if segment_data.speed is not None
            else "Speed: N/A"
        )
        lines.append(
            f"Angle: {segment_data.angle:.2f}"
            if segment_data.angle is not None
            else "Angle: N/A"
        )
        lines.append(
            f"Accel Lon: {segment_data.accel_data_lon/9.8:.2f} G"
            if hasattr(segment_data, "accel_data_lon")
            and segment_data.accel_data_lon is not None
            else "Accel Lon: N/A"
        )
        lines.append(
            f"Accel Lat: {segment_data.accel_data_lat/9.8:.2f} G"
            if hasattr(segment_data, "accel_data_lat")
            and segment_data.accel_data_lat is not None
            else "Accel Lat: N/A"
        )
        phase_name = (
            PHASE_MAP.get(segment_data.phase, str(segment_data.phase))
            if segment_data.phase is not None
            else "N/A"
        )
        lines.append(f"Phase: {phase_name}")
        lines.append(f"Index: {segment_index}")

        rendered_lines = [self._font.render(line, True, text_color) for line in lines]

        max_width = max(line.get_width() for line in rendered_lines)
        total_height = (
            sum(line.get_height() for line in rendered_lines)
            + (len(lines) - 1) * line_spacing
        )
        bg_width = max_width + 2 * padding
        bg_height = total_height + 2 * padding

        tooltip_x = position[0] + 10
        tooltip_y = position[1] + 10

        if tooltip_x + bg_width > self._width:
            tooltip_x = position[0] - bg_width - 10
        if tooltip_y + bg_height > self._height:
            tooltip_y = position[1] - bg_height - 10

        tooltip_surface = pygame.Surface((bg_width, bg_height), pygame.SRCALPHA)
        tooltip_surface.fill(bg_color)
        screen.blit(tooltip_surface, (tooltip_x, tooltip_y))

        current_y = tooltip_y + padding
        for line_surface in rendered_lines:
            screen.blit(line_surface, (tooltip_x + padding, current_y))
            current_y += line_surface.get_height() + line_spacing

    def _format_lap_time(self, seconds: float | None) -> str:
        if seconds is None:
            return "N/A"
        if seconds <= 0:
            return "N/A"
        minutes = int(seconds // 60)
        remainder = seconds - minutes * 60
        return f"{minutes}:{remainder:06.3f}"

    def _wetness_bucket_name(self, bucket_idx: int | None) -> str:
        """Return wetness bucket name only (without range)."""
        names = ["Dry", "Damp", "Wet", "Heavy"]
        if bucket_idx is None or bucket_idx not in range(len(names)):
            return "Unknown"
        return names[bucket_idx]

    def _wetness_bucket_label(self, bucket_idx: int | None) -> str:
        names = ["Dry", "Damp", "Wet", "Heavy"]
        if bucket_idx is None or bucket_idx not in range(len(WETNESS_BUCKETS)):
            return "Unknown"
        lo, hi = WETNESS_BUCKETS[bucket_idx]
        name = names[bucket_idx] if bucket_idx < len(names) else f"Bucket {bucket_idx}"
        return f"{name} ({lo}-{hi}%)"

    def _temperature_bucket_name(self, bucket_idx: int | None) -> str:
        """Return temperature bucket name only (without range)."""
        if bucket_idx is None:
            return "Unknown"
        if bucket_idx == 0:
            return "Cold"
        if bucket_idx == 1:
            return "Temperate"
        if bucket_idx == 2:
            return "Hot"
        return f"Bucket {bucket_idx}"

    def _temperature_bucket_label(self, bucket_idx: int | None) -> str:
        if bucket_idx is None:
            return "Unknown"
        if bucket_idx == 0:
            return "Cold (<=15C)"
        if bucket_idx == 1:
            return "Temperate (16-30C)"
        if bucket_idx == 2:
            return "Hot (>30C)"
        return f"Bucket {bucket_idx}"

