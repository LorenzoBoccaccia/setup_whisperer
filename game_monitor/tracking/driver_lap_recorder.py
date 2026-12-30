# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Optional
from collections import deque


if TYPE_CHECKING:
    from game_monitor.connectors.tracking_connector import TrackingConnector
    from game_monitor.tracking.driver_registry import DriverRegistry
from models.session import TelemetrySession
from models.telemetry import TelemetryLap

from game_monitor.events.driver_performance import DriverLapStats
from game_monitor.tracking.lap_validator import LapValidator, assess_completed_lap, log_rejected_lap
from utils.time_format import format_laptime

logger = logging.getLogger(__name__)


class DriverLapRecorder:
    """Handles lap finalization, recording, and event emission for non-player drivers."""


    def __init__(
        self,
        lap_validator: LapValidator,
        driver_index: DriverRegistry,
        tracking_connector: Optional["TrackingConnector"] = None,
    ):
        self._lap_validator = lap_validator
        self._driver_index = driver_index
        self._tracking_connector = tracking_connector
        self._state_lock = threading.RLock()
        self._deferred_logs: deque = deque(maxlen=100)
    
    def finalize_lap(
        self,
        driver_id: str,
        lap_obj: TelemetryLap,
        lap_time_hint: Optional[float],
        session: TelemetrySession,
        weather: "WeatherInfo",
        session_info: TelemetrySession,
        tracking_connector: Optional["TrackingConnector"] = None,
    ):
        last_frame = lap_obj.latest_frame
        if last_frame is None:
            return None
        lap_number = lap_obj.lap_number

        track_length = session.track_length_meters
        final_lap_dist = last_frame.lap_distance_meters
        overdrive_ratio = final_lap_dist / track_length if track_length > 0 else 0.0
        logger.info(
            "Lap finalized (driver): driver=%s lap=%d final_mLapDist=%.2fm track_length=%.2fm overdrive_ratio=%.4f",
            driver_id,
            lap_number,
            final_lap_dist,
            track_length,
            overdrive_ratio,
        )

        if not assess_completed_lap(lap_obj, lap_time_hint, track_length):
            return
        lap_time_seconds = lap_obj.lap_time_seconds
        is_valid = lap_obj.is_valid

        first_frame = lap_obj.frames[0]
        stats = DriverLapStats(
             lap_number=lap_number,
             lap_time_seconds=lap_time_seconds,
             is_valid=lap_obj.is_racing_valid,
             pit_entry=last_frame.is_in_pit,
             pit_exit=first_frame.is_in_pit,
             teleport_to_pit=False
        )
        self._driver_index.record_lap(driver_id, stats)

        if not is_valid:
            self._deferred_logs.append(lap_obj)

        self._driver_index.emit_lap_recorded(
            driver=last_frame,
            drivers=self._driver_index,
            completed_lap=lap_obj,
            session=session,
        )
        
        # Completed laps are handed straight to the consumer; no internal buffer.

        segment_count = lap_obj.segment_count
        missing_segments = lap_obj.missing_segments
        segments_covered = segment_count - len(missing_segments)
        coverage_pct = (segments_covered / segment_count) * 100.0
        avg_samples_per_segment = len(lap_obj.frames) / segment_count if segment_count > 0 else float("nan")
        
        key = (
            f"{session.simulator_name}|{session.track_name} "
            f"wet={weather.wetness_bucket} temp={weather.temperature_bucket} "
            f"car={first_frame.car_name}"
        )
        logger.info(
            "Lap %s recorded: %s (valid=%s, uuid=%s) key=%s coverage=%.1f%% segments=%s/%s avg_samples_per_segment=%.2f",
            lap_obj.lap_number,
            format_laptime(lap_obj.lap_time_seconds),
            lap_obj.is_valid,
            lap_obj.lap_uuid,
            key,
            coverage_pct,
            segments_covered,
            segment_count,
            avg_samples_per_segment,
        )
        
    
    def clear(self) -> None:
        with self._state_lock:
            pass
    
    def flush_deferred_logs(self) -> None:
        while self._deferred_logs:
            log_rejected_lap(self._deferred_logs.popleft())
