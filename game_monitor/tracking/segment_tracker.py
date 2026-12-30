# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
from typing import Dict, Optional

from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, TelemetrySegment
from utils.constants import SEGMENT_LENGTH_M


class SegmentTracker:

    def __init__(self, segment_length_m: float = SEGMENT_LENGTH_M):
        self._segment_length_m = segment_length_m
        self._last_segment_index: Dict[str, int] = {}

    def reset_tracking(self, driver_id: str) -> None:
        self._last_segment_index[driver_id] = -1
    
    def maybe_emit_segment(
        self,
        telemetry: DriverTelemetry,
        session: TelemetrySession,
    ) -> Optional[TelemetrySegment]:
        distance = telemetry.lap_distance_meters
        segment_count = max(1, math.ceil(session.track_length_meters / self._segment_length_m))
        segment_index = int(distance // self._segment_length_m)
        if segment_index >= segment_count:
            segment_index = segment_index % segment_count
        
        last_segment = self._last_segment_index.get(telemetry.driver_id, -1)
        if segment_index == last_segment:
            return None
        
        segment = TelemetrySegment(
            session_id=session.session_id,
            driver_id=telemetry.driver_id,
            lap_number=telemetry.lap_number,
            segment_index=segment_index,
            elapsed_seconds=telemetry.time_from_lap_start_ms / 1000.0,
        )
        
        self._last_segment_index[telemetry.driver_id] = segment_index
        return segment
    
    def clear(self) -> None:
        self._last_segment_index.clear()
