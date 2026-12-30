# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from typing import TYPE_CHECKING
from coaching.coach_group import CoachGroup
from models.track import SectorBenchmark, SegmentedTrack, SEGMENT_LENGTH
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

class GatekeeperCoach(CoachGroup):
    MIN_STRAIGHT_SECONDS = 5.0  # minimum quiet-straight duration before delegating to coaches
    PROXIMITY_BUFFER_METERS = 150.0  # suppress coaching when another driver is within this range

    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        straight_time = 0.0
        braking_idx = benchmark.braking_start_idx

        limit_idx = braking_idx if braking_idx is not None else len(benchmark.segments)

        for i in range(limit_idx):
            segment = benchmark.segments[i]
            if segment.speed and segment.speed > 0:
                speed_ms = segment.speed / 3.6
                straight_time += SEGMENT_LENGTH / speed_ms

        if straight_time <= self.MIN_STRAIGHT_SECONDS:
            return

        nearby_drivers = drivers.get_within_distance(player, distance_m=self.PROXIMITY_BUFFER_METERS)

        if nearby_drivers:
            return

        super().on_sector_change(track_info, benchmark, player, drivers, current_session)
