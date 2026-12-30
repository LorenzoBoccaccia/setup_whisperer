# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A lap change always closes the player's lap buffer, recorded or not."""
import unittest
from unittest.mock import MagicMock
from uuid import uuid4

from game_monitor.tracking.lap_validator import LapValidator
from game_monitor.tracking.player_telemetry_handler import PlayerTelemetryHandler
from models.core import GameState
from player_laps import player_frame


def _frame(lap_number, time_from_lap_start_ms, lap_distance_meters):
    return player_frame(
        lap_number=lap_number,
        time_from_lap_start_ms=time_from_lap_start_ms,
        lap_distance_meters=lap_distance_meters,
        current_tyre_age_laps=0.0,
    )


class PlayerLapChangeTests(unittest.TestCase):
    def setUp(self):
        self.handler = PlayerTelemetryHandler(
            lap_validator=LapValidator(),
            driver_index=MagicMock(),
            segment_tracker=MagicMock(),
        )
        self.session = MagicMock(session_id=uuid4(), track_length_meters=1000.0)

    def _ingest(self, frame, lap_time_seconds=None):
        return self.handler.ingest_frame(
            telemetry=frame,
            reset_segment=False,
            flag_yellow=False,
            flag_other=False,
            lap_time_seconds=lap_time_seconds,
            session=self.session,
            session_state_manager=MagicMock(),
            game_state=GameState.ACTIVE,
            tracking_connector=MagicMock(),
        )

    def test_a_dropped_lap_does_not_keep_the_buffer(self):
        self._ingest(_frame(1, 5000.0, 100.0))
        self._ingest(_frame(1, 1000.0, 900.0))

        completed = self._ingest(_frame(2, 0.0, 1.0))

        self.assertIsNone(completed)
        self.assertEqual(self.handler.current_lap.lap_number, 2)
        self._ingest(_frame(2, 500.0, 20.0))
        self.assertEqual(len(self.handler.current_lap.frames), 2)


if __name__ == "__main__":
    unittest.main()
