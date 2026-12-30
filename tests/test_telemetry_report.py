# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Coherence tests for the copy-lap report, driven by a real recorded lap."""
import pickle
import sqlite3
import sys
import unittest
from pathlib import Path
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from coaching.telemetry_report import build_telemetry_report
from models.core.game_quirks import TYRE_TEMPS_NOT_MEASURED, GameContext
from models.session import SessionFlag, SessionStatus, SessionType, TelemetrySession
from models.track.segmented_lap import SegmentedLap
from models.track.segmented_track import SegmentedTrack

LAP_DB = REPO_ROOT / "test_records.database"


def _load_recorded_lap():
    """Fastest stored player lap plus the bucket key it was set in."""
    with sqlite3.connect(LAP_DB) as conn:
        row = conn.execute(
            "SELECT layout_length, wetness, temperature, tyre_compound, simulator, track, payload "
            "FROM lap_buckets WHERE is_player_lap = 1 LIMIT 1"
        ).fetchone()
    if row is None:
        raise AssertionError(f"No stored player lap in {LAP_DB}")
    layout_length, wetness, temperature, compound, simulator, track = row[:6]
    return pickle.loads(row[6]).top_laps[0], {
        "layout_length": layout_length,
        "wetness": wetness,
        "temperature": temperature,
        "compound": compound,
        "simulator": simulator,
        "track": track,
    }


def _segmented(lap, key):
    """Rebuild a reference the way race_engineer._build_segmented_from_laps does."""
    reference = SegmentedLap(key["layout_length"], tyre_compound=key["compound"])
    reference.put_data(lap)
    return reference


def _session(lap, key):
    return TelemetrySession(
        session_id=uuid4(),
        simulator_name=key["simulator"],
        track_name=key["track"],
        track_length_meters=key["layout_length"],
        status=SessionStatus.PRACTICE,
        flag=SessionFlag.GREEN,
        session_time_seconds=0.0,
        track_wetness_bucket=key["wetness"],
        track_temp_bucket=key["temperature"],
        player_car_name=lap.car_name,
        player_car_class="GT3",
        player_name="tester",
        player_compound=key["compound"],
    )


def _report_lines(segmented_lap, lap, track_info, key, game_context=None):
    blocks = build_telemetry_report(
        segmented_lap=segmented_lap,
        telemetry_lap=lap,
        track_info=track_info,
        session_info=_session(lap, key),
        wetness_bucket=key["wetness"],
        temp_bucket=key["temperature"],
        car_width_m=2.0,
        game_context=game_context,
    )
    return [line for block in blocks for line in block.splitlines()]


class TestTelemetryReportCoherence(unittest.TestCase):
    def setUp(self):
        if not LAP_DB.exists():
            self.skipTest(f"{LAP_DB} not available")
        self.lap, self.key = _load_recorded_lap()

    def test_lap_against_itself_reports_no_corner_speed_deficit(self):
        """A lap is not slower than itself through any corner."""
        reference = _segmented(self.lap, self.key)
        track_info = SegmentedTrack(self.key["simulator"], self.key["track"], self.key["layout_length"])
        track_info.reference_lap = reference

        lines = _report_lines(reference, self.lap, track_info, self.key)
        speed_lines = [l.strip() for l in lines if l.strip().startswith("Sector Min Speed")]
        self.assertTrue(speed_lines, "report produced no corner speed lines")
        for line in speed_lines:
            self.assertTrue(line.endswith("(+0.0)"), line)
        delta_lines = [l for l in lines if l.startswith("Segment Delta:")]
        self.assertEqual(len(delta_lines), len(reference.sector_spans()))
        for line in delta_lines:
            self.assertIn("Player matches reference time", line)

    def test_header_names_the_reference_the_deltas_used(self):
        """The header follows the frozen reference, not the live track one."""
        captured = _segmented(self.lap, self.key)
        moved_on = _segmented(self.lap, self.key)
        moved_on.lap_time = captured.lap_time - 5.0

        track_info = SegmentedTrack(self.key["simulator"], self.key["track"], self.key["layout_length"])
        track_info.reference_lap = moved_on

        lines = _report_lines(captured, self.lap, track_info, self.key)
        header = next(l for l in lines if l.startswith("Player Lap Time"))
        quoted = header.split("Reference Lap Time:")[1]

        minutes, seconds = divmod(captured.lap_time, 60)
        self.assertIn(f"{int(minutes)}:{seconds:06.3f}", quoted)


class TestTelemetryReportGameContext(unittest.TestCase):
    """Where the lap came from, and what that source cannot tell you."""

    def setUp(self):
        if not LAP_DB.exists():
            self.skipTest(f"{LAP_DB} not available")
        self.lap, self.key = _load_recorded_lap()
        self.reference = _segmented(self.lap, self.key)
        self.track_info = SegmentedTrack(
            self.key["simulator"], self.key["track"], self.key["layout_length"]
        )
        self.track_info.reference_lap = self.reference

    def _lines(self, game_context=None):
        return _report_lines(self.reference, self.lap, self.track_info, self.key, game_context)

    def test_the_connector_names_the_game_and_the_quirks_are_listed(self):
        context = GameContext(
            game_name="BeamNG.drive",
            connector="BeamNGConnector",
            quirks=(TYRE_TEMPS_NOT_MEASURED,),
        )
        lines = self._lines(context)
        header = next(l for l in lines if l.startswith("GAME:"))
        self.assertIn("BeamNG.drive", header)
        self.assertIn("Telemetry Source: BeamNG.drive via BeamNGConnector", lines)
        self.assertTrue(
            any(TYRE_TEMPS_NOT_MEASURED.code in l for l in lines),
            "the quirk that says the temperatures are placeholders never reached the report",
        )

    def test_without_a_connector_the_report_falls_back_to_the_stored_label(self):
        # A lap replayed out of storage has no live connector to ask, and must
        # still name its simulator rather than going anonymous.
        lines = self._lines(None)
        header = next(l for l in lines if l.startswith("GAME:"))
        self.assertIn(self.key["simulator"].replace("_", " "), header)
        self.assertFalse([l for l in lines if l.startswith("Telemetry Source:")])

    def test_every_sector_reports_the_tread_breakdown(self):
        lines = self._lines()
        tread = [l for l in lines if l.startswith("Tyre Tread Temps C")]
        spread = [l for l in lines if l.startswith("Tyre Tread Spread")]
        core = [l for l in lines if l.startswith("Tyre Core Temps C")]
        sectors = [l for l in lines if l.startswith("Sector: ")]
        self.assertTrue(sectors, "report produced no sectors")
        self.assertEqual(len(tread), len(sectors))
        self.assertEqual(len(spread), len(sectors))
        self.assertEqual(len(core), len(sectors))
        for label in ("FL", "FR", "RL", "RR"):
            self.assertIn(label, tread[0])

    def test_a_lap_stored_before_the_bands_existed_still_renders(self):
        """Old laps carry one temperature; the bands degrade rather than crash."""
        lines = self._lines()
        tread_line = next(l for l in lines if l.startswith("Tyre Tread Temps C"))
        self.assertNotIn("None", tread_line)
        # Nothing was measured across the tread, so nothing may be claimed:
        # every band is the one number the lap actually stored.
        spread_line = next(l for l in lines if l.startswith("Tyre Tread Spread"))
        for value in spread_line.split(":", 1)[1].split():
            if value in ("FL", "FR", "RL", "RR"):
                continue
            self.assertEqual(float(value), 0.0)


if __name__ == "__main__":
    unittest.main()
