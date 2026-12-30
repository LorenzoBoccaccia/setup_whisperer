# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for PlayerStintLogger persistence: the race_stints and lap_samples writes, canonical keys, and stint_index bookkeeping."""
import threading
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from coaching.stint_logger import PlayerStintLogger
from models.events import TyreChangeInfo
from models.telemetry import WheelCompoundData
from player_laps import player_frame, player_lap

AC = "Assetto Corsa"


def _frame(
    lap_number,
    *,
    in_pit=False,
    fuel=50.0,
    tyre_age=1.0,
    compound="Soft",
    time_ms=0.0,
    session_time=1000.0,
):
    """A player frame carrying every value the logger reads."""
    return player_frame(
        lap_number=lap_number,
        time_from_lap_start_ms=time_ms,
        session_time_s=session_time,
        speed_kph=200.0,
        is_in_pit=in_pit,
        fuel_liters=fuel,
        current_tyre_age_laps=tyre_age,
        wheel_compounds=[WheelCompoundData(index=slot, tyre_compound=compound) for slot in range(4)],
    )


def _lap(lap_number, start_frame, end_frame, *, lap_time=95.0, valid=True,
         full_coverage=True, has_pit=False):
    """A lap of its two boundary frames, with the flags the logger reads."""
    return player_lap(
        [start_frame, end_frame],
        lap_time_seconds=lap_time,
        is_valid=valid,
        is_full_coverage=full_coverage,
        has_pit=has_pit,
    )


def _session():
    """TelemetrySession stand-in using real AC mod-track / folder-id naming."""
    return SimpleNamespace(
        session_id=uuid.uuid4(),
        simulator_name=AC,
        track_name="jt_paul_ricard - long_chic",
        track_length_meters=5770.0,
        track_wetness_bucket=0,
        track_temp_bucket=1,
        player_car_class="GT3",
    )


class StintLoggerTestBase(unittest.TestCase):
    def setUp(self):
        self.mock_db = MagicMock()
        self.mock_db.store_lap_boundary.return_value = True
        self.mock_db.store_lap_sample.return_value = True
        # stint_logger imports DatabaseManager from storage.database and calls
        # get_instance() per lap completion, so the patch must span every
        # on_player_lap_completed call, not just construction.
        patcher = patch(
            "storage.database.DatabaseManager.get_instance",
            return_value=self.mock_db,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.session_info = _session()
        self.track_info = SimpleNamespace(layoutLength=5770.0)
        self.player = SimpleNamespace(car_name="ks_ferrari_488_gt3")
        self.stint_logger = PlayerStintLogger()
        self.addCleanup(self.stint_logger.close)
        self.stint_logger.on_session_change(self.session_info, self.track_info, "start")
        # Fuel runs DOWN continuously across laps, the way it does in a car. A
        # fixture that refilled the tank to the same figure every lap would
        # hand the logger a refuel at every single boundary.
        self._fuel_liters = 50.0

    def _hand_over(self, lap_number, *, start=None, end=None, lap_time=95.0,
                   valid=True, full_coverage=True, has_pit=False):
        """Complete a lap without waiting for its rows to be written."""
        if start is None:
            start = _frame(lap_number, fuel=self._fuel_liters, time_ms=0.0, session_time=1000.0)
        if end is None:
            self._fuel_liters -= 2.5
            end = _frame(lap_number, fuel=self._fuel_liters, time_ms=95000.0, session_time=1095.0)
        lap = _lap(lap_number, start, end, lap_time=lap_time, valid=valid,
                   full_coverage=full_coverage, has_pit=has_pit)
        self.stint_logger.on_player_lap_completed(
            self.track_info, None, self.player, None, lap, self.session_info
        )
        return start, end, lap

    def _complete(self, lap_number, **lap):
        """Complete a lap and wait for its rows to be written."""
        completed = self._hand_over(lap_number, **lap)
        self.assertTrue(self.stint_logger.flush(timeout=5.0))
        return completed

    def _sample_kwargs(self, call_index=-1):
        return self.mock_db.store_lap_sample.call_args_list[call_index].kwargs

    def _boundary_kwargs(self, call_index=-1):
        return self.mock_db.store_lap_boundary.call_args_list[call_index].kwargs


class TestLapSampleWrite(StintLoggerTestBase):
    def test_normal_lap_stores_canonicalized_sample(self):
        self._complete(3)  # first stint starts here
        self._complete(4)

        kwargs = self._sample_kwargs()
        self.assertEqual(kwargs["session_id"], str(self.session_info.session_id))
        self.assertEqual(kwargs["stint_index"], 0)
        self.assertEqual(kwargs["simulator"], AC)
        # Raw strings kept for auditing, canonical keys really canonicalized.
        self.assertEqual(kwargs["track_raw"], "jt_paul_ricard - long_chic")
        self.assertEqual(kwargs["circuit"], "paul ricard")
        self.assertEqual(kwargs["layout"], "long chic")
        self.assertEqual(kwargs["track_length_m"], 5770.0)
        self.assertEqual(kwargs["car_raw"], "ks_ferrari_488_gt3")
        self.assertEqual(kwargs["car_id"], "ferrari 488 gt3")
        self.assertEqual(kwargs["car_class"], "GT3")
        self.assertEqual(kwargs["compound_raw"], "Soft")
        self.assertEqual(kwargs["compound_class"], "soft")
        self.assertEqual(kwargs["wetness_bucket"], 0)
        self.assertEqual(kwargs["temperature_bucket"], 1)
        # Stint-relative, UNSCALED age (lap 4 of a stint started at lap 3).
        self.assertEqual(kwargs["tyre_age_laps"], 1.0)
        self.assertEqual(kwargs["lap_number"], 4)
        self.assertEqual(kwargs["lap_time_seconds"], 95.0)
        # Raw frame fuel, start frame's session clock. Lap 4 picks up where
        # lap 3 left the tank (50.0 -> 47.5 -> 45.0), never back at full.
        self.assertEqual(kwargs["fuel_start_liters"], 47.5)
        self.assertEqual(kwargs["fuel_end_liters"], 45.0)
        self.assertEqual(kwargs["session_time_s"], 1000.0)
        self.assertIs(kwargs["is_valid"], True)
        self.assertIs(kwargs["start_in_pit"], False)
        self.assertIs(kwargs["end_in_pit"], False)
        self.assertEqual(kwargs["tire_multiplier"], 1.0)
        self.assertEqual(kwargs["fuel_multiplier"], 1.0)

        # The sample write precedes the boundary write so store_lap_boundary's
        # stricter validation can never cost us the sample.
        call_names = [name for name, _args, _kwargs in self.mock_db.mock_calls]
        self.assertLess(
            call_names.index("store_lap_sample"),
            call_names.index("store_lap_boundary"),
        )

    def test_invalid_lap_still_sampled_and_boundary_still_written(self):
        # Game-invalid laps must reach lap_samples with is_valid=False — the
        # pooled estimator filters on the flag itself and needs N to survive.
        # The logger does not gate race_stints on validity either (the DB's
        # replace policy handles invalid rows), so both writes happen.
        self._complete(2, valid=False)

        self.assertEqual(self.mock_db.store_lap_sample.call_count, 1)
        self.assertIs(self._sample_kwargs()["is_valid"], False)
        self.assertEqual(self.mock_db.store_lap_boundary.call_count, 1)
        self.assertIs(self._boundary_kwargs()["is_valid"], False)

    def test_fuel_less_lap_sampled_with_none_fuel_before_boundary_rejects(self):
        # Frames without fuel: the real store_lap_boundary raises on missing
        # fuel, but the lap still has a perfectly good time — the sample must
        # already be stored (with None fuel columns) by the time that happens.
        # The boundary's raise lands on the storage thread, which hands it to
        # threading.excepthook - in the app, the hook that takes the process down.
        self.mock_db.store_lap_boundary.side_effect = ValueError("missing fuel")
        start = _frame(2, fuel=None, time_ms=0.0)
        end = _frame(2, fuel=None, time_ms=95000.0)
        storage_failures = []
        failed = threading.Event()

        def record_failure(args):
            storage_failures.append(args.exc_type)
            failed.set()

        with patch("threading.excepthook", record_failure):
            self._complete(2, start=start, end=end)
            self.assertTrue(failed.wait(timeout=5.0))

        self.assertEqual(storage_failures, [ValueError])
        self.assertEqual(self.mock_db.store_lap_sample.call_count, 1)
        kwargs = self._sample_kwargs()
        self.assertIsNone(kwargs["fuel_start_liters"])
        self.assertIsNone(kwargs["fuel_end_liters"])
        self.assertEqual(kwargs["lap_time_seconds"], 95.0)

    def test_sample_store_failure_never_blocks_boundary_write(self):
        # The sample write runs right before the race_stints write; any
        # failure must be swallowed, not propagated.
        self.mock_db.store_lap_sample.side_effect = RuntimeError("db locked")

        self._complete(2)  # must not raise

        self.assertEqual(self.mock_db.store_lap_sample.call_count, 1)
        self.assertEqual(self.mock_db.store_lap_boundary.call_count, 1)

    def test_multiplier_session_stores_unscaled_age_and_multiplier_columns(self):
        self.stint_logger.set_multipliers(2.0, 3.0)  # fuel x2, tire x3
        self._complete(5)  # first stint starts here
        start = _frame(6, fuel=50.0, time_ms=0.0)
        end = _frame(6, fuel=46.0, time_ms=95000.0)
        self._complete(6, start=start, end=end)

        kwargs = self._sample_kwargs()
        # UNSCALED stint age; the multiplier travels in its own column.
        self.assertEqual(kwargs["tyre_age_laps"], 1.0)
        self.assertEqual(kwargs["tire_multiplier"], 3.0)
        self.assertEqual(kwargs["fuel_multiplier"], 2.0)
        # RAW sim fuel, not the fuel_multiplier-normalized copy.
        self.assertEqual(kwargs["fuel_start_liters"], 50.0)
        self.assertEqual(kwargs["fuel_end_liters"], 46.0)

        # race_stints keeps its historical semantics: scaled age, normalized
        # end-frame fuel (4L actually used -> 2L at 1x).
        boundary = self._boundary_kwargs()
        self.assertEqual(boundary["tyre_age_laps"], 3.0)
        self.assertEqual(boundary["end_frame"].fuel_liters, 48.0)
        self.assertEqual(end.fuel_liters, 46.0)  # original frame untouched

    def test_multipliers_near_zero_skip_all_storage(self):
        self.stint_logger.set_multipliers(0.0, 1.0)

        self._complete(2)

        self.mock_db.store_lap_sample.assert_not_called()
        self.mock_db.store_lap_boundary.assert_not_called()

    def test_out_lap_and_partial_coverage_store_nothing(self):
        # Out-laps (start frame in pit) have no reliable stint-relative age
        # and non-full-coverage laps have no reliable time: neither store runs.
        start_in_pit = _frame(2, in_pit=True, time_ms=0.0)
        self._complete(2, start=start_in_pit)
        self.mock_db.store_lap_sample.assert_not_called()
        self.mock_db.store_lap_boundary.assert_not_called()

        self._complete(3, full_coverage=False)
        self.mock_db.store_lap_sample.assert_not_called()
        self.mock_db.store_lap_boundary.assert_not_called()


class TestStintIndex(StintLoggerTestBase):
    """stint_index restarts on new tyres or fresh fuel; tyre_age_laps restarts only on new tyres."""

    def _change_tyres(self, compound="Medium", previous="Soft"):
        self.stint_logger.on_tyre_changed(
            TyreChangeInfo(compound=compound, previous_compound=previous),
            self.session_info,
        )

    def test_tyre_change_opens_a_stint_on_the_lap_after_the_stop(self):
        self._complete(1)
        self._complete(2)

        # The stop happens in the box at the end of lap 3. Lap 3 was driven on
        # the OLD set start to finish, so it belongs to stint 0 at age 2 - the
        # new stint begins with the first lap that runs on the new rubber.
        self._complete(3)
        self._change_tyres()
        self._complete(4)
        self._complete(5)

        samples = self.mock_db.store_lap_sample.call_args_list
        self.assertEqual([c.kwargs["stint_index"] for c in samples], [0, 0, 0, 1, 1])
        self.assertEqual([c.kwargs["tyre_age_laps"] for c in samples], [0.0, 1.0, 2.0, 0.0, 1.0])

    def test_refuel_opens_a_stint_without_re_aging_the_tyres(self):
        self._complete(1)
        self._complete(2)

        # Fuel comes back up between laps 2 and 3 with no tyre change. New
        # group for the intercept; the rubber is still on its third lap.
        self._fuel_liters = 60.0
        self._complete(3)
        self._complete(4)

        samples = self.mock_db.store_lap_sample.call_args_list
        self.assertEqual([c.kwargs["stint_index"] for c in samples], [0, 0, 1, 1])
        self.assertEqual([c.kwargs["tyre_age_laps"] for c in samples], [0.0, 1.0, 2.0, 3.0])

    def test_tyre_change_survives_the_discarded_out_lap(self):
        """A tyre change survives the discarded out-lap that follows a stop."""
        self._complete(1)
        self._change_tyres()

        out_lap = _frame(2, in_pit=True, fuel=self._fuel_liters, time_ms=0.0)
        self._complete(2, start=out_lap)
        self.assertEqual(len(self.mock_db.store_lap_sample.call_args_list), 1)

        self._complete(3)

        kwargs = self._sample_kwargs()
        self.assertEqual(kwargs["stint_index"], 1)
        self.assertEqual(kwargs["tyre_age_laps"], 0.0)

    def test_session_change_restarts_both_clocks(self):
        self._complete(1)
        self._change_tyres()
        self._complete(2)

        session_b = _session()
        self.stint_logger.on_session_change(session_b, self.track_info, "session_change")
        self._fuel_liters = 50.0
        self._complete(1)

        kwargs = self._sample_kwargs()
        self.assertEqual(kwargs["stint_index"], 0)
        self.assertEqual(kwargs["tyre_age_laps"], 0.0)
        self.assertEqual(kwargs["session_id"], str(session_b.session_id))


class TestStorageThread(StintLoggerTestBase):
    """Lap completion runs on the connector thread, which must never wait on SQLite."""

    def test_lap_completion_returns_while_the_database_is_still_writing(self):
        writers = []
        released = threading.Event()

        def slow_sample_write(**_):
            writers.append(threading.get_ident())
            released.wait(timeout=5.0)

        self.mock_db.store_lap_sample.side_effect = slow_sample_write

        self._hand_over(2)
        self.assertFalse(self.stint_logger.flush(timeout=0.05))
        self.mock_db.store_lap_boundary.assert_not_called()

        released.set()
        self.assertTrue(self.stint_logger.flush(timeout=5.0))
        self.mock_db.store_lap_boundary.assert_called_once()
        self.assertNotIn(threading.get_ident(), writers)

    def test_rows_carry_the_multipliers_of_when_the_lap_completed(self):
        released = threading.Event()
        self.mock_db.store_lap_sample.side_effect = lambda **_: released.wait(timeout=5.0)

        self._hand_over(2)
        self.stint_logger.set_multipliers(2.0, 3.0)
        released.set()
        self.assertTrue(self.stint_logger.flush(timeout=5.0))

        self.assertEqual(self._sample_kwargs()["tire_multiplier"], 1.0)
        self.assertEqual(self._sample_kwargs()["fuel_multiplier"], 1.0)


if __name__ == "__main__":
    unittest.main()
