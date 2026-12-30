# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import dataclasses
import math
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from storage.database import DatabaseManager

from coaching.degradation_pooling import LinearizedSlope
from coaching.setup_instruction import SetupInstructionEvent
from coaching.pit_planner import (
    DEGRADATION_PROJECTION_HORIZON_LAPS,
    LAP_TIME_LINEAR_MIN_SLOPE,
    CollectionState,
    LapTimeCurve,
    PitPlanner,
    PooledDegradationSource,
    RaceStrategy,
    StintConstraints,
    StintProjection,
    TyrePerformanceEnvelope,
    _apply_contingency_fuel,
    _build_stint_projections,
    _estimate_strategy_lap_based,
    _estimate_strategy_time_based,
    _seed_canonicalize,
    assemble_frontier_curves,
    build_frontier_curves,
    build_stint_constraints,
    build_tyre_performance_envelopes,
    derive_fuel_capacity_liters,
    find_all_strategy_candidates,
    fit_local_frontiers,
    StrategyForecast,
    UnestimableDegradation,
    _drop_unestimable_compounds,
    degradation_is_estimable,
    degradation_uncertainty_seconds,
    find_optimal_pit_strategy,
)
from coaching.strategy_config import (
    DEFAULT_STRATEGY_PARAMETERS,
    GRID_CONTINGENCY,
    IN_RACE_CONTINGENCY,
    NO_CONTINGENCY,
    FuelContingency,
    TyreChangeMode,
    calculate_pit_stop_time_with_mode,
)
from models.session import SessionStage, SessionStatus, RaceType, SessionType
from player_laps import player_frame, player_lap


def _linear_curve(compound: str, base_time: float, slope: float, max_age: int) -> LapTimeCurve:
    points = [(float(age), base_time + slope * age) for age in range(max_age + 1)]
    return LapTimeCurve(
        compound=compound,
        raw_points=points,
        percentile_points=points,
        model="linear",
        coeff_a=slope,
        coeff_b=base_time,
    )


def _envelope(compound: str, base_time: float, age_good: float, age_risk: float) -> TyrePerformanceEnvelope:
    return TyrePerformanceEnvelope(
        compound=compound,
        best_lap_time_seconds=base_time,
        age_at_good_performance=age_good,
        age_at_risk_performance=age_risk,
    )


def _lap_record(compound: str, tyre_age_laps: float, lap_time_seconds: float) -> dict:
    return {
        "start_in_pit": False,
        "end_in_pit": False,
        "tyre_compound": compound,
        "tyre_age_laps": tyre_age_laps,
        "lap_time_seconds": lap_time_seconds,
        "fuel_used_liters": 2.0,
        "is_valid": True,
        "start_frame": {"fuel_liters": 50.0, "fuel_capacity_liters": 100.0},
        "end_frame": {"fuel_liters": 48.0, "fuel_capacity_liters": 100.0},
    }


class TestBuildStintConstraints(unittest.TestCase):
    def test_unviable_compound_skipped(self):
        # With tire_multiplier=5, Soft wears out before completing one lap
        # (floor(4/5) = 0) while Hard remains viable (floor(20/5) = 4).
        curves = {
            "Soft": _linear_curve("Soft", 90.0, 0.5, 6),
            "Hard": _linear_curve("Hard", 91.0, 0.1, 25),
        }
        envelopes = {
            "Soft": _envelope("Soft", 90.0, age_good=4.0, age_risk=9.0),
            "Hard": _envelope("Hard", 91.0, age_good=20.0, age_risk=40.0),
        }
        constraints = build_stint_constraints(
            curves,
            {"Soft": 2.0, "Hard": 2.0},
            envelopes,
            fuel_capacity_liters=100.0,
            tire_multiplier=5.0,
        )
        self.assertIsNotNone(constraints)
        self.assertEqual(set(constraints.keys()), {"Hard"})

    def test_all_compounds_unviable_raises(self):
        curves = {"Soft": _linear_curve("Soft", 90.0, 0.5, 6)}
        envelopes = {"Soft": _envelope("Soft", 90.0, age_good=4.0, age_risk=9.0)}
        with self.assertRaises(ValueError):
            build_stint_constraints(
                curves,
                {"Soft": 2.0},
                envelopes,
                fuel_capacity_liters=100.0,
                tire_multiplier=5.0,
            )


class TestConservativeWearLimit(unittest.TestCase):
    def _linear_curve(self, slope, coeff_a_high):
        return LapTimeCurve(
            compound="Soft",
            raw_points=[(0.0, 90.0), (10.0, 90.0 + slope * 10.0)],
            percentile_points=[(0.0, 90.0), (10.0, 90.0 + slope * 10.0)],
            model="linear",
            coeff_a=slope,
            coeff_b=90.0,
            coeff_a_high=coeff_a_high,
        )

    def test_uncertainty_does_not_shorten_the_stint(self):
        # The envelope reads the point estimate alone; a wider CI does not mean
        # faster wear.
        point = build_tyre_performance_envelopes({"Soft": self._linear_curve(0.10, None)})
        uncertain = build_tyre_performance_envelopes({"Soft": self._linear_curve(0.10, 0.20)})
        self.assertAlmostEqual(
            uncertain["Soft"].age_at_good_performance,
            point["Soft"].age_at_good_performance,
            places=6,
        )

    def test_best_lap_time_unaffected_by_conservative_slope(self):
        point = build_tyre_performance_envelopes({"Soft": self._linear_curve(0.10, None)})
        uncertain = build_tyre_performance_envelopes({"Soft": self._linear_curve(0.10, 0.20)})
        self.assertAlmostEqual(
            uncertain["Soft"].best_lap_time_seconds,
            point["Soft"].best_lap_time_seconds,
            places=6,
        )

    def test_frontier_curves_carry_conservative_slope(self):
        records = _rich_compound_records("Soft", tau0=90.0, k=0.10, n_laps=80, seed=7)
        curves = build_frontier_curves(records, fuel_penalty_per_liter=W)
        curve = curves["Soft"]
        self.assertIsNotNone(curve.coeff_a_high)
        self.assertGreaterEqual(curve.coeff_a_high, curve.coeff_a)


class TestFindOptimalPitStrategy(unittest.TestCase):
    def test_time_based_no_feasible_strategy_returns_none(self):
        # Session time (95s) exceeds the best single lap (~90s) but is too
        # short for any full strategy, so the time-based estimator yields no
        # candidates and the planner must return None instead of crashing.
        records = [
            _lap_record("Soft", tyre_age_laps=float(age), lap_time_seconds=90.0 + 0.5 * age)
            for age in range(3)
        ]
        result = find_optimal_pit_strategy(
            records,
            total_laps=1,
            fuel_capacity_liters=100.0,
            fuel_penalty_per_liter=0.0001,
            total_time_seconds=95.0,
        )
        self.assertIsNone(result)


W = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER


def _boundary_record(compound, tyre_age, lap_time, fuel_onboard, *, record_id):
    return {
        "id": record_id,
        "tyre_compound": compound,
        "tyre_age_laps": tyre_age,
        "lap_time_seconds": lap_time,
        "fuel_used_liters": 2.5,
        "is_valid": True,
        "start_in_pit": False,
        "end_in_pit": False,
        "start_frame": {"fuel_liters": fuel_onboard, "fuel_capacity_liters": 100.0},
        "end_frame": {"fuel_liters": fuel_onboard, "fuel_capacity_liters": 100.0},
    }


def _rich_compound_records(compound, *, tau0, k, n_laps, seed, stint=12):
    """Lots of clean laps so the frontier CI is tight enough to be SATISFIED."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_laps):
        age = float(i % stint)
        fuel = 80.0 - age * 2.0
        corrected = tau0 + k * age + abs(rng.normal(0, 0.18)) + rng.normal(0, 0.07)
        raw = corrected * (1.0 + W * fuel)
        records.append(_boundary_record(compound, age, raw, fuel, record_id=i))
    return records


def _player_on(compound):
    return SimpleNamespace(
        wheel_compounds=[SimpleNamespace(tyre_compound=compound) for _ in range(4)],
        lap_number=5,
        fuel_liters=50.0,
    )


def _make_planner(mock_db, *, session_type=SessionType.PRACTICE, wetness=0, temp=0):
    # No stored best lap unless a test stubs one: a MagicMock is not a lap to fit fuel from.
    mock_db.load_best_player_lap.return_value = None
    with patch("storage.database.DatabaseManager.get_instance", return_value=mock_db):
        planner = PitPlanner(voice=MagicMock())
    planner.db = mock_db
    planner.session_info = MagicMock()
    planner.session_info.status = SessionStatus.of(session_type, SessionStage.RUNNING)
    planner.session_info.session_type = session_type
    planner.session_info.track_wetness_bucket = wetness
    planner.session_info.track_temp_bucket = temp
    # Real values, not MagicMocks: the weather gate range-checks the percent and
    # the session-length resolver branches on the race type, so a bare MagicMock
    # for either turns an unrelated test into a TypeError inside the briefing.
    # None is the honest value for both - a producer with no raw wetness reading
    # and a session whose length has not arrived.
    planner.session_info.track_wetness_percent = None
    planner.session_info.race_type = None
    planner.session_info.simulator_name = "Sim"
    planner.session_info.track_name = "Track"
    planner.session_info.player_car_name = "Car"
    return planner


def _lap_sample(session_id, stint_index, age, lap_time, *, compound_class="soft",
                circuit="track", recorded_at=0.0):
    """One lap_samples reader row (the 20-key DB contract clean_pooled_laps reads)."""
    return {
        "session_id": session_id,
        "stint_index": stint_index,
        "circuit": circuit,
        "layout": "",
        "track_length_m": 5000.0,
        "car_class": "GT3",
        "compound_class": compound_class,
        "compound_raw": "Soft",
        "wetness": 0,
        "temperature": 0,
        "tyre_age_laps": age,
        "lap_time_seconds": lap_time,
        "fuel_start_liters": 50.0,
        "fuel_end_liters": 48.0,
        "is_valid": True,
        "start_in_pit": False,
        "end_in_pit": False,
        "tire_multiplier": None,
        "recorded_at": recorded_at,
        "provenance": "live",
    }


def _pooled_sample_stints(n_stints, laps_per_stint, *, slope=0.10, base=90.0,
                          compound_class="soft", circuit="track", session="s1"):
    """Noise-free multi-stint lap samples: per-stint level shifts (absorbed by
    the estimator's per-stint intercepts) plus a known within-stint slope."""
    rows = []
    recorded = 0.0
    for stint in range(n_stints):
        for age in range(laps_per_stint):
            corrected = base + stint * 0.3 + slope * age
            raw = corrected * (1.0 + W * 49.0)  # undo the fuel correction (mean 49L onboard)
            rows.append(_lap_sample(session, stint, float(age), raw,
                                    compound_class=compound_class, circuit=circuit,
                                    recorded_at=recorded))
            recorded += 1.0
    return rows


def _pooled_db(*, track_rows=(), global_rows=(), summaries=(), sample_count=None,
               boundaries=()):
    """MagicMock DB with the lap_samples readers the pooled source consumes."""
    mock_db = MagicMock()
    mock_db.get_lap_boundaries.return_value = list(boundaries)
    mock_db.get_track_lap_samples.return_value = list(track_rows)
    mock_db.get_global_lap_samples.return_value = list(global_rows)
    mock_db.get_lap_sample_track_summaries.return_value = list(summaries)
    if sample_count is None:
        sample_count = len(global_rows) + len(track_rows)
    # count_lap_samples answers only the one-shot auto-seed guard ("is the pool
    # empty?"); the memo's freshness key is the O(1) generation counter, which
    # a real DatabaseManager bumps on every lap_samples write.
    mock_db.count_lap_samples.return_value = sample_count
    mock_db.lap_sample_generation = 0
    return mock_db


@contextmanager
def _pooled_real_db():
    """A real DatabaseManager on a temp file, for the memo-freshness contract.

    Reset the process-wide singleton either side, as app.py claims it at import time."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    DatabaseManager._instance = None
    DatabaseManager._initialized = False
    try:
        yield DatabaseManager.get_instance(db_path)
    finally:
        DatabaseManager._instance = None
        DatabaseManager._initialized = False
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(db_path + suffix)
            except OSError:
                pass


def _store_pooled_lap_sample(db, **overrides):
    params = dict(
        session_id="session-a",
        stint_index=0,
        simulator="Sim",
        track_raw="Track",
        circuit="track",
        layout="",
        track_length_m=5000.0,
        car_raw="Car",
        car_id="car",
        car_class="GT3",
        compound_raw="Soft",
        compound_class="soft",
        wetness_bucket=0,
        temperature_bucket=0,
        tyre_age_laps=3.0,
        lap_number=4,
        lap_time_seconds=95.0,
        fuel_start_liters=50.0,
        fuel_end_liters=47.5,
        is_valid=True,
        start_in_pit=False,
        end_in_pit=False,
        session_time_s=600.0,
        tire_multiplier=1.0,
        fuel_multiplier=1.0,
    )
    params.update(overrides)
    return db.store_lap_sample(**params)


def _settle_pooled(source, timeout=10.0):
    """Wait out a pooled source's background fits; nothing is fitted on the calling thread."""
    for thread in list(source._refresh_threads.values()):
        thread.join(timeout=timeout)
    return source


def _settle_briefing_frontiers(planner, timeout=10.0):
    """Wait out the briefing's local frontier fits, which never run on the calling thread."""
    assert planner._briefing_frontiers.wait_until_idle(timeout=timeout)


def _pin_pooled_fit(mock_db, timeout=10.0):
    """Hold every background fit inside its first table read until released.

    Pinning makes the unready state deterministic rather than racing the fit thread."""
    release = threading.Event()
    rows = list(mock_db.get_track_lap_samples.return_value)

    def blocking_read(*_args, **_kwargs):
        release.wait(timeout=timeout)
        return list(rows)

    mock_db.get_track_lap_samples.side_effect = blocking_read
    return release


def _collect(planner, player, laps=2):
    """Drive practice collection the way the connector thread does; the first lap kicks the off-thread fit and the guidance rides the next lap."""
    for _ in range(laps):
        planner._update_collection_state(player)
        source = planner._degradation_source_cache
        if source is not None:
            _settle_pooled(source)
    return planner


def _pooled_planner(mock_db, *, session_type=SessionType.PRACTICE, wetness=0, temp=0):
    """A planner whose session carries the real-typed fields the pooled source
    needs (canonicalizable strings, a numeric track length, a car class)."""
    planner = _make_planner(mock_db, session_type=session_type, wetness=wetness, temp=temp)
    planner.session_info.player_car_class = "GT3"
    planner.session_info.track_length_meters = 5000.0
    return planner


class _StubDegradationSource:
    """Controllable degradation source for adapter and drift tests."""

    def __init__(self, slope=0.10, *, local_weight=0.9, from_default_shape=False):
        self.slope = slope
        self.local_weight = local_weight
        self.from_default_shape = from_default_shape

    def linearized_slope_for(self, compound, *, age_horizon_laps):
        return LinearizedSlope(
            slope=self.slope,
            slope_low=self.slope * 0.5,
            slope_high=self.slope * 1.5,
            from_default_shape=self.from_default_shape,
            local_weight=self.local_weight,
        )


class TestCollectionState(unittest.TestCase):
    """Practice guidance rides the pooled posterior: there is always a strategy, so the coach quantifies the value of more data."""

    def test_inactive_outside_practice(self):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = []
        planner = _make_planner(mock_db, session_type=SessionType.RACE)

        planner._update_collection_state(_player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.INACTIVE)
        planner._voice.speak.assert_not_called()

    def test_monitoring_when_compound_unknown(self):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = []
        planner = _make_planner(mock_db)

        mixed = SimpleNamespace(
            wheel_compounds=[
                SimpleNamespace(tyre_compound="Soft"),
                SimpleNamespace(tyre_compound="Medium"),
                SimpleNamespace(tyre_compound="Soft"),
                SimpleNamespace(tyre_compound="Soft"),
            ]
        )
        planner._update_collection_state(mixed)

        self.assertEqual(planner._collection_state, CollectionState.MONITORING)
        planner._voice.speak.assert_not_called()

    def test_no_data_anywhere_is_tracked_but_never_narrated(self):
        """Model coverage is still tracked every lap but never narrated mid-stint."""
        planner = _pooled_planner(_pooled_db())

        _collect(planner, _player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.COLLECTING)
        planner._voice.speak.assert_not_called()

    def test_wet_track_with_no_wet_data_is_also_silent_while_driving(self):
        """A wet session with no wet data is tracked but silent while driving."""
        planner = _pooled_planner(_pooled_db(), wetness=2)

        _collect(planner, _player_on("Wet"))

        self.assertEqual(planner._collection_state, CollectionState.COLLECTING)
        planner._voice.speak.assert_not_called()

    def test_default_shape_is_tracked_but_never_narrated(self):
        # A few laps exist somewhere, but not enough for a global wear shape:
        # the model is riding the shipped baseline priors. That is a confidence
        # report, so it reaches the pre-session briefing and nothing else.
        thin_global = _pooled_sample_stints(1, 3)  # 3 laps: below the fit minimum
        planner = _pooled_planner(_pooled_db(global_rows=thin_global))

        _collect(planner, _player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.COLLECTING)
        planner._voice.speak.assert_not_called()

    def test_thin_local_data_is_tracked_but_never_narrated(self):
        # The cross-track pool supports a fitted shape, but this circuit has
        # only one stint: severity is still borrowed from other tracks. Same
        # confidence report, same silence while the driver drives.
        rich_global = _pooled_sample_stints(4, 12, circuit="elsewhere")
        thin_local = _pooled_sample_stints(1, 5)
        planner = _pooled_planner(
            _pooled_db(global_rows=rich_global, track_rows=thin_local)
        )

        _collect(planner, _player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.COLLECTING)
        planner._voice.speak.assert_not_called()

    def test_satisfied_with_nothing_else_to_run_says_nothing(self):
        """A finished run with no alternative tyre says nothing."""
        rows = _pooled_sample_stints(4, 12)
        planner = _pooled_planner(_pooled_db(global_rows=rows, track_rows=rows))

        _collect(planner, _player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.SATISFIED)
        self.assertIn((0, 0), planner._collection_confident_compounds)
        self.assertIn("Soft", planner._collection_confident_compounds[(0, 0)])
        planner._voice.speak.assert_not_called()

    def test_switch_call_is_not_repeated_lap_after_lap(self):
        # The switch call is the only surviving collection message, and it is
        # true for every remaining lap of the run - so without the per-channel
        # dedup the driver would be told to change tyres on every single lap
        # until they did.
        rows = _pooled_sample_stints(4, 12)
        boundaries = [
            _boundary_record("Hard", float(a), 92.0, 60.0, record_id=900 + a)
            for a in range(3)
        ]
        planner = _pooled_planner(
            _pooled_db(global_rows=rows, track_rows=rows, boundaries=boundaries)
        )

        _collect(planner, _player_on("Soft"), laps=3)

        self.assertEqual(planner._voice.speak.call_count, 1)

    def test_two_channels_do_not_pingpong(self):
        """Practice and qualifying announcements keep separate dedup slots."""
        planner = _pooled_planner(_pooled_db())

        planner._announce_briefing("collection", ("soft", "collecting"), "Collection line.")
        planner._announce_briefing("practice", ("plan-a",), "Practice line.")
        planner._announce_briefing("collection", ("soft", "collecting"), "Collection line.")
        planner._announce_briefing("practice", ("plan-a",), "Practice line.")

        self.assertEqual(planner._voice.speak.call_count, 2)

    def test_weather_change_resets_assessment(self):
        rows = _pooled_sample_stints(4, 12)
        boundaries = [
            _boundary_record("Hard", float(a), 92.0, 60.0, record_id=900 + a)
            for a in range(3)
        ]
        planner = _pooled_planner(
            _pooled_db(global_rows=rows, track_rows=rows, boundaries=boundaries)
        )
        _collect(planner, _player_on("Soft"))
        self.assertIn("collection", planner._briefing_last_spoken)

        planner._voice.speak.reset_mock()
        planner.on_weather_change(temperature_bucket=1, wetness_bucket=1, current_session=planner.session_info)

        self.assertEqual(planner._collection_state, CollectionState.MONITORING)

        # Asserts behaviour, not mechanism: the guidance key carries the
        # conditions, so a genuine bucket move speaks again on its own.
        _collect(planner, _player_on("Soft"))
        self.assertTrue(
            planner._voice.speak.called,
            "a new conditions reading is a new question and is spoken again",
        )

    def test_unclassifiable_compound_is_still_assessed_by_the_legacy_fit(self):
        # AC road/classic compounds ('Street', 'Trofeo', ...) have no compound
        # class, so the pooled model cannot assess them. The legacy frontier
        # fit still has to run for them, or they would never reach SATISFIED
        # and would never earn a switch call - but, like the pooled path, its
        # coverage verdict stays unnarrated while the driver drives.
        planner = _pooled_planner(_pooled_db())

        planner._update_collection_state(_player_on("Street"))

        self.assertEqual(planner._collection_state, CollectionState.COLLECTING)
        planner._voice.speak.assert_not_called()

    def test_unclassifiable_compound_reaches_satisfied_via_legacy_fit(self):
        records = _rich_compound_records("Street", tau0=90.0, k=0.10, n_laps=80, seed=7)
        planner = _pooled_planner(_pooled_db(boundaries=records))

        planner._update_collection_state(_player_on("Street"))

        self.assertEqual(planner._collection_state, CollectionState.SATISFIED)
        self.assertIn("Street", planner._collection_confident_compounds[(0, 0)])
        # Every record is 'Street': nothing else to put on, nothing to say.
        planner._voice.speak.assert_not_called()

    def test_satisfied_suggests_next_uncovered_compound(self):
        """A satisfied run suggests the next uncovered compound."""
        rows = _pooled_sample_stints(4, 12)
        boundaries = [
            _boundary_record("Hard", float(a), 92.0, 60.0, record_id=900 + a)
            for a in range(3)
        ]
        planner = _pooled_planner(
            _pooled_db(global_rows=rows, track_rows=rows, boundaries=boundaries)
        )

        _collect(planner, _player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.SATISFIED)
        spoken = planner._voice.speak.call_args[0][0]
        self.assertEqual(
            spoken, "Soft is covered. Switch to Hard next - it still needs a long run."
        )


def _fuel_lap(lap_time=90.0, base_flow=0.02, slope_flow=0.0005, dt_ms=100):
    frames = []
    t = 0
    fuel = 80.0
    v = 10.0
    for _ in range(120):  # acceleration phase
        frames.append(player_frame(
            time_from_lap_start_ms=t, fuel_liters=fuel, throttle=1.0, brake=0.0,
            speed_kph=v * 3.6,
        ))
        flow = base_flow + slope_flow * v
        fuel -= flow * (dt_ms / 1000.0)
        v = min(90.0, v + 0.2)
        t += dt_ms
    for _ in range(40):  # coast phase
        frames.append(player_frame(
            time_from_lap_start_ms=t, fuel_liters=fuel, throttle=0.0, brake=0.0,
            speed_kph=v * 3.6,
        ))
        v = max(15.0, v - 0.1)
        t += dt_ms
    return player_lap(frames, lap_time_seconds=lap_time)


def _stub_stored_best_lap(planner, *, lap_time=90.0):
    """The clean lap store answers with the player's best lap for this bucket."""
    planner.db.load_best_player_lap.return_value = _fuel_lap(lap_time)


def _refresh_fuel_model(planner, completed_lap_seconds=None):
    """One refresh, then wait for the fit it asked for - which never runs on the calling thread."""
    planner._refresh_fuel_rate_model(completed_lap_seconds)
    assert planner._fuel_rate_fit.wait_until_idle(timeout=10.0)


class TestFuelModelSource(unittest.TestCase):
    """The fuel curve is fitted from the clean lap store, not from recent laps."""

    def test_fits_from_the_stored_best_lap(self):
        planner = _make_planner(MagicMock())
        _stub_stored_best_lap(planner)

        _refresh_fuel_model(planner)

        self.assertIsNotNone(planner._fuel_rate_model)
        self.assertGreater(planner._fuel_rate_model.accel_flow_lps(40.0), 0.0)

    def test_keyed_by_car_track_and_wetness(self):
        # Fuel flow vs speed is set by the engine AND the aero the car runs, and
        # aero is a per-circuit setup choice — so this curve is never shared
        # across tracks the way pooled tyre degradation is.
        planner = _make_planner(MagicMock(), wetness=2)
        _stub_stored_best_lap(planner)

        _refresh_fuel_model(planner)

        planner.db.load_best_player_lap.assert_called_once_with("Sim", "Track", "Car", 2)

    def test_no_stored_lap_leaves_no_model(self):
        planner = _make_planner(MagicMock())
        planner.db.load_best_player_lap.return_value = None

        _refresh_fuel_model(planner)

        self.assertIsNone(planner._fuel_rate_model)

    def test_unchanged_bucket_does_not_refit(self):
        # The frames behind this are megabytes; re-reading them every lap would
        # put that on the connector thread for no change in the answer.
        planner = _make_planner(MagicMock())
        _stub_stored_best_lap(planner, lap_time=90.0)
        _refresh_fuel_model(planner)

        _refresh_fuel_model(planner, completed_lap_seconds=95.0)

        planner.db.load_best_player_lap.assert_called_once()

    def test_a_faster_lap_refits(self):
        # It has taken over the bucket, so the stored best has changed.
        planner = _make_planner(MagicMock())
        _stub_stored_best_lap(planner, lap_time=90.0)
        _refresh_fuel_model(planner)

        _stub_stored_best_lap(planner, lap_time=88.0)
        _refresh_fuel_model(planner, completed_lap_seconds=88.0)

        self.assertEqual(planner.db.load_best_player_lap.call_count, 2)
        self.assertEqual(planner._fuel_rate_fit.get().lap_seconds, 88.0)

    def test_the_stored_lap_is_read_off_the_calling_thread(self):
        # Both callers are the connector thread, and the read plus the fit
        # measured most of a second live, so asking must not wait for them.
        planner = _make_planner(MagicMock())
        stored_lap = _fuel_lap()
        read_released = threading.Event()
        reader_threads = []

        def load_best_player_lap(*key):
            reader_threads.append(threading.get_ident())
            self.assertTrue(read_released.wait(timeout=10.0))
            return stored_lap

        planner.db.load_best_player_lap.side_effect = load_best_player_lap

        planner._refresh_fuel_rate_model()
        self.assertIsNone(planner._fuel_rate_model, "the read is still in flight")
        read_released.set()
        self.assertTrue(planner._fuel_rate_fit.wait_until_idle(timeout=10.0))

        self.assertIsNotNone(planner._fuel_rate_model)
        self.assertEqual(len(reader_threads), 1)
        self.assertNotEqual(reader_threads[0], threading.get_ident())

    def test_a_model_fitted_for_a_bucket_no_longer_current_is_never_served(self):
        # Rain arrives while the dry model is still being fitted: that model
        # answers a question nobody is asking any more, and the wet bucket has
        # no stored lap of its own.
        planner = _make_planner(MagicMock(), wetness=0)
        dry_lap = _fuel_lap()
        dry_read_released = threading.Event()

        def load_best_player_lap(simulator, track, car, wetness):
            if wetness != 0:
                return None
            self.assertTrue(dry_read_released.wait(timeout=10.0))
            return dry_lap

        planner.db.load_best_player_lap.side_effect = load_best_player_lap

        planner._refresh_fuel_rate_model()
        planner.session_info.track_wetness_bucket = 2
        planner._refresh_fuel_rate_model()
        dry_read_released.set()
        self.assertTrue(planner._fuel_rate_fit.wait_until_idle(timeout=10.0))

        self.assertEqual(planner.db.load_best_player_lap.call_count, 2)
        self.assertIsNone(planner._fuel_rate_model)

    def test_retries_every_lap_while_no_model_exists(self):
        # First ever visit to a circuit: nothing is stored until the driver's
        # first clean lap lands, so the attempt must not latch off.
        planner = _make_planner(MagicMock())
        planner.db.load_best_player_lap.return_value = None
        _refresh_fuel_model(planner)

        _stub_stored_best_lap(planner)
        _refresh_fuel_model(planner, completed_lap_seconds=120.0)

        self.assertIsNotNone(planner._fuel_rate_model)


class TestFuelModelAndLiftRecommendation(unittest.TestCase):
    def test_lift_recommendation_renders_plan(self):
        planner = _make_planner(MagicMock())
        _stub_stored_best_lap(planner)
        _refresh_fuel_model(planner)

        # Segments: a long straight then a heavy braking zone.
        from models.track.segment_sample import PHASE_ACCELERATION, PHASE_BRAKING
        segments = [SimpleNamespace(index=i, speed=120 + i * 12, phase=PHASE_ACCELERATION) for i in range(15)]
        segments += [SimpleNamespace(index=15 + j, speed=s, phase=PHASE_BRAKING)
                     for j, s in enumerate((250, 180, 110, 80))]

        fake_curve_model = SimpleNamespace(
            coast_curve_poly=np.poly1d([-0.00002, -0.002, -0.3]),
            brake_curve_a0=9.0,
            brake_curve_a2=0.00005,
        )
        with patch("coaching.pit_planner.build_input_curve_model", return_value=fake_curve_model):
            msg = planner.lift_recommendation(segments, target_fuel_saved_liters=0.05)

        self.assertIsNotNone(msg)
        self.assertIn("Lift", msg)

    def test_lift_recommendation_none_without_fuel_model(self):
        planner = _make_planner(MagicMock())
        self.assertIsNone(planner.lift_recommendation([], target_fuel_saved_liters=0.05))

    def test_fuel_save_prompt_falls_back_without_model(self):
        planner = _make_planner(MagicMock())  # no fuel model
        self.assertEqual(planner._fuel_save_prompt(1.0, "Lift and coast", None), "Lift and coast")

    @staticmethod
    def _track_info_with_reference():
        from models.track.segment_sample import PHASE_ACCELERATION, PHASE_BRAKING
        segments = [SimpleNamespace(index=i, speed=120 + i * 12, phase=PHASE_ACCELERATION) for i in range(15)]
        segments += [SimpleNamespace(index=15 + j, speed=s, phase=PHASE_BRAKING)
                     for j, s in enumerate((250, 180, 110, 80))]
        return SimpleNamespace(reference_lap=SimpleNamespace(segments=segments))

    def test_reference_segments_come_from_the_live_track_info(self):
        # The lift plan steers by the same reference every other coach does and
        # asks the database for nothing.
        planner = _make_planner(MagicMock())
        track_info = self._track_info_with_reference()
        planner.db.reset_mock()

        self.assertIs(
            planner._reference_segments(track_info),
            track_info.reference_lap.segments,
        )
        self.assertEqual(planner.db.mock_calls, [])

    def test_reference_segments_none_before_a_reference_lap_exists(self):
        planner = _make_planner(MagicMock())

        self.assertIsNone(planner._reference_segments(None))
        self.assertIsNone(planner._reference_segments(SimpleNamespace(reference_lap=None)))

    def test_fuel_save_prompt_names_a_real_plan_from_the_live_reference(self):
        planner = _make_planner(MagicMock())
        _stub_stored_best_lap(planner)
        _refresh_fuel_model(planner)
        fake_curve_model = SimpleNamespace(
            coast_curve_poly=np.poly1d([-0.00002, -0.002, -0.3]),
            brake_curve_a0=9.0,
            brake_curve_a2=0.00005,
        )

        with patch("coaching.pit_planner.build_input_curve_model", return_value=fake_curve_model):
            spoken = planner._fuel_save_prompt(
                0.05, "Lift and coast to save fuel", self._track_info_with_reference()
            )

        self.assertNotEqual(spoken, "Lift and coast to save fuel")
        self.assertIn("braking zone", spoken)

    def test_derive_fuel_profiles_none_without_model(self):
        planner = _make_planner(MagicMock())
        self.assertIsNone(planner._derive_fuel_profiles([], None))

    def test_derive_fuel_profiles_builds_physics_levels(self):
        records = _strategy_records("Soft", 90.0, 0.10, 40, seed=1)
        planner = _make_planner(MagicMock())
        _stub_stored_best_lap(planner)
        _refresh_fuel_model(planner)

        from models.track.segment_sample import PHASE_ACCELERATION, PHASE_BRAKING
        segments = [SimpleNamespace(index=i, speed=120 + i * 12, phase=PHASE_ACCELERATION) for i in range(15)]
        segments += [SimpleNamespace(index=15 + j, speed=s, phase=PHASE_BRAKING)
                     for j, s in enumerate((250, 180, 110, 80))]
        fake_curve_model = SimpleNamespace(
            coast_curve_poly=np.poly1d([-0.00002, -0.002, -0.3]),
            brake_curve_a0=9.0, brake_curve_a2=0.00005,
        )
        track_info = SimpleNamespace(reference_lap=SimpleNamespace(segments=segments))
        with patch("coaching.pit_planner.build_input_curve_model", return_value=fake_curve_model):
            profiles = planner._derive_fuel_profiles(records, track_info)

        self.assertIsNotNone(profiles)
        self.assertEqual(profiles[0]["name"], "balanced")
        for p in profiles:
            self.assertLessEqual(p["fuel_saving_factor"], 0.10)
            self.assertLessEqual(p["lap_time_increase_factor"], 0.01)


class TestCustomFuelProfiles(unittest.TestCase):
    def test_search_honors_provided_profiles(self):
        records = (
            _strategy_records("Soft", 90.0, 0.10, 36, seed=1, start_id=0)
            + _strategy_records("Hard", 91.0, 0.04, 36, seed=2, start_id=100)
        )
        custom = [
            {"name": "balanced", "fuel_saving_factor": 0.0, "lap_time_increase_factor": 0.0},
            {"name": "lift_5pct", "fuel_saving_factor": 0.05, "lap_time_increase_factor": 0.004},
        ]
        candidates = find_all_strategy_candidates(
            records, total_laps=24, fuel_capacity_liters=100.0,
            fuel_penalty_per_liter=W, fuel_profiles=custom,
        )
        self.assertIsNotNone(candidates)
        names = {c["fuel_profile"] for c in candidates}
        self.assertTrue(names <= {"balanced", "lift_5pct"})
        self.assertIn("lift_5pct", names)


class TestQualiGuidance(unittest.TestCase):
    """The in-session qualifying hook delegates to the one pre-session briefing; qualifying collects nothing and still reaches it."""

    def test_qualifying_collects_nothing_and_delegates_to_the_briefing(self):
        """Qualifying collects nothing and delegates to the briefing."""
        mock_db = MagicMock()
        records = _rich_compound_records("Soft", tau0=90.0, k=0.10, n_laps=60, seed=1)
        mock_db.get_lap_boundaries.return_value = records
        planner = _make_planner(mock_db, session_type=SessionType.QUALIFYING)
        planner._update_pre_session_briefing = MagicMock()

        planner._update_collection_state(_player_on("Soft"))

        self.assertEqual(planner._collection_state, CollectionState.INACTIVE)
        planner._update_pre_session_briefing.assert_called_once_with()

    def test_no_data_prompts_a_run(self):
        # The 'Not enough data' line stays word for word for the truly-zero-laps
        # case: no compound to rank and a first visit must not be met with silence.
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = []
        planner = _make_planner(mock_db, session_type=SessionType.QUALIFYING)

        planner._update_collection_state(_player_on("Soft"))
        _settle_briefing_frontiers(planner)
        planner._update_collection_state(_player_on("Soft"))

        spoken = planner._voice.speak.call_args[0][0]
        self.assertIn("Not enough data", spoken)

    def test_recommendation_exists_from_first_clean_laps_with_pooled_source(self):
        # Two clean laps would never satisfy the legacy frontier fit, but the
        # pooled prior supplies the degradation half, so the briefing can
        # already rank the tyre. The second call is not padding: neither fit
        # runs on the calling thread, so the first ask kicks them and stays
        # silent rather than narrate the cold-start prior.
        boundaries = [
            _boundary_record("Soft", float(age), 90.0 + 0.1 * age, 50.0, record_id=age)
            for age in (1, 2)
        ]
        planner = _pooled_planner(
            _pooled_db(boundaries=boundaries), session_type=SessionType.QUALIFYING
        )

        planner._update_collection_state(_player_on("Soft"))
        _settle_briefing_frontiers(planner)
        _settle_pooled(planner._pooled_degradation_source())
        planner._update_collection_state(_player_on("Soft"))

        spoken = planner._voice.speak.call_args[0][0]
        self.assertNotIn("Not enough data", spoken)
        self.assertIn("Soft", spoken)


def _strategy_records(compound, tau0, k, n_laps, seed, *, capacity=100.0, fuel_per_lap=2.5, stint=12, start_id=0):
    """Full lap-boundary records (with fuel capacity) for the end-to-end strategy calc."""
    rng = np.random.default_rng(seed)
    records = []
    onboard = capacity
    for i in range(n_laps):
        age = float(i % stint)
        if age == 0.0:
            onboard = capacity
        mean_onboard = onboard - fuel_per_lap / 2.0
        corrected = tau0 + k * age + abs(rng.normal(0, 0.15)) + rng.normal(0, 0.06)
        raw = corrected * (1.0 + W * mean_onboard)
        records.append({
            "id": start_id + i,
            "tyre_compound": compound,
            "tyre_age_laps": age,
            "lap_time_seconds": raw,
            "fuel_used_liters": fuel_per_lap,
            "is_valid": True,
            "start_in_pit": False,
            "end_in_pit": False,
            "start_frame": {"fuel_liters": onboard, "fuel_capacity_liters": capacity},
            "end_frame": {"fuel_liters": onboard - fuel_per_lap, "fuel_capacity_liters": capacity},
        })
        onboard -= fuel_per_lap
    return records


def _stint(compound="Soft", laps=10, fuel_per_lap=2.0, start_fuel=50.0):
    return StintProjection(
        compound=compound,
        laps=laps,
        fuel_per_lap=fuel_per_lap,
        start_fuel_liters=start_fuel,
        total_time_seconds=90.0 * laps,
        avg_lap_time_seconds=90.0,
    )


def _race_strategy(stints):
    return RaceStrategy(
        total_time_seconds=sum(s.total_time_seconds for s in stints),
        total_laps=sum(s.laps for s in stints),
        pit_stops=len(stints) - 1,
        stints=stints,
    )


class TestContingencyFuel(unittest.TestCase):
    """The laps a plan fuels for but never races: formation lap + return to box."""

    CAPACITY = 200.0

    def test_no_contingency_leaves_the_load_untouched(self):
        # app.py's offline what-if path passes NO_CONTINGENCY and must get the
        # load back untouched.
        strategy = _race_strategy([_stint(start_fuel=50.0)])

        result = _apply_contingency_fuel(strategy, NO_CONTINGENCY, self.CAPACITY)

        self.assertEqual(result.stints[0].start_fuel_liters, 50.0)

    def test_a_contingency_lap_is_priced_at_half_a_racing_lap(self):
        # Anchored to measurement: a deliberately slow lap burned 46% of a racing
        # lap on the same car and tyre.
        # 4.0 L/lap * 2 laps * 0.5 = 4.0 L.
        self.assertAlmostEqual(
            GRID_CONTINGENCY.liters(4.0, 2.0, DEFAULT_STRATEGY_PARAMETERS), 4.0
        )

    def test_grid_load_carries_both_laps_in_a_no_stop_race(self):
        # One stint is both the first and the last, so it burns the formation
        # lap AND drives back to the box: 50 + 2 * (3.0 / 2) = 53.
        strategy = _race_strategy([_stint(fuel_per_lap=3.0, start_fuel=50.0)])

        result = _apply_contingency_fuel(strategy, GRID_CONTINGENCY, self.CAPACITY)

        self.assertEqual(result.stints[0].start_fuel_liters, 53)

    def test_contingency_splits_across_the_stints_that_burn_it(self):
        # The formation lap is burned before the first stop and the return to
        # the box after the last one. A middle stint drives neither.
        strategy = _race_strategy([
            _stint(fuel_per_lap=3.0, start_fuel=50.0),
            _stint(fuel_per_lap=3.0, start_fuel=50.0),
            _stint(fuel_per_lap=3.0, start_fuel=50.0),
        ])

        result = _apply_contingency_fuel(strategy, GRID_CONTINGENCY, self.CAPACITY)

        self.assertEqual(result.stints[0].start_fuel_liters, 52)   # formation
        self.assertEqual(result.stints[1].start_fuel_liters, 50.0)  # neither
        self.assertEqual(result.stints[2].start_fuel_liters, 52)   # back to box

    def test_a_race_under_way_no_longer_owes_the_formation_lap(self):
        # Its fuel was burned before the flag; claiming it again would haul a
        # lap of dead fuel to the finish.
        strategy = _race_strategy([_stint(fuel_per_lap=3.0, start_fuel=50.0)])

        result = _apply_contingency_fuel(strategy, IN_RACE_CONTINGENCY, self.CAPACITY)

        self.assertEqual(result.stints[0].start_fuel_liters, 52)

    def test_the_final_stint_still_gets_its_run_back_to_the_box(self):
        # A mid-race replan must not drop the contingency on the last stint of
        # a multi-stop race.
        strategy = _race_strategy([
            _stint(fuel_per_lap=3.0, start_fuel=50.0),
            _stint(fuel_per_lap=3.0, start_fuel=50.0),
        ])

        result = _apply_contingency_fuel(strategy, IN_RACE_CONTINGENCY, self.CAPACITY)

        self.assertEqual(result.stints[0].start_fuel_liters, 50.0)
        self.assertEqual(result.stints[1].start_fuel_liters, 52)

    def test_contingency_is_clamped_to_what_the_tank_holds(self):
        strategy = _race_strategy([_stint(fuel_per_lap=3.0, start_fuel=50.0)])

        result = _apply_contingency_fuel(strategy, GRID_CONTINGENCY, 50.5)

        self.assertEqual(result.stints[0].start_fuel_liters, 50)

    def test_the_input_strategy_is_not_mutated(self):
        # The estimators hand out SHARED StintProjection instances from their
        # projection cache. Mutating one here would charge the contingency to
        # every other candidate built from the same projection.
        stint = _stint(fuel_per_lap=3.0, start_fuel=50.0)
        strategy = _race_strategy([stint])

        _apply_contingency_fuel(strategy, GRID_CONTINGENCY, self.CAPACITY)

        self.assertEqual(stint.start_fuel_liters, 50.0)
        self.assertEqual(strategy.stints[0].start_fuel_liters, 50.0)

    def test_negative_contingency_laps_are_rejected(self):
        with self.assertRaises(ValueError):
            FuelContingency(formation_laps=-1.0)
        with self.assertRaises(ValueError):
            FuelContingency(return_to_box_laps=-1.0)

    def test_grid_plan_outfuels_the_racing_laps_end_to_end(self):
        # The Spa case: a timed race planned through the real optimiser must
        # ask for more than its racing laps alone, by exactly the two
        # contingency laps.
        records = [
            _lap_record("Soft", tyre_age_laps=float(age), lap_time_seconds=90.0 + 0.05 * age)
            for age in range(12)
        ]
        common = dict(
            total_laps=12,
            fuel_capacity_liters=100.0,
            fuel_penalty_per_liter=W,
            total_time_seconds=900.0,
        )

        bare = find_optimal_pit_strategy(records, contingency=NO_CONTINGENCY, **common)
        planned = find_optimal_pit_strategy(records, contingency=GRID_CONTINGENCY, **common)

        self.assertIsNotNone(bare)
        self.assertIsNotNone(planned)
        # Both contingency laps land on stint 0 only while it is also the last.
        self.assertEqual(len(bare.strategy.stints), 1)
        bare_first = bare.strategy.stints[0]
        planned_first = planned.strategy.stints[0]
        expected = math.ceil(
            bare_first.start_fuel_liters
            + GRID_CONTINGENCY.liters(bare_first.fuel_per_lap, 2.0, DEFAULT_STRATEGY_PARAMETERS)
        )
        self.assertEqual(planned_first.start_fuel_liters, expected)
        self.assertGreater(planned_first.start_fuel_liters, bare_first.start_fuel_liters)


def _pit_player(lap_number, fuel, tyre_age=5.0):
    """Minimal player telemetry for pit entry/exit service detection."""
    return SimpleNamespace(
        lap_number=lap_number,
        fuel_liters=fuel,
        current_tyre_age_laps=tyre_age,
    )


class TestPitServiceReminder(unittest.TestCase):
    """What the box call tells the driver the crew is about to do."""

    def _planner(self, stints, *, base_lap=0):
        planner = _make_planner(MagicMock(), session_type=SessionType.RACE)
        planner.current_strategy = _race_strategy(stints)
        planner._strategy_base_lap = base_lap
        planner._current_stint_start_lap = base_lap
        return planner

    def test_service_describes_the_stint_after_the_stop_not_the_one_ending(self):
        """Every figure in the reminder belongs to the stint being started."""
        planner = self._planner(
            [_stint(laps=10, fuel_per_lap=2.0, start_fuel=50.0),
             _stint(laps=10, fuel_per_lap=3.0, start_fuel=80.0)]
        )
        player = SimpleNamespace(lap_number=9, fuel_liters=32.0)

        service = planner._pit_service(player, current_lap=9)

        self.assertEqual(service.target_liters, 80)
        self.assertTrue(service.change_tyres)

    def test_the_fuel_is_sized_at_the_stop_not_at_the_call(self):
        """The fuel is sized at the stop, accounting for the lap still to run."""
        planner = self._planner(
            [_stint(laps=10, fuel_per_lap=2.0, start_fuel=50.0),
             _stint(laps=10, fuel_per_lap=2.0, start_fuel=50.0)]
        )
        player = SimpleNamespace(lap_number=9, fuel_liters=20.0)

        service = planner._pit_service(player, current_lap=9)

        # 20 L now, 2 L burned reaching the lane -> 18 L on arrival, 50 L wanted.
        self.assertEqual(service.add_liters, 32)
        self.assertEqual(service.target_liters, 50)

    def test_a_tank_already_past_the_target_asks_for_no_fuel(self):
        """A tank already past the target asks for no fuel."""
        planner = self._planner(
            [_stint(laps=10, fuel_per_lap=2.0, start_fuel=50.0),
             _stint(laps=10, fuel_per_lap=2.0, start_fuel=20.0)]
        )
        player = SimpleNamespace(lap_number=9, fuel_liters=60.0)

        service = planner._pit_service(player, current_lap=9)

        self.assertEqual(service.add_liters, 0)

    def test_a_stop_that_keeps_the_tyres_is_reported_as_such(self):
        planner = self._planner(
            [_stint(laps=10),
             dataclasses.replace(_stint(laps=10), is_tyre_change_stop=False)]
        )
        player = SimpleNamespace(lap_number=9, fuel_liters=50.0)

        self.assertFalse(planner._pit_service(player, current_lap=9).change_tyres)

    def test_no_fuel_reading_yields_no_service_rather_than_a_guess(self):
        """No fuel reading yields no service rather than a guess."""
        planner = self._planner([_stint(laps=10), _stint(laps=10)])
        player = SimpleNamespace(lap_number=9, fuel_liters=None)

        self.assertIsNone(planner._pit_service(player, current_lap=9))

    def test_the_final_stint_has_no_stop_to_describe(self):
        planner = self._planner([_stint(laps=10), _stint(laps=10)])
        player = SimpleNamespace(lap_number=15, fuel_liters=50.0)

        self.assertIsNone(planner._pit_service(player, current_lap=15))

    def test_an_immediate_stop_describes_the_stint_it_starts(self):
        """An immediate stop describes the stint it starts."""
        post_stop = _stint(laps=14, fuel_per_lap=2.0, start_fuel=70.0)
        planner = _make_planner(MagicMock(), session_type=SessionType.RACE)
        planner.current_strategy = RaceStrategy(
            total_time_seconds=post_stop.total_time_seconds,
            total_laps=post_stop.laps,
            pit_stops=1,  # counted, but no stint boundary expresses it
            stints=[post_stop],
        )
        planner._strategy_base_lap = 6
        player = SimpleNamespace(lap_number=6, fuel_liters=10.0)

        service = planner._pit_service(player, current_lap=6)

        self.assertEqual(service.target_liters, 70)
        self.assertEqual(service.add_liters, 62)  # 10 L now, 8 L on arrival


class TestLiveRaceLapBookkeeping(unittest.TestCase):
    """Strategy stint laps are relative to the strategy's base lap, while
    player.lap_number counts absolute session laps."""

    def _race_planner(self):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = []
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        return planner

    def test_box_call_after_strategy_swap_uses_relative_laps(self):
        planner = self._race_planner()
        # Remaining-race strategy swapped in at an earlier stop on lap 12.
        planner.current_strategy = _race_strategy([_stint(laps=10), _stint(laps=10)])
        planner._strategy_base_lap = 12
        planner._current_stint_start_lap = 12

        player = SimpleNamespace(
            lap_number=21,  # strategy-relative lap 9: one lap before the stop
            fuel_liters=50.0,
            wheel_compounds=[SimpleNamespace(tyre_compound="Soft") for _ in range(4)],
        )
        planner.on_player_lap_completed(
            track_info=MagicMock(),
            last_lap=None,
            player=player,
            drivers=None,
            last_lap_telemetry=None,
            current_session=planner.session_info,
        )

        spoken = [call[0][0] for call in planner._voice.speak.call_args_list]
        self.assertEqual(spoken, ["Box box this lap. New tyres. Load 2 liters, to 50."])

    def _pit_stop(self, planner, lap_number, entry_fuel, exit_fuel, exit_tyre_age=5.0):
        """Drive a serviced stop through the planner: enter low, leave refuelled."""
        planner.on_pit_entry(
            planner.session_info, MagicMock(),
            _pit_player(lap_number, entry_fuel), is_teleport=False,
        )
        planner.on_pit_exit(
            planner.session_info, MagicMock(),
            _pit_player(lap_number, exit_fuel, tyre_age=exit_tyre_age),
        )

    def test_pit_exit_swap_rebases_strategy_and_stint_tracking(self):
        planner = self._race_planner()
        planner.current_strategy = _race_strategy([_stint(laps=10), _stint(laps=10)])
        next_strategy = _race_strategy([_stint(laps=8)])
        planner._next_strategy_at_pit = next_strategy

        # A serviced stop (entered near-empty, left with a full load) swaps in the
        # pre-calculated strategy and rebases lap counting on the exit lap.
        self._pit_stop(planner, lap_number=12, entry_fuel=5.0, exit_fuel=60.0)
        self.assertIs(planner.current_strategy, next_strategy)
        self.assertEqual(planner._strategy_base_lap, 12)
        self.assertEqual(planner._current_stint_start_lap, 12)

        # A serviced pit exit without a pre-calculated swap still starts a new stint.
        self._pit_stop(planner, lap_number=15, entry_fuel=5.0, exit_fuel=60.0)
        self.assertEqual(planner._strategy_base_lap, 12)
        self.assertEqual(planner._current_stint_start_lap, 15)

    def test_pit_transit_without_service_leaves_strategy_untouched(self):
        """A pit transit without refuel or tyre change leaves the strategy untouched."""
        planner = self._race_planner()
        planner.current_strategy = _race_strategy([_stint(laps=10), _stint(laps=10)])
        planner._strategy_base_lap = 0
        planner._current_stint_start_lap = 0
        next_strategy = _race_strategy([_stint(laps=8)])
        planner._next_strategy_at_pit = next_strategy

        # Fuel unchanged (52.4 -> 52.4L), tyres unchanged: a transit, not a stop.
        planner.on_pit_entry(
            planner.session_info, MagicMock(),
            _pit_player(3, fuel=52.4), is_teleport=False,
        )
        planner.on_pit_exit(
            planner.session_info, MagicMock(), _pit_player(4, fuel=52.4),
        )

        self.assertIsNot(planner.current_strategy, next_strategy)
        self.assertIs(planner._next_strategy_at_pit, next_strategy)
        self.assertEqual(planner._strategy_base_lap, 0)
        self.assertEqual(planner._current_stint_start_lap, 0)

    def test_pit_exit_without_matching_entry_is_ignored(self):
        planner = self._race_planner()
        planner.current_strategy = _race_strategy([_stint(laps=10), _stint(laps=10)])
        next_strategy = _race_strategy([_stint(laps=8)])
        planner._next_strategy_at_pit = next_strategy

        # No on_pit_entry recorded: an uncorroborated exit cannot be a real stop.
        planner.on_pit_exit(
            planner.session_info, MagicMock(), _pit_player(12, fuel=60.0),
        )
        self.assertIsNot(planner.current_strategy, next_strategy)
        self.assertIs(planner._next_strategy_at_pit, next_strategy)

    def test_tyre_change_without_refuel_counts_as_service(self):
        planner = self._race_planner()
        planner.current_strategy = _race_strategy([_stint(laps=10), _stint(laps=10)])
        next_strategy = _race_strategy([_stint(laps=8)])
        planner._next_strategy_at_pit = next_strategy

        # Fuel flat but tyre age reset from 14 -> 1: new tyres were fitted.
        planner.on_pit_entry(
            planner.session_info, MagicMock(),
            _pit_player(12, fuel=40.0, tyre_age=14.0), is_teleport=False,
        )
        planner.on_pit_exit(
            planner.session_info, MagicMock(),
            _pit_player(12, fuel=40.0, tyre_age=1.0),
        )
        self.assertIs(planner.current_strategy, next_strategy)
        self.assertEqual(planner._current_stint_start_lap, 12)

    def test_fuel_warning_targets_current_stint(self):
        planner = self._race_planner()
        stints = [
            _stint(laps=10, start_fuel=30.0),
            _stint(laps=10, start_fuel=50.0, fuel_per_lap=2.0),
        ]
        planner.current_strategy = _race_strategy(stints)
        planner._strategy_base_lap = 0
        planner._current_stint_start_lap = 10  # second stint began on lap 10

        # Two laps into stint 2: expected 50 - 2*2 = 46L; 40L is >10% below.
        player = SimpleNamespace(lap_number=12, fuel_liters=40.0)
        planner._check_fuel_consumption(player, 12, None)

        self.assertEqual(stints[1].extra_fuel_saving_factor, 0.1)
        self.assertEqual(stints[0].extra_fuel_saving_factor, 0.0)
        spoken = [call[0][0] for call in planner._voice.speak.call_args_list]
        self.assertIn("Extreme lift and coast to save fuel", spoken)

    def test_initial_strategy_retries_after_transient_failure(self):
        planner = self._race_planner()
        planner.session_info.race_type = RaceType.LAP
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 20
        planner._setup_instruction.apply(SetupInstructionEvent.ARM)  # the race owes its setup instruction

        calls = {"count": 0}

        def flaky_calculate(player=None):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("transient db failure")
            planner.current_strategy = _race_strategy([_stint(laps=20)])
            # The real method latches alongside publishing when it can judge the moment;
            # a stub that publishes without latching models a deferred-words state.
            planner._setup_instruction.apply(SetupInstructionEvent.ARM)
            planner._setup_instruction.apply(SetupInstructionEvent.SPOKEN)

        planner._calculate_initial_strategy = flaky_calculate

        planner.on_player_telemetry_update(MagicMock(), MagicMock(), None, planner.session_info)
        self.assertEqual(calls["count"], 1)
        self.assertTrue(planner._pending_initial_strategy)

        # total_laps has not changed; a lap race must still retry after a failure.
        planner.on_player_telemetry_update(MagicMock(), MagicMock(), None, planner.session_info)
        self.assertEqual(calls["count"], 2)
        self.assertFalse(planner._pending_initial_strategy)


class TestEstimatorTyreState(unittest.TestCase):
    def test_every_other_stop_age_resets_after_change_stop(self):
        # 24 laps with an 8-lap fuel window forces 3 stints. Under
        # EVERY_OTHER_STOP the third stint keeps the tyres fitted at the start
        # of the second, so its starting age is stint 2's length - not the
        # total laps driven since the race start.
        records = _strategy_records("Soft", 90.0, 0.10, 36, seed=1)
        result = find_optimal_pit_strategy(
            records,
            total_laps=24,
            fuel_capacity_liters=20.0,
            fuel_penalty_per_liter=W,
            tyre_change_mode=TyreChangeMode.EVERY_OTHER_STOP,
        )
        self.assertIsNotNone(result)
        strategy = result.strategy
        self.assertEqual(strategy.total_laps, 24)
        carried = [
            (i, s) for i, s in enumerate(strategy.stints)
            if i > 0 and not s.is_tyre_change_stop
        ]
        self.assertTrue(carried, "expected at least one carried-tyre stint")
        for i, stint in carried:
            self.assertAlmostEqual(
                stint.tyre_age_start_offset,
                float(strategy.stints[i - 1].laps),
            )

    def test_tire_multiplier_applied_to_projected_lap_times(self):
        curve = _linear_curve("Soft", 90.0, 0.1, 40)
        constraint = StintConstraints(compound="Soft", curve=curve, fuel_per_lap=1.0, max_laps=10)
        constraints = {"Soft": constraint}
        projections = {"Soft": _build_stint_projections(constraint, 0.0, tire_multiplier=2.0)}

        strategy = _estimate_strategy_lap_based(
            total_laps=10,
            stint_projections=projections,
            constraints=constraints,
            fuel_penalty_per_liter=0.0,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
            tire_multiplier=2.0,
        )

        self.assertEqual(len(strategy.stints), 1)
        # Ages 0..9 doubled by the multiplier: mean effective age 9.0, so the
        # average lap is 90 + 0.1 * 9 = 90.9 (not 90.45 as with multiplier 1).
        self.assertAlmostEqual(strategy.stints[0].avg_lap_time_seconds, 90.9, places=6)


class TestTimeBasedEstimatorPitCost(unittest.TestCase):
    # Imola, 30-minute LMGT3 race: 17 laps on a 120 L tank at ~3.1 L/lap needs
    # no stop at all. Splitting it 9+8 shaves ~5 s of lap time off (fresher
    # tyres, lighter tank) and spends ~85 s in the pit lane to do it.
    IMOLA = dict(
        total_time_seconds=1800.0,
        base_lap=106.716,
        slope=0.0391,
        fuel_per_lap=3.081,
        max_laps=28,
    )

    def _plan(self):
        curve = _linear_curve("Medium", self.IMOLA["base_lap"], self.IMOLA["slope"], 40)
        constraint = StintConstraints(
            compound="Medium",
            curve=curve,
            fuel_per_lap=self.IMOLA["fuel_per_lap"],
            max_laps=self.IMOLA["max_laps"],
        )
        return _estimate_strategy_time_based(
            total_time_seconds=self.IMOLA["total_time_seconds"],
            stint_projections={"Medium": _build_stint_projections(constraint, W)},
            constraints={"Medium": constraint},
            fuel_penalty_per_liter=W,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )

    def test_race_that_fits_the_tank_is_planned_without_a_stop(self):
        strategy = self._plan()

        self.assertEqual(strategy.pit_stops, 0)
        self.assertEqual(strategy.total_laps, 17)
        self.assertEqual(len(strategy.stints), 1)

    def test_grid_fuel_covers_the_whole_race(self):
        strategy = self._plan()
        grid_fuel = strategy.stints[0].start_fuel_liters

        self.assertGreaterEqual(
            grid_fuel,
            strategy.total_laps * self.IMOLA["fuel_per_lap"],
        )

    def test_winner_is_not_beaten_on_driving_time_alone(self):
        # The chosen plan may lose on lap time and still be right; what it may
        # not do is lose once its own pit stops are counted.
        strategy = self._plan()
        curve = _linear_curve("Medium", self.IMOLA["base_lap"], self.IMOLA["slope"], 40)
        constraint = StintConstraints(
            compound="Medium",
            curve=curve,
            fuel_per_lap=self.IMOLA["fuel_per_lap"],
            max_laps=self.IMOLA["max_laps"],
        )
        projections = _build_stint_projections(constraint, W)
        split = [projections[9], projections[8]]
        split_elapsed = sum(s.total_time_seconds for s in split) + calculate_pit_stop_time_with_mode(
            fuel_liters=split[1].start_fuel_liters,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
            is_change_stop=True,
            params=DEFAULT_STRATEGY_PARAMETERS,
        )

        self.assertLess(
            sum(s.total_time_seconds for s in split),
            sum(s.total_time_seconds for s in strategy.stints),
        )
        self.assertLess(strategy.total_time_seconds, split_elapsed)


class TestDeriveFuelCapacity(unittest.TestCase):
    def test_inconsistent_capacity_uses_most_recent_record(self):
        old = _boundary_record("Soft", 1.0, 90.0, 50.0, record_id=1)
        new = _boundary_record("Soft", 2.0, 90.0, 50.0, record_id=2)
        for frame in ("start_frame", "end_frame"):
            old[frame]["fuel_capacity_liters"] = 90.0
            new[frame]["fuel_capacity_liters"] = 100.0

        self.assertEqual(derive_fuel_capacity_liters([old, new]), 100.0)
        self.assertEqual(derive_fuel_capacity_liters([new, old]), 100.0)

    def test_updated_at_beats_record_id(self):
        # Upserts rewrite existing tyre-age buckets in place, so a freshly
        # updated bucket can carry a lower row id than a stale one. The write
        # timestamp, not the id, decides which capacity is current.
        stale = _boundary_record("Soft", 1.0, 90.0, 50.0, record_id=9)
        fresh = _boundary_record("Soft", 2.0, 90.0, 50.0, record_id=3)
        stale["updated_at"] = 1000.0
        fresh["updated_at"] = 2000.0
        for frame in ("start_frame", "end_frame"):
            stale[frame]["fuel_capacity_liters"] = 90.0
            fresh[frame]["fuel_capacity_liters"] = 100.0

        self.assertEqual(derive_fuel_capacity_liters([stale, fresh]), 100.0)
        self.assertEqual(derive_fuel_capacity_liters([fresh, stale]), 100.0)


class TestPrecalculateStrategyBeforePit(unittest.TestCase):
    @staticmethod
    def _stint(laps):
        return StintProjection(
            compound="Soft",
            laps=laps,
            fuel_per_lap=2.5,
            start_fuel_liters=30.0,
            total_time_seconds=laps * 90.0,
            avg_lap_time_seconds=90.0,
        )

    def test_post_stop_plan_sized_from_pit_lap(self):
        # The stored strategy only takes effect on pit exit, where it is
        # rebased to the pit lap - so a 20-lap race with a stop at lap 10 needs
        # a 10-lap plan even when the pre-calculation fires on lap 8.
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = [
            _boundary_record("Soft", float(a), 90.0, 50.0, record_id=a) for a in range(3)
        ]
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.race_type = RaceType.LAP
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 20
        planner.current_strategy = RaceStrategy(
            total_time_seconds=1800.0,
            total_laps=20,
            pit_stops=1,
            stints=[self._stint(10), self._stint(10)],
        )
        next_strategy = RaceStrategy(
            total_time_seconds=900.0,
            total_laps=10,
            pit_stops=0,
            stints=[self._stint(10)],
        )

        with patch(
            "coaching.pit_planner.find_optimal_strategy_combined",
            return_value=StrategyForecast(strategy=next_strategy, envelopes={}),
        ) as optimizer:
            planner._precalculate_strategy_before_pit(_player_on("Soft"), current_lap=8, track_info=None)

        self.assertIs(planner._next_strategy_at_pit, next_strategy)
        self.assertEqual(optimizer.call_args[0][1], 10)


class TestFrontierStrategyIntegration(unittest.TestCase):
    def test_lap_based_strategy_uses_frontier_curves(self):
        records = (
            _strategy_records("Soft", 90.0, 0.10, 36, seed=1, start_id=0)
            + _strategy_records("Hard", 91.0, 0.04, 36, seed=2, start_id=100)
        )
        result = find_optimal_pit_strategy(
            records,
            total_laps=24,
            fuel_capacity_liters=100.0,
            fuel_penalty_per_liter=W,
        )
        self.assertIsNotNone(result)
        strategy, envelopes = result.strategy, result.envelopes
        self.assertEqual(strategy.total_laps, 24)
        self.assertTrue(strategy.stints)
        for stint in strategy.stints:
            self.assertIn(stint.compound, {"Soft", "Hard"})
            self.assertGreater(stint.start_fuel_liters, 0)
            self.assertLessEqual(stint.start_fuel_liters, 100.0)
        # Both compounds were modelled by the frontier and reachable downstream.
        self.assertIn("Soft", envelopes)
        self.assertIn("Hard", envelopes)


class TestStrategyIsRaceOnly(unittest.TestCase):
    """A full pit strategy is a race-only artifact."""

    def _planner(self, session_type):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = _strategy_records(
            "Soft", 90.0, 0.10, 36, seed=1
        )
        planner = _make_planner(mock_db, session_type=session_type)
        planner.session_info.race_type = RaceType.LAP
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 24
        planner.session_info.status = SessionStatus.of(planner.session_info.session_type, SessionStage.PRE)
        planner._setup_instruction.apply(SetupInstructionEvent.ARM)
        planner._setup_instruction.apply(SetupInstructionEvent.SPOKEN)  # bypass the announcement path
        return planner

    def test_race_publishes_strategy(self):
        planner = self._planner(SessionType.RACE)
        strategy = planner._calculate_initial_strategy(player=None)
        self.assertIsNotNone(strategy)
        self.assertIs(planner.current_strategy, strategy)

    def test_qualifying_publishes_no_strategy(self):
        planner = self._planner(SessionType.QUALIFYING)
        self.assertIsNone(planner._calculate_initial_strategy(player=None))
        self.assertIsNone(planner.current_strategy)
        # Short-circuits before touching the DB: no strategy work at all.
        planner.db.get_lap_boundaries.assert_not_called()

    def test_practice_publishes_no_strategy(self):
        planner = self._planner(SessionType.PRACTICE)
        self.assertIsNone(planner._calculate_initial_strategy(player=None))
        self.assertIsNone(planner.current_strategy)
        planner.db.get_lap_boundaries.assert_not_called()


class TestGridStrategyWithoutPlayerTelemetry(unittest.TestCase):
    """The starting fuel/tyre call lands while the player is still in the box, from stored history plus the race length."""

    def _countdown_race_planner(self, session_total):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = _strategy_records(
            "Soft", 90.0, 0.10, 36, seed=1
        )
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.race_type = RaceType.TIME
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = session_total
        planner.session_info.session_progress = 0.0
        planner.session_info.status = SessionStatus.of(planner.session_info.session_type, SessionStage.PRE)
        return planner

    def test_grid_load_is_announced_before_the_car_is_live(self):
        planner = self._countdown_race_planner(session_total=1800.0)
        strategy = planner._calculate_initial_strategy(player=None)
        self.assertIsNotNone(strategy)
        spoken = " ".join(c.args[0] for c in planner._voice.speak.call_args_list)
        self.assertIn("LOAD", spoken)
        self.assertIn("START WITH", spoken)
        self.assertGreater(strategy.stints[0].start_fuel_liters, 0)

    def test_unknown_race_length_skips_instead_of_guessing(self):
        # Pre-green with no REST answer: session_total is None. Announcing a
        # fuel load off a garbage length is worse than staying quiet.
        planner = self._countdown_race_planner(session_total=None)
        self.assertIsNone(planner._calculate_initial_strategy(player=None))
        planner._voice.speak.assert_not_called()


class TestUnknownRaceLengthNeverCrashesTheRacePath(unittest.TestCase):
    """An unknown race length skips each rebuild site rather than raising."""

    def _racing_planner(self):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = _strategy_records(
            "Soft", 90.0, 0.10, 36, seed=1
        )
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.race_type = RaceType.TIME
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 1800.0
        planner.session_info.session_progress = 0.0
        strategy = planner._calculate_initial_strategy(player=None)
        self.assertIsNotNone(strategy)
        # The length now goes away: a re-emitted session whose REST lookup has
        # not answered reports None again, and every rebuild below inherits it.
        planner.session_info.session_total = None
        return planner

    def test_drift_candidate_skips_instead_of_logging_a_replan_failure(self):
        """A drift review with an unknown length skips instead of logging a replan failure."""
        planner = self._racing_planner()
        with patch("coaching.pit_planner.logger") as log:
            self.assertIsNone(planner._drift_candidate_strategy(_player_on("Soft")))
        self.assertEqual(log.warning.call_count, 0)

    def test_precalculate_before_pit_skips(self):
        """Precalculate before pit skips when the race length is unknown."""
        planner = self._racing_planner()
        planner._strategy_base_lap = 0
        with patch.object(planner, "_pit_targets", return_value=(4, [6])):
            planner._precalculate_strategy_before_pit(_player_on("Soft"), current_lap=4, track_info=None)
        self.assertIsNone(planner._next_strategy_at_pit)

    def test_in_progress_fuel_triggered_check_skips(self):
        """The fuel-triggered in-progress check skips when the race length is unknown."""
        planner = self._racing_planner()
        player = SimpleNamespace(fuel_liters=1.0, lap_number=1)
        planner._in_progress_strategy_check(player, current_lap=1)
        self.assertIsNone(planner._next_strategy_at_pit)

    def test_immediate_recalculation_after_an_unplanned_stop_skips(self):
        """Immediate recalculation after an unplanned stop skips when the race length is unknown."""
        planner = self._racing_planner()
        planner._recalculate_strategy_immediately(SimpleNamespace(fuel_liters=50.0, lap_number=3))

    def test_initial_strategy_skips_when_only_the_progress_is_unknown(self):
        """Initial strategy skips when only the progress is unknown."""
        planner = self._racing_planner()
        planner.session_info.session_total = 1800.0
        planner.session_info.session_progress = None
        planner.current_strategy = None
        self.assertIsNone(planner._calculate_initial_strategy(player=None))

    def test_a_known_length_is_completely_unaffected(self):
        """A known race length is unaffected by the unknown-length guards."""
        planner = self._racing_planner()
        planner.session_info.session_total = 1800.0
        planner.session_info.session_progress = 300.0
        length = planner._session_length()
        self.assertIsNone(length.total_laps)
        self.assertEqual(length.remaining_seconds, 1500.0)
        player = _player_on("Soft")
        with patch.object(planner, "_build_strategy_with_current_fuel") as build:
            self.assertIs(planner._drift_candidate_strategy(player), build.return_value)
        self.assertIsNone(build.call_args.kwargs["total_laps"])
        self.assertEqual(build.call_args.kwargs["time_remaining"], 1500.0)


class TestFrontierCurveHalves(unittest.TestCase):
    """build_frontier_curves equals its two halves, fit separately and assembled identically."""

    @staticmethod
    def _records():
        records = _rich_compound_records("Soft", tau0=90.0, k=0.10, n_laps=40, seed=1)
        # Too few laps to fit: the legacy path skips Hard, the pooled path
        # prices it off its best clean lap.
        records += [
            _boundary_record("Hard", float(age), 92.0 + 0.05 * age, 50.0, record_id=100 + age)
            for age in (1, 2)
        ]
        return records

    def test_the_halves_compose_to_the_local_only_curves(self):
        records = self._records()

        assembled = assemble_frontier_curves(
            fit_local_frontiers(records, fuel_penalty_per_liter=W)
        )

        self.assertEqual(sorted(assembled), ["Soft"])
        self.assertEqual(assembled, build_frontier_curves(records, fuel_penalty_per_liter=W))

    def test_the_halves_compose_to_the_pooled_curves(self):
        records = self._records()
        source = _StubDegradationSource(slope=0.02)

        assembled = assemble_frontier_curves(
            fit_local_frontiers(records, fuel_penalty_per_liter=W),
            degradation_source=source,
        )

        self.assertEqual(sorted(assembled), ["Hard", "Soft"])
        self.assertEqual(
            assembled,
            build_frontier_curves(records, fuel_penalty_per_liter=W, degradation_source=source),
        )


class TestUnidentifiedDegradation(unittest.TestCase):
    def test_flat_scattered_laps_omit_wear_slope(self):
        # LOCAL-ONLY PATH (degradation_source=None): a handful of laps with no
        # degradation signal (the CI straddles zero) must not produce a
        # wear-limiting slope - this shape of data otherwise yields a
        # stop-every-3-laps strategy. The sentinel must survive for callers
        # that have no pooled source (app.py).
        rng = np.random.default_rng(3)
        records = [
            _boundary_record("Medium", float(age), 90.0 + rng.normal(0, 0.15), 50.0, record_id=age)
            for age in range(8)
        ]
        curves = build_frontier_curves(records, fuel_penalty_per_liter=W)
        self.assertIn("Medium", curves)
        self.assertIsNone(curves["Medium"].coeff_a_high)

    def test_pooled_source_always_sets_conservative_slope(self):
        # POOLED PATH: the blended posterior always carries a CI, so the same
        # flat scattered laps get a defined coeff_a_high: the protection the
        # None sentinel gives the local-only path comes from shrinkage here.
        rng = np.random.default_rng(3)
        records = [
            _boundary_record("Medium", float(age), 90.0 + rng.normal(0, 0.15), 50.0, record_id=age)
            for age in range(8)
        ]
        source = _StubDegradationSource(slope=0.02)
        curves = build_frontier_curves(
            records, fuel_penalty_per_liter=W, degradation_source=source
        )
        curve = curves["Medium"]
        self.assertAlmostEqual(curve.coeff_a, 0.02)
        self.assertAlmostEqual(curve.coeff_a_high, 0.03)  # stub slope_high = 1.5x
        # Envelope contract: endpoints span age 0 out to the projection horizon.
        ages = [age for age, _ in curve.percentile_points]
        self.assertEqual(min(ages), 0.0)
        self.assertGreaterEqual(max(ages), DEGRADATION_PROJECTION_HORIZON_LAPS)

    def test_cold_start_wear_limit_is_sane_not_a_cliff(self):
        # Fresh install, empty pool, flat local laps: the posterior collapses
        # to the prior (severity ~1 +/- the cross-track spread) whose upper
        # bound is a sane wear rate. The resulting stint cap must be a real
        # stint length, never a stop-every-3-laps cliff.
        rng = np.random.default_rng(3)
        records = [
            _boundary_record("Medium", float(age), 90.0 + rng.normal(0, 0.15), 50.0, record_id=age)
            for age in range(8)
        ]
        session = SimpleNamespace(
            simulator_name="Sim", track_name="Track", player_car_name="Car",
            player_car_class="GT3", track_length_meters=5000.0,
            track_wetness_bucket=0, track_temp_bucket=0,
        )
        source = PooledDegradationSource(_pooled_db(), session)
        curves = build_frontier_curves(
            records, fuel_penalty_per_liter=W, degradation_source=source
        )
        self.assertIsNotNone(curves["Medium"].coeff_a_high)
        envelopes = build_tyre_performance_envelopes(curves)
        self.assertGreaterEqual(envelopes["Medium"].age_at_good_performance, 8.0)
        self.assertLessEqual(envelopes["Medium"].age_at_good_performance, 40.0)

    def test_unidentified_wear_leaves_stint_fuel_limited(self):
        curve = LapTimeCurve(
            compound="Medium",
            raw_points=[(0.0, 90.0), (10.0, 90.05)],
            percentile_points=[(0.0, 90.0), (10.0, 90.05)],
            model="linear",
            coeff_a=0.005,
            coeff_b=90.0,
            coeff_a_high=None,
        )
        envelopes = build_tyre_performance_envelopes({"Medium": curve})
        constraints = build_stint_constraints(
            {"Medium": curve}, {"Medium": 2.5}, envelopes, fuel_capacity_liters=100.0,
        )
        # fuel limit: floor(100 / 2.5) = 40 laps; the wear limit must not undercut it
        self.assertEqual(constraints["Medium"].max_laps, 40)


class TestSkippedStopReplan(unittest.TestCase):
    def _race_planner(self):
        planner = _make_planner(MagicMock(), session_type=SessionType.RACE)
        # Real StintProjections rather than SimpleNamespaces: the box call now
        # reads the post-stop stint's fuel and tyre-change fields to build its
        # service reminder, so a stint stub carrying only `laps` would make
        # this fixture disagree with every real plan.
        planner.current_strategy = SimpleNamespace(
            pit_stops=2,
            stints=[_stint(laps=3) for _ in range(3)],
        )
        planner._strategy_base_lap = 0
        return planner

    def _lap_completed(self, planner, lap_number):
        player = SimpleNamespace(lap_number=lap_number, fuel_liters=50.0)
        planner.on_player_lap_completed(
            MagicMock(), MagicMock(), player, MagicMock(), None, MagicMock()
        )

    def test_passed_boundary_triggers_replan_not_box_call(self):
        planner = self._race_planner()
        planner._next_strategy_at_pit = SimpleNamespace(stints=[])
        with patch.object(planner, "_calculate_initial_strategy") as recalc:
            # Boundaries at strategy laps 3 and 6; lap 5 means the driver
            # drove past the lap-3 stop without pitting.
            self._lap_completed(planner, lap_number=5)
        recalc.assert_called_once()
        self.assertIsNone(planner.current_strategy)
        self.assertIsNone(planner._next_strategy_at_pit)
        planner._voice.speak.assert_not_called()

    def test_upcoming_boundary_announced_once(self):
        planner = self._race_planner()
        with patch.object(planner, "_check_fuel_consumption"), \
             patch.object(planner, "_in_progress_strategy_check"), \
             patch.object(planner, "_precalculate_strategy_before_pit"), \
             patch.object(planner, "_calculate_initial_strategy") as recalc:
            # Lap 2 with boundaries at 3, 6: on the stint's last lap.
            self._lap_completed(planner, lap_number=2)
        recalc.assert_not_called()
        # 50 L on board, 2 L burned on the lap into the pits, post-stop stint
        # wants 50 L: 48 L on arrival, so 2 L goes in.
        planner._voice.speak.assert_called_once_with(
            "Box box this lap. New tyres. Load 2 liters, to 50."
        )


class TestCurrentFuelStrategyTimedRace(unittest.TestCase):
    def test_first_stint_uses_actual_fuel_and_tyres(self):
        # Joining a timed race in progress must plan from the fuel and tyre
        # age on the car; the LMU Bahrain race planned from a fresh grid and
        # produced expected-fuel checks that were thousands of percent off.
        records = _strategy_records("Soft", 90.0, 0.10, 40, seed=1)
        planner = _make_planner(MagicMock(), session_type=SessionType.RACE)
        planner.session_info.player_compound = (
            '{"fl": "Soft", "fr": "Soft", "rl": "Soft", "rr": "Soft"}'
        )
        player = SimpleNamespace(lap_number=3, fuel_liters=47.0, current_tyre_age_laps=2.0)

        strategy = planner._build_strategy_with_current_fuel(
            records=records,
            total_laps=None,
            time_remaining=1500.0,
            fuel_capacity=100.0,
            player=player,
        )

        self.assertIsNotNone(strategy)
        self.assertAlmostEqual(strategy.stints[0].start_fuel_liters, 47.0)
        # ~90s laps for 1500s -> the plan must cover the remaining race
        self.assertGreaterEqual(strategy.total_laps, 15)

    def test_requires_exactly_one_race_length(self):
        planner = _make_planner(MagicMock(), session_type=SessionType.RACE)
        player = SimpleNamespace(lap_number=3, fuel_liters=47.0, current_tyre_age_laps=2.0)
        with self.assertRaises(ValueError):
            planner._build_strategy_with_current_fuel(
                records=[], total_laps=20, time_remaining=1500.0,
                fuel_capacity=100.0, player=player,
            )


class TestTimedRacePrecalculation(unittest.TestCase):
    def test_precalc_sizes_strategy_from_scheduled_stop(self):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = [
            _boundary_record("Medium", float(age), 90.0, 50.0, record_id=age)
            for age in range(5)
        ]
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.race_type = RaceType.TIME
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 1200.0
        planner.session_info.session_progress = 300.0
        planner.current_strategy = SimpleNamespace(
            stints=[
                SimpleNamespace(laps=10, avg_lap_time_seconds=75.0),
                SimpleNamespace(laps=5, avg_lap_time_seconds=75.0),
            ]
        )
        planner._strategy_base_lap = 0
        player = SimpleNamespace(lap_number=9, fuel_liters=50.0)

        stored = SimpleNamespace(stints=[SimpleNamespace(laps=12)])
        with patch(
            "coaching.pit_planner.find_optimal_strategy_combined",
            return_value=StrategyForecast(strategy=stored, envelopes={}),
        ) as combined:
            planner._precalculate_strategy_before_pit(player, current_lap=9, track_info=None)

        combined.assert_called_once()
        args, kwargs = combined.call_args
        # One lap to the stop: 900s remaining now, 825s at the stop -> 12 laps.
        self.assertAlmostEqual(kwargs["total_time_seconds"], 825.0)
        self.assertEqual(args[1], 12)
        self.assertIs(planner._next_strategy_at_pit, stored)


def _saving_stint(compound="Soft", laps=10, saving_factor=0.0):
    return StintProjection(
        compound=compound,
        laps=laps,
        fuel_per_lap=2.0,
        start_fuel_liters=2.0 * laps,
        total_time_seconds=90.0 * laps,
        avg_lap_time_seconds=90.0,
        fuel_saving_factor=saving_factor,
    )


class TestStrategyAnnouncementWelcome(unittest.TestCase):
    """A (re)computed strategy is only announced when it tells the player
    something to act on; a mid-race load recap they cannot use is suppressed."""

    def _planner(self, *, countdown):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = []
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.status = SessionStatus.of(
            planner.session_info.session_type,
            SessionStage.PRE if countdown else SessionStage.RUNNING,
        )
        return planner

    def test_grid_announces_fuel_and_tyre_load(self):
        planner = self._planner(countdown=True)

        planner._announce_strategy(_race_strategy([_stint(compound="Soft", start_fuel=48.0)]), at_session_start=True)

        spoken = planner._voice.speak.call_args[0][0]
        self.assertIn("LOAD 48 LITER", spoken)
        self.assertIn("Soft", spoken)

    def test_grid_load_that_lasts_the_race_names_no_stops(self):
        planner = self._planner(countdown=True)

        planner._announce_strategy(_race_strategy([_stint(compound="Soft", start_fuel=48.0)]), at_session_start=True)

        self.assertNotIn("STOP", planner._voice.speak.call_args[0][0])

    def test_grid_load_names_the_stop_count_when_the_plan_stops(self):
        # The spoken litres are the FIRST STINT's. Without the stop count a
        # one-stop grid call is indistinguishable from a tank that goes the
        # distance, and the driver has no way to tell 30 L of a 57 L race from
        # a 30 L race.
        planner = self._planner(countdown=True)

        planner._announce_strategy(
            _race_strategy([_stint(compound="Soft", start_fuel=30.0)] * 2),
            at_session_start=True,
        )

        self.assertIn("1 STOP TOTAL", planner._voice.speak.call_args[0][0])

    def test_grid_load_pluralises_multiple_stops(self):
        planner = self._planner(countdown=True)

        planner._announce_strategy(
            _race_strategy([_stint(compound="Soft", start_fuel=30.0)] * 3),
            at_session_start=True,
        )

        self.assertIn("2 STOPS TOTAL", planner._voice.speak.call_args[0][0])

    def test_in_progress_no_stop_with_fuel_stays_silent(self):
        planner = self._planner(countdown=False)

        # Single stint to the finish: player already has tyres and fuel to finish.
        planner._announce_strategy(_race_strategy([_saving_stint(laps=20)]), at_session_start=False)

        planner._voice.speak.assert_not_called()

    def test_in_progress_stop_announces_stop_needed(self):
        planner = self._planner(countdown=False)

        # Two stints -> one stop still to come.
        planner._announce_strategy(_race_strategy([_stint(laps=10), _stint(laps=10)]), at_session_start=False)

        spoken = planner._voice.speak.call_args[0][0]
        self.assertIn("1 more stop", spoken)
        self.assertNotIn("Start with", spoken)

    def test_in_progress_saving_target_announced_once_then_deduped(self):
        planner = self._planner(countdown=False)

        planner._announce_strategy(_race_strategy([_saving_stint(laps=20, saving_factor=0.05)]), at_session_start=False)
        planner._announce_strategy(_race_strategy([_saving_stint(laps=20, saving_factor=0.05)]), at_session_start=False)

        self.assertEqual(planner._voice.speak.call_count, 1)
        spoken = planner._voice.speak.call_args[0][0]
        self.assertIn("5 percent", spoken)

    def test_in_progress_saving_all_clear_when_target_drops(self):
        planner = self._planner(countdown=False)

        planner._announce_strategy(_race_strategy([_saving_stint(laps=20, saving_factor=0.05)]), at_session_start=False)
        planner._announce_strategy(_race_strategy([_saving_stint(laps=20, saving_factor=0.0)]), at_session_start=False)

        spoken = [call[0][0] for call in planner._voice.speak.call_args_list]
        self.assertEqual(len(spoken), 2)
        self.assertIn("full pace", spoken[1].lower())


def _pooled_session(**overrides):
    fields = {
        "simulator_name": "Sim",
        "track_name": "Track",
        "player_car_name": "Car",
        "player_car_class": "GT3",
        "track_length_meters": 5000.0,
        "track_wetness_bucket": 0,
        "track_temp_bucket": 0,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestPooledDegradationSource(unittest.TestCase):
    def test_cold_start_serves_default_prior_slope(self):
        # Empty pool: shape is the shipped per-class prior (medium: 0.012 s
        # per tyre-km) and severity is the pure prior k=1, so the slope on a
        # 5 km lap is exactly 0.06 s/lap with a wide-but-sane upper bound.
        source = PooledDegradationSource(_pooled_db(), _pooled_session())
        pooled = source.linearized_slope_for("Medium", age_horizon_laps=30.0)
        self.assertIsNotNone(pooled)
        self.assertAlmostEqual(pooled.slope, 0.06, places=6)
        self.assertTrue(pooled.from_default_shape)
        self.assertEqual(pooled.local_weight, 0.0)
        self.assertGreater(pooled.slope_high, pooled.slope)
        self.assertLess(pooled.slope_high, 0.2)  # never a fabricated cliff

    def test_local_data_recovers_true_slope(self):
        rows = _pooled_sample_stints(4, 12, slope=0.10)
        db = _pooled_db(global_rows=rows, track_rows=rows)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=11.0)  # kicks the fit
        _settle_pooled(source)
        pooled = source.linearized_slope_for("Soft", age_horizon_laps=11.0)
        self.assertIsNotNone(pooled)
        self.assertAlmostEqual(pooled.slope, 0.10, places=3)
        self.assertFalse(pooled.from_default_shape)
        self.assertGreaterEqual(pooled.local_weight, 0.9)

    def test_auto_seed_runs_once_when_pool_is_empty(self):
        db = _pooled_db(sample_count=0)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        source.linearized_slope_for("Medium", age_horizon_laps=30.0)
        # Two classes fit concurrently on their own threads; the seed migration
        # is a full race_stints scan and must still run exactly once.
        _settle_pooled(source)
        self.assertEqual(db.seed_lap_samples_from_race_stints.call_count, 1)

    def test_no_seed_when_pool_has_rows(self):
        db = _pooled_db(sample_count=5)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        db.seed_lap_samples_from_race_stints.assert_not_called()

    def test_unclassifiable_compound_returns_none(self):
        source = PooledDegradationSource(_pooled_db(), _pooled_session())
        self.assertIsNone(source.linearized_slope_for("???", age_horizon_laps=30.0))

    def test_missing_track_length_returns_none(self):
        # Without a track length the tyre-km axis is undefined; the adapter
        # must fall back to the local-only fit, not fabricate a slope.
        session = _pooled_session(track_length_meters=None)
        source = PooledDegradationSource(_pooled_db(), session)
        self.assertIsNone(source.linearized_slope_for("Soft", age_horizon_laps=30.0))

    def test_new_laps_refit_the_local_half_only(self):
        rows = _pooled_sample_stints(4, 12)
        db = _pooled_db(global_rows=rows, track_rows=rows)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        global_reads = db.get_global_lap_samples.call_count
        local_reads = db.get_track_lap_samples.call_count
        # The grid search asks repeatedly per recalc; the fit must not re-run.
        for _ in range(6):
            source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        self.assertEqual(db.get_track_lap_samples.call_count, local_reads)

        # A new stored lap bumps the generation and invalidates the memo: the
        # stale model is served immediately and ONE background refresh runs.
        db.lap_sample_generation = 1
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        source._refresh_threads["soft"].join(timeout=10.0)
        # THIS circuit is re-read - that is the half the new lap landed in, and
        # the half the mid-race drift review watches.
        self.assertEqual(db.get_track_lap_samples.call_count, local_reads + 1)
        # The pooled shape spans EVERY circuit, so one more lap here cannot
        # move it. Re-reading that slice per lap is the largest read in the
        # chain and bought nothing.
        self.assertEqual(db.get_global_lap_samples.call_count, global_reads)

        # The refreshed model re-keys the memo: no further reads.
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        self.assertEqual(db.get_track_lap_samples.call_count, local_reads + 1)

    def test_new_laps_do_not_refit_the_cross_track_prior(self):
        # The prior fits severity at up to MAX_PRIOR_REFERENCE_TRACKS other circuits;
        # their rows cannot change while the car is on track.
        rows = _pooled_sample_stints(4, 12)
        summaries = [
            {"circuit": "other-a", "n_laps": 90},
            {"circuit": "other-b", "n_laps": 80},
        ]
        db = _pooled_db(global_rows=rows, track_rows=rows, summaries=summaries)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        summary_reads = db.get_lap_sample_track_summaries.call_count
        reads_after_first = db.get_track_lap_samples.call_count
        self.assertGreater(summary_reads, 0)

        db.lap_sample_generation = 1
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        source._refresh_threads["soft"].join(timeout=10.0)

        # Exactly one further circuit read: this one. Neither reference circuit
        # is touched, and the summary table is not re-read at all.
        self.assertEqual(db.get_track_lap_samples.call_count, reads_after_first + 1)
        self.assertEqual(db.get_lap_sample_track_summaries.call_count, summary_reads)

    def test_weather_change_recomputes_both_stable_halves(self):
        # The session halves are memoized on keys carrying the weather buckets,
        # so rain or a temperature crossing still rebuilds them - which is what
        # stops a dry-track shape and prior being served into a wet race.
        rows = _pooled_sample_stints(4, 12)
        summaries = [{"circuit": "other-a", "n_laps": 90}]
        db = _pooled_db(global_rows=rows, track_rows=rows, summaries=summaries)
        session = _pooled_session()
        source = PooledDegradationSource(db, session)
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        global_reads = db.get_global_lap_samples.call_count
        summary_reads = db.get_lap_sample_track_summaries.call_count

        session.track_wetness_bucket = 3
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)

        self.assertEqual(db.get_global_lap_samples.call_count, global_reads + 1)
        self.assertEqual(db.get_lap_sample_track_summaries.call_count, summary_reads + 1)

    def test_memo_hit_costs_no_database_work(self):
        # A memo hit runs on the connector thread up to 7x per recalculation, per
        # lap; keyed on the storage layer's O(1) write generation, a hit touches
        # no db method at all.
        rows = _pooled_sample_stints(4, 12)
        db = _pooled_db(global_rows=rows, track_rows=rows)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        db.reset_mock()  # forget the fit's own reads (and its one seed check)
        for _ in range(7):  # one full strategy grid search
            self.assertIsNotNone(
                source.linearized_slope_for("Soft", age_horizon_laps=30.0)
            )
        self.assertEqual(db.count_lap_samples.call_count, 0)
        self.assertEqual(db.method_calls, [])
        # assess() shares the memo and must be just as free.
        self.assertIsNotNone(source.assess("Soft"))
        self.assertEqual(db.method_calls, [])

    def test_weather_bucket_change_invalidates_the_memo(self):
        # Weather is mutated IN PLACE on the very session object this source
        # holds (SessionStateManager.emit_weather), and no session-change event
        # rebuilds the source - so re-reading the buckets inside the memo key
        # is the only thing standing between a rain lap and a plan built on the
        # dry-track model. A temperature crossing likewise selects a different
        # global pool. Cheapening the key must not cost this.
        rows = _pooled_sample_stints(4, 12)
        db = _pooled_db(global_rows=rows, track_rows=rows)
        session = _pooled_session()
        source = PooledDegradationSource(db, session)
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        car_class = source._car_key.car_class
        reads = db.get_global_lap_samples.call_count
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        self.assertEqual(db.get_global_lap_samples.call_count, reads)  # a hit

        session.track_temp_bucket = 2  # track temperature crossed 30C
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        source._refresh_threads["soft"].join(timeout=10.0)
        self.assertEqual(db.get_global_lap_samples.call_count, reads + 1)
        db.get_global_lap_samples.assert_called_with("soft", car_class, 2, False)

        session.track_wetness_bucket = 2  # and then it rained
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        source._refresh_threads["soft"].join(timeout=10.0)
        self.assertEqual(db.get_global_lap_samples.call_count, reads + 2)
        db.get_global_lap_samples.assert_called_with("soft", car_class, 2, True)

    def test_memo_invalidated_by_a_real_lap_sample_write(self):
        # End-to-end against a REAL DatabaseManager rather than a mocked
        # generation: storing a lap must move the key the memo is built on, or
        # the estimate would never see the laps the driver is putting in.
        with _pooled_real_db() as db:
            source = PooledDegradationSource(db, _pooled_session())
            first = source._model_key("soft")
            self.assertEqual(source._model_key("soft"), first)  # stable at rest
            _store_pooled_lap_sample(db)
            self.assertNotEqual(source._model_key("soft"), first)

    def test_per_lap_refit_runs_off_the_calling_thread(self):
        # PlayerStintLogger stores one lap_samples row every lap, so the
        # generation-keyed memo misses once per lap inside the connector-thread
        # lap loop.
        # The miss must serve the stale model synchronously and do the refit
        # (unbounded reads + bootstraps) on a background thread.
        rows = _pooled_sample_stints(4, 12)
        db = _pooled_db(global_rows=rows, track_rows=rows)
        source = PooledDegradationSource(db, _pooled_session())
        source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        _settle_pooled(source)
        first = source.linearized_slope_for("Soft", age_horizon_laps=30.0)

        reader_threads = []
        base_rows = list(rows)

        def record_thread(*_args, **_kwargs):
            reader_threads.append(threading.current_thread())
            return list(base_rows)

        # Instrument the LOCAL read: that is the half a new lap still refits.
        db.get_track_lap_samples.side_effect = record_thread
        db.lap_sample_generation = 1
        stale = source.linearized_slope_for("Soft", age_horizon_laps=30.0)
        # Served from the stale model without blocking on a refit.
        self.assertEqual(stale.slope, first.slope)
        source._refresh_threads["soft"].join(timeout=10.0)
        self.assertTrue(reader_threads)
        self.assertTrue(
            all(t is not threading.current_thread() for t in reader_threads)
        )

    def test_first_fit_runs_off_the_calling_thread(self):
        # The FIRST ask per session/class lands on the connector thread just
        # like every later one: _models is empty at the start of every session
        # (the planner drops the source on session change), and in practice /
        # qualifying the first ask comes from _update_collection_state, the
        # very first statement of on_player_lap_completed - at the start/finish
        # line. Fitting there means the seed migration, full table-slice reads
        # and up to 9 cluster bootstraps inline, a cost unbounded in history.
        rows = _pooled_sample_stints(4, 12, slope=0.10)
        db = _pooled_db(global_rows=rows, track_rows=rows, sample_count=0)
        caller = threading.current_thread()
        reader_threads = []
        # Every lap-sample read is held until the caller has been served, so a
        # fit on the calling thread cannot pass this test by being fast.
        release = threading.Event()

        def record_thread(*_args, **_kwargs):
            reader_threads.append(threading.current_thread())
            release.wait(timeout=10.0)
            return list(rows)

        db.get_global_lap_samples.side_effect = record_thread
        db.get_track_lap_samples.side_effect = record_thread
        source = PooledDegradationSource(db, _pooled_session())

        first = source.linearized_slope_for("Soft", age_horizon_laps=11.0)
        # Served immediately from the shipped prior, with the reads still held.
        self.assertIsNotNone(first)
        self.assertTrue(first.from_default_shape)
        self.assertEqual(first.local_weight, 0.0)
        self.assertNotIn(caller, reader_threads)

        release.set()
        _settle_pooled(source)
        self.assertTrue(reader_threads)
        self.assertTrue(all(t is not caller for t in reader_threads))
        # Seeding is part of the off-thread work, and the real model lands.
        db.seed_lap_samples_from_race_stints.assert_called_once()
        settled = source.linearized_slope_for("Soft", age_horizon_laps=11.0)
        self.assertFalse(settled.from_default_shape)
        self.assertAlmostEqual(settled.slope, 0.10, places=3)

    def test_prewarm_reports_readiness_without_blocking(self):
        rows = _pooled_sample_stints(4, 12)
        mock_db = _pooled_db(global_rows=rows, track_rows=rows)
        release = _pin_pooled_fit(mock_db)
        source = PooledDegradationSource(mock_db, _pooled_session())
        # Nothing to wait for: no compound class, so the legacy fit answers.
        self.assertTrue(source.prewarm("???"))
        self.assertTrue(source.prewarm(None))
        # A real class: the first call kicks the fit and reports "not ready".
        self.assertFalse(source.prewarm("Soft"))
        release.set()
        _settle_pooled(source)
        self.assertTrue(source.prewarm("Soft"))

    def test_seeded_rows_inform_shape_but_not_confidence(self):
        # Seeded race_stints rows soften the cold start (they may fit the
        # global shape) but are censored best-per-age franken-stints: the
        # design reserves confidence claims - severity fit, stint counts,
        # local_weight - for fully-recorded laps.
        seeded = [dict(row, provenance="seeded") for row in _pooled_sample_stints(4, 12)]
        db = _pooled_db(global_rows=seeded, track_rows=seeded)
        source = PooledDegradationSource(db, _pooled_session())
        source.assess("Soft")  # kicks the off-thread fit
        _settle_pooled(source)
        assessment = source.assess("Soft")
        self.assertIsNotNone(assessment)
        self.assertFalse(assessment.shape_is_default)  # seeds DID fit a shape
        self.assertEqual(assessment.local_weight, 0.0)  # but confer no confidence
        self.assertEqual(assessment.local_stints, 0)
        self.assertEqual(assessment.local_laps, 0)


class TestBriefingWearFloor(unittest.TestCase):
    """A posterior reading 'tyres get faster with age' is floored to non-negative wear for planning consumers."""

    def _negative_posterior_source(self, planner):
        source = planner._pooled_degradation_source()
        source.linearized_slope_for("Soft", age_horizon_laps=11.0)  # kicks the fit
        _settle_pooled(source)
        pooled = source.linearized_slope_for("Soft", age_horizon_laps=11.0)
        self.assertLess(pooled.slope, 0.0, "fixture failed to drive the posterior negative")
        return source

    def test_negative_posterior_still_yields_a_usable_tyre_option(self):
        rows = _pooled_sample_stints(4, 12, slope=-0.10, compound_class="soft")
        planner = _pooled_planner(_pooled_db(global_rows=rows, track_rows=rows))
        source = self._negative_posterior_source(planner)

        records = _rich_compound_records("Soft", tau0=90.0, k=0.10, n_laps=60, seed=1)
        curves = build_frontier_curves(
            records,
            fuel_penalty_per_liter=W,
            degradation_source=source,
        )
        options = planner._tyre_options(records, curves, session_seconds=1800.0)

        self.assertTrue(options)
        for option in options:
            losses = option.cumulative_loss
            self.assertEqual(losses[0], 0.0)
            for age in range(1, len(losses)):
                self.assertGreater(losses[age], losses[age - 1])

    def test_the_floored_loss_is_the_same_rate_the_pace_curve_charges(self):
        """The floored loss rate is the same one the pace curve charges."""
        rows = _pooled_sample_stints(4, 12, slope=-0.10, compound_class="soft")
        planner = _pooled_planner(_pooled_db(global_rows=rows, track_rows=rows))
        source = self._negative_posterior_source(planner)

        records = _rich_compound_records("Soft", tau0=90.0, k=0.10, n_laps=60, seed=1)
        curves = build_frontier_curves(
            records,
            fuel_penalty_per_liter=W,
            degradation_source=source,
        )
        option = planner._tyre_options(records, curves, session_seconds=1800.0)[0]

        self.assertAlmostEqual(curves[option.compound].coeff_a, LAP_TIME_LINEAR_MIN_SLOPE)
        self.assertAlmostEqual(option.cumulative_loss[1], LAP_TIME_LINEAR_MIN_SLOPE)


class TestInitialStrategyWaitsForPooledFit(unittest.TestCase):
    """The grid plan must not be sized from the cold-start placeholder."""

    def _planner(self):
        """Planner whose pooled fit is pinned unready until the test releases it; returns (planner, release)."""
        rows = _pooled_sample_stints(4, 12)
        # Lap-boundary history is what the session-update gate now reads:
        # it waits on the compounds a plan could actually be built from,
        # not on a player_compound that no pre-race stage ever carries.
        mock_db = _pooled_db(
            global_rows=rows,
            track_rows=rows,
            boundaries=_rich_compound_records("Soft", tau0=90.0, k=0.05, n_laps=12, seed=1),
        )
        release = _pin_pooled_fit(mock_db)
        planner = _pooled_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.race_type = RaceType.LAP
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 30
        planner._setup_instruction.apply(SetupInstructionEvent.ARM)  # the race owes its setup instruction
        return planner, release

    def test_attempt_deferred_until_the_off_thread_fit_lands(self):
        # "LOAD N LITER AND START WITH X TIRES" is announced once and latched.
        # The pooled fit runs off-thread, so on the first frames the source
        # still serves the shipped prior; sizing the grid call from it would
        # ignore this driver's whole history at the track AND consume the
        # once-per-lap attempt key, so nothing would ever rebuild it. The
        # retry must come back on a later frame instead.
        planner, release = self._planner()
        player = _player_on("Soft")
        with patch.object(planner, "_calculate_initial_strategy") as calc:
            planner.on_player_telemetry_update(None, player, None, planner.session_info)
            calc.assert_not_called()
            self.assertIsNone(planner._last_initial_strategy_attempt_key)

            release.set()
            _settle_pooled(planner._degradation_source_cache)
            planner.on_player_telemetry_update(None, player, None, planner.session_info)
            calc.assert_called_once()
            self.assertIsNotNone(planner._last_initial_strategy_attempt_key)

    def test_session_update_path_defers_too(self):
        """The session-update path also defers to the cold-model gate."""
        planner, release = self._planner()
        planner.session_info.status = SessionStatus.PRE_RACE
        planner.session_info.player_compound = "Soft"
        planner.current_strategy = None
        with patch.object(planner, "_calculate_initial_strategy") as calc:
            planner.on_session_update(planner.session_info, None, "session_total")
            calc.assert_not_called()

            release.set()
            _settle_pooled(planner._degradation_source_cache)
            planner.on_session_update(planner.session_info, None, "session_total")
            calc.assert_called_once()

    def test_unpoolable_compound_never_defers(self):
        # An unclassifiable compound (AC 'Street') has no pooled model to wait
        # for - the local fit is the answer - so the strategy is attempted on
        # the first frame. Nothing here waits on a fit, so it starts released.
        planner, release = self._planner()
        release.set()
        with patch.object(planner, "_calculate_initial_strategy") as calc:
            planner.on_player_telemetry_update(
                None, _player_on("Street"), None, planner.session_info
            )
        calc.assert_called_once()


class TestSeedCanonicalize(unittest.TestCase):
    def test_canonicalizes_track_layout_car_and_compound(self):
        row = {
            "simulator": "Sim",
            "track": "Track Name - GP",
            "car_name": "Testcar Mk1",
            "tyre_compound": "Soft",
        }
        result = _seed_canonicalize(row)
        self.assertIsNotNone(result)
        self.assertEqual(result["circuit"], "track name")
        self.assertEqual(result["layout"], "gp")
        self.assertEqual(result["car_id"], "testcar mk1")
        self.assertEqual(result["compound_class"], "soft")
        self.assertTrue(result["car_class"])  # non-empty (storage requires it)

    def test_unknown_car_rows_are_skipped(self):
        # The LMU 'Unknown' sentinel (and empty names) must not seed rows that
        # would pool unrelated cars under one fake identity.
        self.assertIsNone(_seed_canonicalize({"simulator": "Sim", "track": "Track", "car_name": "Unknown"}))
        self.assertIsNone(_seed_canonicalize({"simulator": "Sim", "track": "Track", "car_name": ""}))

    def test_unknown_track_rows_are_skipped(self):
        self.assertIsNone(_seed_canonicalize({"simulator": "Sim", "track": "", "car_name": "Testcar Mk1"}))

    def test_lmu_rows_seed_with_a_real_class(self):
        # race_stints never stored a class and the seed has no session to ask, so
        # canonical_car must derive one from the car name alone. These are the
        # exact (track, car_name) pairs of the user's Paul Ricard rows.
        rows = {
            "Ford Mustang LMGT3": "GT3",
            "Oreca 07": "LMP2",
        }
        for car_name, car_class in rows.items():
            with self.subTest(car_name=car_name):
                result = _seed_canonicalize(
                    {
                        "simulator": "Le Mans Ultimate",
                        "track": "Paul Ricard - ELMS",
                        "car_name": car_name,
                        "tyre_compound": "Slick Medium (M)",
                    }
                )
                self.assertIsNotNone(result)
                self.assertEqual(result["car_class"], car_class)
                self.assertEqual(result["circuit"], "paul ricard")

    def test_seeded_lmu_gt3_shares_the_circuit_pool_with_ac_gt3(self):
        # The point of the class: the user's AC and LMU laps at Paul Ricard
        # are the same circuit AND the same class, so they jointly identify
        # one k_track instead of sitting in disjoint pools.
        lmu = _seed_canonicalize(
            {
                "simulator": "Le Mans Ultimate",
                "track": "Paul Ricard - ELMS",
                "car_name": "Mercedes-AMG LMGT3",
                "tyre_compound": "Slick Medium (M)",
            }
        )
        ac = _seed_canonicalize(
            {
                "simulator": "Assetto Corsa",
                "track": "jt_paul_ricard - long_chic",
                "car_name": "ks_ferrari_488_gt3",
                "tyre_compound": "Medium",
            }
        )
        self.assertEqual(lmu["circuit"], ac["circuit"])
        self.assertEqual(lmu["car_class"], ac["car_class"])
        # Different cars and layouts still stay distinct.
        self.assertNotEqual(lmu["car_id"], ac["car_id"])
        self.assertNotEqual(lmu["layout"], ac["layout"])


class TestDegradationDrift(unittest.TestCase):
    """Mid-race review: announcements ride plan changes, not estimate changes."""

    def _drift_planner(self, *, snapshot_slope=0.10):
        mock_db = MagicMock()
        mock_db.get_lap_boundaries.return_value = [
            _boundary_record("Soft", 1.0, 90.0, 50.0, record_id=1)
        ]
        planner = _make_planner(mock_db, session_type=SessionType.RACE)
        planner.session_info.race_type = RaceType.LAP
        planner.session_info.overloaded_session_total = None
        planner.session_info.session_total = 30
        planner.current_strategy = _race_strategy([_stint(laps=10), _stint(laps=10)])
        planner._strategy_base_lap = 0
        planner._current_stint_start_lap = 0
        stub = _StubDegradationSource(slope=snapshot_slope)
        planner._pooled_degradation_source = lambda: stub
        planner._strategy_slope_snapshot = {"Soft": snapshot_slope}
        return planner, stub

    def _lap(self, planner, lap_number):
        player = SimpleNamespace(
            lap_number=lap_number,
            fuel_liters=50.0,
            current_tyre_age_laps=5.0,
            wheel_compounds=[SimpleNamespace(tyre_compound="Soft") for _ in range(4)],
        )
        with patch.object(planner, "_check_fuel_consumption"), \
             patch.object(planner, "_in_progress_strategy_check"), \
             patch.object(planner, "_precalculate_strategy_before_pit"):
            planner.on_player_lap_completed(
                MagicMock(), None, player, None, None, planner.session_info
            )

    @staticmethod
    def _non_box_calls(planner):
        """Everything spoken that is not a box call."""
        return [
            call[0][0] for call in planner._voice.speak.call_args_list
            if not call[0][0].startswith("Box")
        ]

    def test_drift_below_threshold_never_replans(self):
        planner, stub = self._drift_planner()
        stub.slope = 0.115  # 15% drift: under the 25% threshold
        with patch.object(planner, "_build_strategy_with_current_fuel") as rebuild:
            for lap in (3, 4, 5, 6):
                self._lap(planner, lap)
        rebuild.assert_not_called()
        planner._voice.speak.assert_not_called()
        self.assertEqual(planner._degradation_drift_laps, 0)

    def test_single_drifted_lap_does_not_replan(self):
        planner, stub = self._drift_planner()
        stub.slope = 0.15  # 50% drift, but only one lap of it
        with patch.object(planner, "_build_strategy_with_current_fuel") as rebuild:
            self._lap(planner, 5)
        rebuild.assert_not_called()
        planner._voice.speak.assert_not_called()
        self.assertEqual(planner._degradation_drift_laps, 1)

    def test_confirmed_drift_with_material_change_adopts_silently(self):
        """Confirmed drift with a material change adopts silently; only the box ladder speaks."""
        planner, stub = self._drift_planner()
        stub.slope = 0.15  # 50% drift, sustained
        # Rebuilt plan pits 2 laps earlier (abs lap 8 vs 10): material.
        candidate = _race_strategy([_stint(laps=2), _stint(laps=12)])
        with patch.object(
            planner, "_build_strategy_with_current_fuel", return_value=candidate
        ) as rebuild:
            self._lap(planner, 5)   # first confirmation lap
            self._lap(planner, 6)   # second: confirmed -> rebuild -> adopt
        rebuild.assert_called_once()
        self.assertIs(planner.current_strategy, candidate)
        self.assertEqual(self._spoken(planner), ["Box in two laps."])
        # Anchors rebased to the adoption lap; stale pre-calc dropped.
        self.assertEqual(planner._strategy_base_lap, 6)
        self.assertEqual(planner._current_stint_start_lap, 6)
        self.assertIsNone(planner._next_strategy_at_pit)
        # The snapshot now reflects the adopted plan's slopes.
        self.assertEqual(planner._strategy_slope_snapshot, {"Soft": 0.15})

    def test_confirmed_drift_with_equivalent_plan_stays_silent(self):
        planner, stub = self._drift_planner()
        stub.slope = 0.15
        original = planner.current_strategy
        # Rebuilt plan pits on the same lap (6 + 4 = 10) with the same stop
        # count: not materially different, the flapping guard holds it.
        candidate = _race_strategy([_stint(laps=4), _stint(laps=10)])
        with patch.object(
            planner, "_build_strategy_with_current_fuel", return_value=candidate
        ) as rebuild:
            self._lap(planner, 5)
            self._lap(planner, 6)   # confirmed -> rebuild -> equivalent -> keep
            # The snapshot rebased to the new slope on rejection, so the SAME
            # persistent shift must never re-confirm and re-run the expensive
            # rebuild every DEGRADATION_DRIFT_CONFIRM_LAPS laps.
            self._lap(planner, 7)
            self._lap(planner, 8)
        rebuild.assert_called_once()
        self.assertIs(planner.current_strategy, original)
        # Nothing but box calls ever (the lap-8 'Box in two laps.' for the
        # ORIGINAL plan's lap-10 stop is ordinary box-call behaviour).
        self.assertEqual(self._non_box_calls(planner), [])
        self.assertEqual(planner._strategy_slope_snapshot, {"Soft": 0.15})
        self.assertEqual(planner._degradation_drift_laps, 0)

    def test_oscillating_estimates_never_narrate_the_plan(self):
        """A drifting estimate produces instructions or nothing, never commentary."""
        planner, stub = self._drift_planner()
        stub.slope = 0.15
        candidate = _race_strategy([_stint(laps=2), _stint(laps=12)])
        with patch.object(
            planner, "_build_strategy_with_current_fuel", return_value=candidate
        ):
            self._lap(planner, 5)
            self._lap(planner, 6)   # adopts, silently
            self._lap(planner, 7)
            self._lap(planner, 8)
        self.assertEqual(self._non_box_calls(planner), [])

    def test_no_snapshot_means_no_drift_machinery(self):
        planner, stub = self._drift_planner()
        planner._strategy_slope_snapshot = None
        stub.slope = 10.0
        with patch.object(planner, "_build_strategy_with_current_fuel") as rebuild:
            self._lap(planner, 5)
            self._lap(planner, 6)
        rebuild.assert_not_called()
        planner._voice.speak.assert_not_called()

    def _spoken(self, planner):
        return [call[0][0] for call in planner._voice.speak.call_args_list]

    def test_adoption_with_two_lap_first_stint_speaks_only_box_in_two(self):
        # The adoption lap IS the laps_to_pit==2 window of the new plan (the
        # base rebases to the adoption lap): suppressing the ladder there
        # would lose the 'Box in two laps.' warning entirely. The two-lap
        # warning stays BARE - a service list two laps out is forgotten before
        # the driver reaches the lane, and their only decision now is when to
        # come in.
        planner, stub = self._drift_planner()
        stub.slope = 0.15
        candidate = _race_strategy([_stint(laps=2), _stint(laps=12)])
        with patch.object(
            planner, "_build_strategy_with_current_fuel", return_value=candidate
        ):
            self._lap(planner, 5)
            self._lap(planner, 6)  # adoption lap
        self.assertEqual(self._spoken(planner), ["Box in two laps."])

    def test_box_this_lap_carries_the_service_the_crew_will_do(self):
        """The last-lap box call carries the service list, with fuel sized at the stop."""
        planner, stub = self._drift_planner()
        stub.slope = 0.15
        candidate = _race_strategy([_stint(laps=1), _stint(laps=13)])
        with patch.object(
            planner, "_build_strategy_with_current_fuel", return_value=candidate
        ):
            self._lap(planner, 5)
            self._lap(planner, 6)  # adoption lap: box at the end of this lap
        self.assertEqual(
            self._spoken(planner),
            ["Box box this lap. New tyres. Load 2 liters, to 50."],
        )

    def test_adopted_immediate_stop_is_called_and_replans_when_ignored(self):
        # Wear drifted up so hard that wear_laps_left==0: the candidate counts
        # an immediate stop no stint expresses (pit_stops > len(stints)-1).
        # It must be adopted (the stop moved from lap 10 to NOW), voiced as
        # 'Box box this lap.', and treated as skipped two laps later if the
        # player drives on.
        planner, stub = self._drift_planner()
        stub.slope = 0.15
        post_stop = _stint(laps=14)
        candidate = RaceStrategy(
            total_time_seconds=post_stop.total_time_seconds,
            total_laps=post_stop.laps,
            pit_stops=1,  # the immediate stop, counted but not stint-expressed
            stints=[post_stop],
        )
        with patch.object(
            planner, "_build_strategy_with_current_fuel", return_value=candidate
        ):
            self._lap(planner, 5)
            self._lap(planner, 6)  # adoption
            self.assertIs(planner.current_strategy, candidate)
            self.assertEqual(
                self._spoken(planner),
                ["Box box this lap. New tyres. Load 2 liters, to 50."],
            )
            # Grace lap: the player is expected to be diving into the pits.
            with patch.object(planner, "_replan_after_skipped_stop") as replan:
                self._lap(planner, 7)
                replan.assert_not_called()
                self._lap(planner, 8)  # still out on track: the stop was skipped
                replan.assert_called_once()

    def test_replanned_immediate_stop_is_called_again(self):
        # The driver ignores 'box now'. Two laps later the plan is rebuilt -
        # and comes back as an immediate stop again, because the tyres are
        # still past their limit. Nothing downstream can voice that stop: no
        # boundary expresses a stop at 0, strategy_alerted has been latched
        # since the grid, and _in_progress_strategy_check /
        # _precalculate_strategy_before_pit never speak. Unless the replan
        # itself makes the call, the single most urgent instruction there is
        # goes silent for the rest of the race while the optimiser quietly
        # re-runs every other lap.
        planner, _stub = self._drift_planner()
        post_stop = _stint(laps=14)
        immediate = RaceStrategy(
            total_time_seconds=post_stop.total_time_seconds,
            total_laps=post_stop.laps,
            pit_stops=1,  # counted but not stint-expressed
            stints=[post_stop],
        )
        planner.current_strategy = immediate
        planner._strategy_base_lap = 6
        planner._current_stint_start_lap = 6
        planner._setup_instruction.apply(SetupInstructionEvent.ARM)
        planner._setup_instruction.apply(SetupInstructionEvent.SPOKEN)  # mid-race: the grid call is long gone

        with patch.object(planner, "_is_pre_session", return_value=False), \
             patch.object(
                 planner, "_build_strategy_with_current_fuel", return_value=immediate
             ):
            self._lap(planner, 7)  # grace lap: expected to be diving into the pits
            self.assertEqual(self._spoken(planner), [])
            self._lap(planner, 8)  # still out: overdue -> replan

        self.assertIs(planner.current_strategy, immediate)
        self.assertEqual(planner._strategy_base_lap, 8)  # rebased on this lap
        self.assertTrue(
            self._spoken(planner)[-1].startswith("Box box this lap."),
            self._spoken(planner),
        )

    def test_fuel_check_skipped_under_immediate_stop_plan(self):
        # An immediate-stop plan's first stint has not started: its start
        # fuel is the post-refuel load. Comparing the near-empty tank against
        # it must not fire lift-and-coast / strategy-review tiers.
        planner, _stub = self._drift_planner()
        post_stop = _stint(laps=14, start_fuel=60.0)
        planner.current_strategy = RaceStrategy(
            total_time_seconds=post_stop.total_time_seconds,
            total_laps=post_stop.laps,
            pit_stops=1,
            stints=[post_stop],
        )
        planner._strategy_base_lap = 6
        planner._current_stint_start_lap = 6
        planner.session_info.session_type = SessionType.RACE
        player = SimpleNamespace(fuel_liters=2.0)
        planner._check_fuel_consumption(player, current_lap=7, track_info=None)
        planner._voice.speak.assert_not_called()


class TestAlwaysAStrategy(unittest.TestCase):
    """With a pooled source a strategy is computable from the first clean laps."""

    def _two_lap_records(self):
        return [
            _boundary_record("Soft", float(age), 90.0 + 0.1 * age, 50.0, record_id=age)
            for age in (1, 2)
        ]

    def test_two_clean_laps_yield_strategy_where_legacy_returns_none(self):
        records = self._two_lap_records()
        legacy = find_optimal_pit_strategy(
            records, total_laps=10, fuel_capacity_liters=100.0, fuel_penalty_per_liter=W,
        )
        self.assertIsNone(legacy)

        result = find_optimal_pit_strategy(
            records, total_laps=10, fuel_capacity_liters=100.0, fuel_penalty_per_liter=W,
            degradation_source=_StubDegradationSource(slope=0.08),
        )
        self.assertIsNotNone(result)
        strategy, envelopes = result.strategy, result.envelopes
        self.assertEqual(strategy.total_laps, 10)
        self.assertIn("Soft", envelopes)

    def test_curve_base_is_best_clean_lap_below_fit_minimum(self):
        records = self._two_lap_records()
        curves = build_frontier_curves(
            records, fuel_penalty_per_liter=W,
            degradation_source=_StubDegradationSource(slope=0.08),
        )
        curve = curves["Soft"]
        # Base = the best fuel-corrected clean lap (age 1: 90.1s raw).
        expected_base = 90.1 / (1.0 + W * 50.0)
        self.assertAlmostEqual(curve.coeff_b, expected_base, places=6)
        self.assertAlmostEqual(curve.coeff_a, 0.08)
        self.assertAlmostEqual(curve.coeff_a_high, 0.12)

    def test_no_clean_laps_still_yields_no_curve(self):
        # A compound with zero clean laps has no base pace to anchor on: the
        # pooled prior supplies degradation, never pace.
        curves = build_frontier_curves(
            [], fuel_penalty_per_liter=W,
            degradation_source=_StubDegradationSource(),
        )
        self.assertEqual(curves, {})


def _uncertain_curve(compound, base, slope, slope_high, horizon=30.0):
    """A curve whose point estimate is flat but whose upper CI bound is not."""
    return LapTimeCurve(
        compound=compound,
        raw_points=[(0.0, base)],
        percentile_points=[(0.0, base), (horizon, base + slope * horizon)],
        model="linear",
        coeff_a=slope,
        coeff_b=base,
        coeff_a_high=slope_high,
    )


class TestDegradationUncertainty(unittest.TestCase):
    """The doubt is cumulative over a stint, and it is measured in seconds."""

    def test_uncertainty_integrates_over_the_stint(self):
        # A stint of N laps ages the tyre through 0..N-1, so the band between
        # the point estimate and its upper bound sums to band * N * (N-1) / 2 -
        # not band * N, which would quote the last lap's doubt as the whole
        # stint's.
        curve = _uncertain_curve("Medium", 90.0, 0.01, 0.11)
        self.assertAlmostEqual(
            degradation_uncertainty_seconds(curve, 10), 0.10 * 10 * 9 / 2
        )
        self.assertAlmostEqual(degradation_uncertainty_seconds(curve, 1), 0.0)

    def test_no_interval_means_no_doubt(self):
        # The legacy raw fitter reports no CI at all. Inventing doubt for it
        # would abort every plan built off a compound the pooled model cannot
        # classify.
        curve = _uncertain_curve("Medium", 90.0, 0.01, None)
        self.assertEqual(degradation_uncertainty_seconds(curve, 40), 0.0)

    def test_gate_scales_with_the_stop_it_is_choosing_against(self):
        # The SAME interval is decisive where a stop is cheap and immaterial
        # where it is expensive, so the threshold has to be the stop.
        curve = _uncertain_curve("Medium", 90.0, 0.005, 0.2881)
        doubt = degradation_uncertainty_seconds(curve, 19)
        self.assertTrue(
            degradation_is_estimable(curve, stint_laps=19, pit_stop_seconds=doubt + 1.0)
        )
        self.assertFalse(
            degradation_is_estimable(curve, stint_laps=19, pit_stop_seconds=doubt - 1.0)
        )

    def test_long_race_exhausts_a_wide_interval(self):
        # Doubt grows with the square of the stint, so an interval a sprint can
        # absorb still swamps an endurance stint.
        curve = _uncertain_curve("Medium", 90.0, 0.005, 0.2881)
        stop = 90.0
        self.assertTrue(
            degradation_is_estimable(curve, stint_laps=19, pit_stop_seconds=stop)
        )
        self.assertFalse(
            degradation_is_estimable(curve, stint_laps=60, pit_stop_seconds=stop)
        )


class TestUnestimableDegradationOutcome(unittest.TestCase):
    def _constraints(self, slope_high, max_laps=52):
        curve = _uncertain_curve("Medium", 87.287, 0.005, slope_high)
        return {
            "Medium": StintConstraints(
                compound="Medium", curve=curve, fuel_per_lap=2.25, max_laps=max_laps
            )
        }

    def test_doubt_measured_over_the_race_not_the_tank(self):
        # A tank good for 52 laps in a 19-lap race must not accumulate 52 laps
        # of doubt: that reading aborts every sprint it is offered.
        kept, doubt = _drop_unestimable_compounds(
            self._constraints(0.2881),
            total_laps=19,
            total_time_seconds=1800.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        self.assertEqual(sorted(kept), ["Medium"])
        self.assertIsNone(doubt)

    def test_unestimable_compound_reports_what_is_still_measured(self):
        kept, doubt = _drop_unestimable_compounds(
            self._constraints(3.0),
            total_laps=19,
            total_time_seconds=1800.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        self.assertEqual(kept, {})
        self.assertIsNotNone(doubt)
        # Fuel and the compound survive the refusal: only wear was in doubt.
        self.assertEqual(doubt.compound, "Medium")
        self.assertAlmostEqual(doubt.fuel_per_lap_liters, 2.25)
        self.assertEqual(doubt.race_laps, 21)
        self.assertGreater(doubt.uncertainty_seconds, doubt.pit_stop_seconds)

    def test_forecast_carries_exactly_one_outcome(self):
        with self.assertRaises(ValueError):
            StrategyForecast(strategy=None, envelopes={})


class TestLagunaThreeStopRegression(unittest.TestCase):
    """A 30-minute race at 87.287 s base, 0.005 s/lap slope, 0.2881 upper CI, 2.25 L/lap and a ~52-lap tank plans without stops."""

    BASE, SLOPE, SLOPE_HIGH, FUEL = 87.287, 0.005, 0.2881, 2.2497615150174806

    def _plan(self):
        curves = {"Medium": _uncertain_curve("Medium", self.BASE, self.SLOPE, self.SLOPE_HIGH)}
        envelopes = build_tyre_performance_envelopes(curves)
        constraints = build_stint_constraints(
            curves, {"Medium": self.FUEL}, envelopes, fuel_capacity_liters=119.2
        )
        kept, _ = _drop_unestimable_compounds(
            constraints,
            total_laps=19,
            total_time_seconds=1800.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        projections = {
            c: _build_stint_projections(k, W, tyre_change_mode=TyreChangeMode.FULL_CHANGE)
            for c, k in kept.items()
        }
        return envelopes, constraints, _estimate_strategy_time_based(
            total_time_seconds=1800.0,
            stint_projections=projections,
            constraints=kept,
            fuel_penalty_per_liter=W,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )

    def test_flat_wear_is_not_a_six_lap_cliff(self):
        envelopes, constraints, _ = self._plan()
        # At 0.005 s/lap the tyres reach 2% off the pace after hundreds of laps,
        # so the cap must be the tank.
        self.assertGreater(envelopes["Medium"].age_at_good_performance, 100.0)
        self.assertGreater(constraints["Medium"].max_laps, 40)

    def test_thirty_minute_race_needs_no_stop(self):
        _, _, strategy = self._plan()
        self.assertEqual(strategy.pit_stops, 0)
        self.assertEqual(len(strategy.stints), 1)
        # One tank, the whole race: ~21 laps at 2.25 L/lap.
        self.assertGreaterEqual(strategy.total_laps, 20)
        self.assertLess(strategy.stints[0].start_fuel_liters, 60)


class TestTimedPlanStopsAtTheFlag(unittest.TestCase):
    """A timed plan may finish the lap in progress, and nothing beyond it."""

    def _projections(self, max_laps, lap_time=90.0, fuel_per_lap=2.0):
        constraint = StintConstraints(
            compound="Medium",
            curve=_linear_curve("Medium", lap_time, 0.0, max_laps),
            fuel_per_lap=fuel_per_lap,
            max_laps=max_laps,
        )
        return (
            {"Medium": _build_stint_projections(constraint, W)},
            {"Medium": constraint},
        )

    def test_plan_never_overruns_by_more_than_a_lap(self):
        # The estimator sizes its lap budget from the stop count the plan actually
        # takes, so a 1800 s race cannot come back at 1896.9 s.
        projections, constraints = self._projections(max_laps=30)
        strategy = _estimate_strategy_time_based(
            total_time_seconds=1800.0,
            stint_projections=projections,
            constraints=constraints,
            fuel_penalty_per_liter=W,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        overrun = strategy.total_time_seconds - 1800.0
        self.assertGreaterEqual(overrun, 0.0)
        self.assertLess(overrun, strategy.stints[-1].avg_lap_time_seconds)

    def test_a_stop_costs_the_laps_it_costs(self):
        # A fuel window too short to reach the flag forces stops, and each one
        # must come out of the lap count.
        forced, forced_constraints = self._projections(max_laps=6)
        free, free_constraints = self._projections(max_laps=30)
        kwargs = dict(
            total_time_seconds=1800.0,
            fuel_penalty_per_liter=W,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        stopping = _estimate_strategy_time_based(
            stint_projections=forced, constraints=forced_constraints, **kwargs
        )
        clean = _estimate_strategy_time_based(
            stint_projections=free, constraints=free_constraints, **kwargs
        )
        self.assertGreater(stopping.pit_stops, 0)
        self.assertEqual(clean.pit_stops, 0)
        self.assertLess(stopping.total_laps, clean.total_laps)

    def test_last_lap_is_the_one_that_reaches_the_flag(self):
        # Dropping the final lap must leave the plan short of the flag: that is
        # what makes the lap count earned rather than claimed.
        projections, constraints = self._projections(max_laps=30)
        strategy = _estimate_strategy_time_based(
            total_time_seconds=1800.0,
            stint_projections=projections,
            constraints=constraints,
            fuel_penalty_per_liter=W,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        last = strategy.stints[-1]
        self.assertLess(
            strategy.total_time_seconds - last.avg_lap_time_seconds, 1800.0
        )

    def test_race_shorter_than_one_lap_yields_one_lap(self):
        projections, constraints = self._projections(max_laps=10)
        strategy = _estimate_strategy_time_based(
            total_time_seconds=30.0,
            stint_projections=projections,
            constraints=constraints,
            fuel_penalty_per_liter=W,
            fuel_saving_factor=0.0,
            lap_time_increase_factor=0.0,
            tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        )
        self.assertEqual(strategy.total_laps, 1)
        self.assertEqual(strategy.pit_stops, 0)


if __name__ == "__main__":
    unittest.main()
