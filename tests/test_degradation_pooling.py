# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the pooled tyre-degradation estimator.

Synthetic data comes from the true model lap_time = B_s + k * g_true(km) + eps
with a LINEAR true shape g_true(km) = rate * km, so the true effective
seconds-per-lap slope at a track is k * rate * L_km for any age window. The
estimator only identifies the PRODUCT k * g (scales trade off), so every
recovery assertion compares linearized per-lap slopes, never k alone —
except where the shape is a DEFAULT_SHAPES prior whose rate matches the
synthesis rate, which pins k's scale.

Plain unittest throughout (no hypothesis: the bootstrap-heavy tests would
blow its 200 ms deadline) and small n_bootstrap to keep the suite quick.
"""
import unittest
from typing import List, Optional, Sequence

import numpy as np

from coaching.degradation_pooling import (
    DEFAULT_CROSS_TRACK_VARIANCE,
    DEFAULT_SHAPE_RATES_PER_KM,
    DEFAULT_SHAPES,
    BlendedSeverity,
    GlobalShape,
    PooledLaps,
    SeverityFit,
    _severity_slope,
    blend_severity,
    clean_pooled_laps,
    cross_track_prior_variance,
    fit_global_shape,
    fit_track_severity,
    linearized_slope,
)
from coaching.strategy_config import DEFAULT_STRATEGY_PARAMETERS

W = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER


def _sample(
    *,
    session_id: str,
    stint_index: int,
    tyre_age_laps: float,
    lap_time_seconds: float,
    fuel_start_liters,
    fuel_end_liters,
    recorded_at: float,
    track_length_m: float = 5000.0,
    compound_class: str = "medium",
    circuit: str = "trackA",
    is_valid: bool = True,
    start_in_pit: bool = False,
    end_in_pit: bool = False,
    tire_multiplier=None,
    provenance: str = "live",
) -> dict:
    """A full lap_samples row per the input contract."""
    return {
        "session_id": session_id,
        "stint_index": stint_index,
        "circuit": circuit,
        "layout": "gp",
        "track_length_m": track_length_m,
        "car_class": "gt3",
        "compound_class": compound_class,
        "compound_raw": compound_class.capitalize(),
        "wetness": 0,
        "temperature": 25,
        "tyre_age_laps": tyre_age_laps,
        "lap_time_seconds": lap_time_seconds,
        "fuel_start_liters": fuel_start_liters,
        "fuel_end_liters": fuel_end_liters,
        "is_valid": is_valid,
        "start_in_pit": start_in_pit,
        "end_in_pit": end_in_pit,
        "tire_multiplier": tire_multiplier,
        "recorded_at": recorded_at,
        "provenance": provenance,
    }


def _synth_track_samples(
    *,
    k_track: float,
    rate_per_km: float,
    stint_lengths: Sequence[int],
    track_length_m: float = 5000.0,
    base_time: float = 90.0,
    sigma_v: float = 0.08,
    learning_amplitude: float = 0.0,
    learning_half_life: float = 8.0,
    stint_offset_sigma: float = 0.0,
    stint_slope_jitter: float = 0.0,
    seed: int = 0,
    session_id: str = "sess",
    circuit: str = "trackA",
    compound_class: str = "medium",
    recorded_at_start: float = 0.0,
) -> List[dict]:
    """Multi-stint samples from a known (k, linear shape), mirroring
    test_frontier_fit._synthesize_clean: a decaying learning offset over the
    SESSION (global lap index) plus optional per-stint form offsets and
    per-stint slope jitter (tyre-set variation)."""
    rng = np.random.default_rng(seed)
    l_km = track_length_m / 1000.0
    samples: List[dict] = []
    global_i = 0
    for stint_index, n_laps in enumerate(stint_lengths):
        offset = rng.normal(0.0, stint_offset_sigma) if stint_offset_sigma > 0 else 0.0
        k_s = k_track * (1.0 + rng.normal(0.0, stint_slope_jitter)) if stint_slope_jitter > 0 else k_track
        fuel = 60.0
        for lap in range(n_laps):
            age = float(lap)
            km = age * l_km
            learning = learning_amplitude * 0.5 ** (global_i / learning_half_life)
            corrected = (
                base_time + offset + learning
                + k_s * rate_per_km * km
                + rng.normal(0.0, sigma_v)
            )
            fuel_start = fuel
            fuel_end = fuel - 2.0
            mean_fuel = 0.5 * (fuel_start + fuel_end)
            raw = corrected * (1.0 + W * mean_fuel)
            samples.append(_sample(
                session_id=session_id,
                stint_index=stint_index,
                tyre_age_laps=age,
                lap_time_seconds=raw,
                fuel_start_liters=fuel_start,
                fuel_end_liters=fuel_end,
                recorded_at=recorded_at_start + global_i,
                track_length_m=track_length_m,
                compound_class=compound_class,
                circuit=circuit,
            ))
            fuel = fuel_end
            global_i += 1
    return samples


def _synth_saturating_samples(
    *,
    rate_per_km: float,
    plateau_km: float,
    stint_lengths: Sequence[int],
    track_length_m: float = 5000.0,
    base_time: float = 90.0,
    sigma_v: float = 0.05,
    stint_offset_sigma: float = 0.3,
    seed: int = 0,
) -> List[dict]:
    """Samples from a true shape that rises then genuinely plateaus.

    With the plateau well inside the observed km range, the monotone fit
    legitimately produces a flat terminal segment; that flat segment must not
    escape past the last knot as a claim that tyres stop wearing forever.
    """
    rng = np.random.default_rng(seed)
    l_km = track_length_m / 1000.0
    samples: List[dict] = []
    global_i = 0
    for stint_index, n_laps in enumerate(stint_lengths):
        offset = rng.normal(0.0, stint_offset_sigma) if stint_offset_sigma > 0 else 0.0
        for lap in range(n_laps):
            km = lap * l_km
            corrected = (
                base_time + offset
                + rate_per_km * min(km, plateau_km)
                + rng.normal(0.0, sigma_v)
            )
            raw = corrected * (1.0 + W * 49.0)
            samples.append(_sample(
                session_id="sess",
                stint_index=stint_index,
                tyre_age_laps=float(lap),
                lap_time_seconds=raw,
                fuel_start_liters=50.0,
                fuel_end_liters=48.0,
                recorded_at=float(global_i),
                track_length_m=track_length_m,
            ))
            global_i += 1
    return samples


def _mean_rate_per_km(shape: GlobalShape) -> float:
    """The shape's average wear rate over its own fitted support."""
    return float(
        (shape.knots_delta[-1] - shape.knots_delta[0])
        / (shape.knots_km[-1] - shape.knots_km[0])
    )


def _naive_slope_per_lap(pooled: PooledLaps, *, track_length_m: float) -> float:
    """The deliberately WRONG estimator: one OLS line through all laps with no
    stint intercepts, which confounds driver learning/form with tyre wear."""
    slope_per_km = float(np.polyfit(pooled.tyre_km, pooled.corrected_times, 1)[0])
    return slope_per_km * (track_length_m / 1000.0)


def _pooled_slope_per_lap(
    pooled: PooledLaps,
    shape: GlobalShape,
    severity_k: float,
    *,
    track_length_m: float,
    age_window,
) -> float:
    """Per-lap secant slope implied by (shape, k) — the identified product."""
    l_km = track_length_m / 1000.0
    lo, hi = age_window
    return severity_k * (float(shape.g(hi * l_km)) - float(shape.g(lo * l_km))) / (hi - lo)


class TestCleanPooledLaps(unittest.TestCase):
    def test_filters_fuel_corrects_and_codes_stints(self):
        samples = [
            _sample(session_id="a", stint_index=0, tyre_age_laps=0.0,
                    lap_time_seconds=90.0, fuel_start_liters=61.0, fuel_end_liters=59.0,
                    recorded_at=1.0),
            _sample(session_id="a", stint_index=0, tyre_age_laps=1.0,
                    lap_time_seconds=90.0, fuel_start_liters=0.0, fuel_end_liters=0.0,
                    recorded_at=2.0),                                    # zero fuel -> no correction
            _sample(session_id="a", stint_index=1, tyre_age_laps=0.0,
                    lap_time_seconds=90.0, fuel_start_liters=60.0, fuel_end_liters=58.0,
                    recorded_at=3.0),                                    # second stint
            _sample(session_id="b", stint_index=0, tyre_age_laps=0.0,
                    lap_time_seconds=90.0, fuel_start_liters=60.0, fuel_end_liters=58.0,
                    recorded_at=4.0),                                    # third stint (other session)
            _sample(session_id="a", stint_index=0, tyre_age_laps=2.0,
                    lap_time_seconds=90.0, fuel_start_liters=60.0, fuel_end_liters=58.0,
                    recorded_at=5.0, compound_class="soft"),             # wrong compound
            _sample(session_id="a", stint_index=0, tyre_age_laps=3.0,
                    lap_time_seconds=90.0, fuel_start_liters=60.0, fuel_end_liters=58.0,
                    recorded_at=6.0, is_valid=False),                    # invalid
            _sample(session_id="a", stint_index=0, tyre_age_laps=4.0,
                    lap_time_seconds=90.0, fuel_start_liters=60.0, fuel_end_liters=58.0,
                    recorded_at=7.0, start_in_pit=True),                 # pit-out lap
            _sample(session_id="a", stint_index=0, tyre_age_laps=5.0,
                    lap_time_seconds=90.0, fuel_start_liters=None, fuel_end_liters=58.0,
                    recorded_at=8.0),                                    # no fuel -> skipped
        ]
        pooled = clean_pooled_laps(samples, compound_class="medium")
        self.assertEqual(pooled.n_laps, 4)
        self.assertEqual(pooled.stints, 3)
        self.assertEqual(pooled.stint_ids.tolist(), [0, 0, 1, 2])
        # Fuel correction: identical multiplicative form t / (1 + w * mean_fuel).
        self.assertAlmostEqual(
            pooled.corrected_times[0], 90.0 / (1.0 + W * 60.0), places=9
        )
        # Zero fuel -> corrected equals raw.
        self.assertAlmostEqual(pooled.corrected_times[1], 90.0, places=9)

    def test_tyre_km_uses_track_length_and_multiplier(self):
        samples = [
            _sample(session_id="a", stint_index=0, tyre_age_laps=3.0,
                    lap_time_seconds=90.0, fuel_start_liters=50.0, fuel_end_liters=48.0,
                    recorded_at=1.0, track_length_m=4000.0),
            _sample(session_id="a", stint_index=0, tyre_age_laps=3.0,
                    lap_time_seconds=90.0, fuel_start_liters=50.0, fuel_end_liters=48.0,
                    recorded_at=2.0, track_length_m=4000.0, tire_multiplier=2.0),
        ]
        pooled = clean_pooled_laps(samples, compound_class="medium")
        self.assertAlmostEqual(pooled.tyre_km[0], 3.0 * 4.0, places=9)       # None -> x1.0
        self.assertAlmostEqual(pooled.tyre_km[1], 3.0 * 4.0 * 2.0, places=9)


class TestLearningConfoundImmunity(unittest.TestCase):
    """Per-stint intercepts make the degradation slope immune to a driver
    improving across the session, where a naive no-intercept fit is biased."""

    def test_pooled_beats_naive_under_learning(self):
        k_true, rate = 1.2, 0.020
        track_length_m = 5000.0
        true_slope = k_true * rate * (track_length_m / 1000.0)  # 0.12 s/lap
        # Realistic session: short exploratory stints early (driver slow,
        # improving fast), long runs late (driver near ceiling). The naive fit
        # sees high tyre ages only in the late FAST stints, so learning bleeds
        # straight into its slope; demeaning removes the stint levels.
        samples = _synth_track_samples(
            k_track=k_true, rate_per_km=rate, track_length_m=track_length_m,
            stint_lengths=[6, 8, 10, 14, 16, 18],
            learning_amplitude=2.5, learning_half_life=8.0,
            stint_offset_sigma=0.15, sigma_v=0.08, seed=7,
            compound_class="soft",
        )
        pooled = clean_pooled_laps(samples, compound_class="soft")
        shape = fit_global_shape(pooled)
        self.assertIsNotNone(shape)
        severity = fit_track_severity(pooled, shape, n_bootstrap=100, seed=0)
        self.assertIsNotNone(severity)

        pooled_slope = _pooled_slope_per_lap(
            pooled, shape, severity.k,
            track_length_m=track_length_m, age_window=(0.0, 10.0),
        )
        naive_slope = _naive_slope_per_lap(pooled, track_length_m=track_length_m)

        pooled_err = abs(pooled_slope - true_slope)
        naive_err = abs(naive_slope - true_slope)
        # Recovers truth within tolerance...
        self.assertLess(pooled_err, 0.04)
        # ...and the naive no-demeaning fit on the SAME data is measurably worse.
        self.assertLess(pooled_err, naive_err)


class TestShrinkageLimits(unittest.TestCase):
    def test_no_data_returns_prior_exactly(self):
        blended = blend_severity(None, prior_mean=1.0, prior_variance=0.25)
        self.assertEqual(blended.k_hat, 1.0)
        self.assertEqual(blended.variance, 0.25)
        self.assertEqual(blended.local_weight, 0.0)

    def test_two_sparse_stints_lean_on_prior(self):
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=0.012, stint_lengths=[5, 5],
            sigma_v=0.20, seed=3,
        )
        pooled = clean_pooled_laps(samples, compound_class="medium")
        severity = fit_track_severity(
            pooled, DEFAULT_SHAPES["medium"], n_bootstrap=200, seed=0
        )
        blended = blend_severity(
            severity, prior_mean=1.0, prior_variance=DEFAULT_CROSS_TRACK_VARIANCE
        )
        # Two noisy 5-lap stints cannot out-precision the prior.
        self.assertLess(blended.local_weight, 0.5)

    def test_rich_data_overrides_a_wrong_prior(self):
        k_true = 1.4
        samples = _synth_track_samples(
            k_track=k_true, rate_per_km=0.012, stint_lengths=[12] * 20,
            sigma_v=0.10, stint_offset_sigma=0.2, seed=5,
        )
        pooled = clean_pooled_laps(samples, compound_class="medium")
        # The default medium shape has the same 0.012 s/km rate as the
        # synthesis, so k is on the truth's scale and directly comparable.
        severity = fit_track_severity(
            pooled, DEFAULT_SHAPES["medium"], n_bootstrap=200, seed=0
        )
        self.assertIsNotNone(severity)
        # Prior wrong by 2x: abundant local data must shrug it off.
        blended = blend_severity(
            severity, prior_mean=2.0 * k_true, prior_variance=DEFAULT_CROSS_TRACK_VARIANCE
        )
        self.assertGreater(blended.local_weight, 0.9)
        self.assertAlmostEqual(blended.k_hat, k_true, delta=0.2)


class TestCrossTrackTransfer(unittest.TestCase):
    def test_sparse_track_borrows_shape_and_beats_naive(self):
        rate = 0.012
        # Track A: rich, uniform stints -> a clean pooled shape.
        samples_a = _synth_track_samples(
            k_track=1.0, rate_per_km=rate, stint_lengths=[12] * 12,
            track_length_m=5000.0, sigma_v=0.10, stint_offset_sigma=0.2,
            seed=11, circuit="trackA", session_id="a",
        )
        pooled_a = clean_pooled_laps(samples_a, compound_class="medium")
        shape_a = fit_global_shape(pooled_a)
        self.assertIsNotNone(shape_a)

        # Track B: two short stints with different driver form and different
        # lengths, higher true severity. The classic thin-data trap.
        k_b, track_length_b = 1.5, 4000.0
        true_slope_b = k_b * rate * (track_length_b / 1000.0)  # 0.072 s/lap
        samples_b = (
            _synth_track_samples(
                k_track=k_b, rate_per_km=rate, stint_lengths=[6],
                track_length_m=track_length_b, base_time=90.7, sigma_v=0.12,
                seed=13, circuit="trackB", session_id="b1",
            )
            + _synth_track_samples(
                k_track=k_b, rate_per_km=rate, stint_lengths=[10],
                track_length_m=track_length_b, base_time=89.9, sigma_v=0.12,
                seed=14, circuit="trackB", session_id="b2",
                recorded_at_start=100.0,
            )
        )
        pooled_b = clean_pooled_laps(samples_b, compound_class="medium")
        severity_b = fit_track_severity(pooled_b, shape_a, n_bootstrap=150, seed=0)
        blended = blend_severity(
            severity_b, prior_mean=1.0, prior_variance=DEFAULT_CROSS_TRACK_VARIANCE
        )
        lin = linearized_slope(
            shape_a, blended, track_length_m=track_length_b, age_window=(0.0, 9.0)
        )

        naive_slope = _naive_slope_per_lap(pooled_b, track_length_m=track_length_b)
        blended_err = abs(lin.slope - true_slope_b)
        naive_err = abs(naive_slope - true_slope_b)
        # The transferred-shape blend is strategy-usable where B-only naive is not.
        self.assertGreater(lin.slope, 0.0)
        self.assertLess(blended_err, naive_err)
        self.assertFalse(lin.from_default_shape)


class TestClusterBootstrap(unittest.TestCase):
    def test_stint_resampling_variance_exceeds_iid(self):
        # Strong per-stint structure: form offsets AND per-stint slope jitter
        # (tyre-set variation). Cluster resampling must see the between-stint
        # slope spread; iid lap resampling averages it away and understates.
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=0.012, stint_lengths=[8] * 6,
            sigma_v=0.10, stint_offset_sigma=1.0, stint_slope_jitter=0.35,
            seed=17,
        )
        pooled = clean_pooled_laps(samples, compound_class="medium")
        shape = DEFAULT_SHAPES["medium"]
        severity = fit_track_severity(pooled, shape, n_bootstrap=200, seed=0)
        self.assertIsNotNone(severity)
        cluster_variance = severity.variance

        # The understatement bug this guards against: iid LAP resampling of
        # the same estimator on the same data.
        gk = np.asarray(shape.g(pooled.tyre_km), dtype=float)
        rng = np.random.default_rng(0)
        n = pooled.n_laps
        ks = []
        for _ in range(200):
            idx = rng.integers(0, n, size=n)
            k = _severity_slope(
                pooled.corrected_times[idx], gk[idx], pooled.stint_ids[idx]
            )
            if k is not None:
                ks.append(k)
        iid_variance = float(np.var(np.array(ks), ddof=1))

        self.assertGreater(cluster_variance, iid_variance)


class TestDeterminism(unittest.TestCase):
    def test_same_inputs_identical_outputs(self):
        samples = _synth_track_samples(
            k_track=1.1, rate_per_km=0.012, stint_lengths=[10, 10, 10, 10],
            sigma_v=0.10, stint_offset_sigma=0.3, seed=23,
        )

        def run():
            pooled = clean_pooled_laps(samples, compound_class="medium")
            shape = fit_global_shape(pooled)
            severity = fit_track_severity(pooled, shape, n_bootstrap=100, seed=0)
            blended = blend_severity(severity, prior_mean=1.0, prior_variance=0.25)
            lin = linearized_slope(
                shape, blended, track_length_m=5000.0, age_window=(0.0, 9.0)
            )
            return pooled, shape, severity, blended, lin

        p1, sh1, sev1, b1, l1 = run()
        p2, sh2, sev2, b2, l2 = run()
        self.assertTrue(np.array_equal(p1.tyre_km, p2.tyre_km))
        self.assertTrue(np.array_equal(p1.corrected_times, p2.corrected_times))
        self.assertTrue(np.array_equal(p1.stint_ids, p2.stint_ids))
        self.assertTrue(np.array_equal(sh1.knots_km, sh2.knots_km))
        self.assertTrue(np.array_equal(sh1.knots_delta, sh2.knots_delta))
        self.assertEqual(sev1.k, sev2.k)
        self.assertEqual(sev1.variance, sev2.variance)
        self.assertEqual(b1.k_hat, b2.k_hat)
        self.assertEqual(b1.ci_low, b2.ci_low)
        self.assertEqual(b1.ci_high, b2.ci_high)
        self.assertEqual(l1.slope, l2.slope)
        self.assertEqual(l1.slope_low, l2.slope_low)
        self.assertEqual(l1.slope_high, l2.slope_high)


class TestColdStart(unittest.TestCase):
    def test_default_shapes_sanity(self):
        for name in ("soft", "medium", "hard", "dry", "inter", "wet"):
            shape = DEFAULT_SHAPES[name]
            self.assertTrue(shape.is_default)
            self.assertGreater(shape.g(1.0), 0.0)
            self.assertGreater(shape.slope_per_km_at(5.0), 0.0)
        # Wear-rate ordering: softer compounds degrade faster.
        self.assertGreater(DEFAULT_SHAPES["soft"].g(1.0), DEFAULT_SHAPES["medium"].g(1.0))
        self.assertGreater(DEFAULT_SHAPES["medium"].g(1.0), DEFAULT_SHAPES["hard"].g(1.0))
        self.assertGreater(DEFAULT_SHAPES["wet"].g(1.0), DEFAULT_SHAPES["inter"].g(1.0))

    def test_blend_with_no_data_yields_usable_default_strategy(self):
        prior_variance = cross_track_prior_variance([])
        self.assertEqual(prior_variance, DEFAULT_CROSS_TRACK_VARIANCE)
        blended = blend_severity(None, prior_variance=prior_variance)
        self.assertEqual(blended.k_hat, 1.0)
        self.assertEqual(blended.local_weight, 0.0)
        lin = linearized_slope(
            DEFAULT_SHAPES["medium"], blended,
            track_length_m=5000.0, age_window=(0.0, 10.0),
        )
        # Prior severity 1.0 on the linear medium default: 0.012 s/km * 5 km.
        self.assertAlmostEqual(lin.slope, 0.012 * 5.0, places=9)
        self.assertTrue(lin.from_default_shape)
        self.assertEqual(lin.local_weight, 0.0)
        # The wide prior CI brackets the point slope.
        self.assertLess(lin.slope_low, lin.slope)
        self.assertGreater(lin.slope_high, lin.slope)


class TestShapeUnbiasedUnderHeterogeneousStints(unittest.TestCase):
    """Binning per-stint-demeaned times against raw tyre-km is a biased
    estimator of g when stint lengths differ: each bin subtracts the mean of
    only its contributing stints, producing level jumps and an understated
    total rise, even with zero noise. The two-way backfit must recover the
    truth exactly there."""

    def test_mixed_stint_lengths_recover_linear_shape_without_plateau(self):
        rate = 0.02
        # Mostly short practice runs plus two race stints — the realistic mix
        # that exposes the bias — with NO noise: any error is estimator bias by
        # definition.
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=rate, stint_lengths=[10] * 6 + [30] * 2,
            sigma_v=0.0, seed=0,
        )
        pooled = clean_pooled_laps(samples, compound_class="medium")
        shape = fit_global_shape(pooled)
        self.assertIsNotNone(shape)
        self.assertFalse(shape.is_default)
        # Knot deltas must match the true linear g at the knot positions up
        # to the (normalised-away) constant.
        expected = rate * shape.knots_km
        expected = expected - expected[0]
        np.testing.assert_allclose(shape.knots_delta, expected, atol=1e-6)
        # Strictly increasing: no fake plateau claiming the tyre stops wearing.
        self.assertTrue(np.all(np.diff(shape.knots_delta) > 0.0))
        # Projected rise over the 30-lap window.
        rise = float(shape.g(150.0)) - float(shape.g(0.0))
        self.assertAlmostEqual(rise, rate * 150.0, delta=0.01)


class TestExtrapolationBeyondSupport(unittest.TestCase):
    """A flat terminal segment must not extrapolate flat.

    ``linearized_slope`` reads ``g(H * L_km)`` at a horizon well past the last
    knot; a flat tail would make ``g`` return the same constant for every
    circuit and switch off the per-kilometre premise of the model.
    """

    # The measured circuits, shortest first (km).
    TRACK_LENGTHS_KM = (3.08, 3.51, 5.16, 5.38, 5.80, 6.98)

    def _flat_tailed_shape(self) -> GlobalShape:
        """A shape whose FITTED terminal segment is flat, with the evidence to
        keep it: 16 stints of low-noise laps whose true wear saturates at
        25 km, half way through the 55 km observed range. The shrinkage weight
        is ~1 here on purpose, so nothing but the extrapolation floor itself
        can be responsible for the assertions below."""
        samples = _synth_saturating_samples(
            rate_per_km=0.02, plateau_km=25.0, stint_lengths=[12] * 16,
            sigma_v=0.05, seed=0,
        )
        shape = fit_global_shape(clean_pooled_laps(samples, compound_class="medium"))
        self.assertIsNotNone(shape)
        self.assertGreater(shape.data_weight, 0.95)  # not shrinkage doing the work
        return shape

    def test_flat_terminal_segment_still_wears_beyond_the_data(self):
        shape = self._flat_tailed_shape()
        segment_slopes = np.diff(shape.knots_delta) / np.diff(shape.knots_km)
        last_km = float(shape.knots_km[-1])
        # The fit really did flatten at the end (otherwise this test proves
        # nothing) — and the tail rate is decoupled from it.
        self.assertLess(float(segment_slopes[-1]), 0.01 * shape.tail_rate_per_km)
        self.assertGreater(shape.tail_rate_per_km, 0.0)
        # Both evaluation paths extrapolate with the floored rate: g's secant
        # and slope_per_km_at's tangent (the degenerate-window path, which
        # would otherwise smuggle the flat slope back in).
        self.assertGreater(
            float(shape.g(2.0 * last_km)) - float(shape.g(last_km)), 0.0
        )
        self.assertGreater(shape.slope_per_km_at(2.0 * last_km), 0.0)
        self.assertAlmostEqual(
            shape.slope_per_km_at(2.0 * last_km), shape.tail_rate_per_km, places=12
        )
        # Inside the support the measured plateau is untouched: the floor is a
        # statement about where the data ENDS, not a rewrite of the fit.
        plateau_km = 0.5 * (float(shape.knots_km[-1]) + float(shape.knots_km[-2]))
        self.assertLess(shape.slope_per_km_at(plateau_km), 0.01 * shape.tail_rate_per_km)

    def test_per_lap_slope_is_monotone_in_track_length(self):
        shape = self._flat_tailed_shape()
        blended = blend_severity(None, prior_variance=DEFAULT_CROSS_TRACK_VARIANCE)
        # A 30-lap horizon puts every one of these circuits past the 55 km
        # support, squarely in the extrapolation region.
        slopes = [
            linearized_slope(
                shape, blended,
                track_length_m=length_km * 1000.0, age_window=(0.0, 30.0),
            ).slope
            for length_km in self.TRACK_LENGTHS_KM
        ]
        self.assertGreater(30.0 * self.TRACK_LENGTHS_KM[0], float(shape.knots_km[-1]))
        for shorter, longer in zip(slopes, slopes[1:]):
            self.assertGreater(longer, shorter)
        # Not merely monotone but roughly proportional: the whole point of a
        # per-kilometre model. 6.98 / 3.08 = 2.27x.
        self.assertAlmostEqual(
            slopes[-1] / slopes[0],
            self.TRACK_LENGTHS_KM[-1] / self.TRACK_LENGTHS_KM[0],
            delta=0.3,
        )

    def test_flat_tail_is_floored_at_evaluation_time(self):
        # The mechanism in isolation, independent of any fit: a shape whose
        # last two knots are equal carries a tail rate, and g/slope_per_km_at
        # both honour it above the last knot while leaving the interior and
        # the (correctly flat) fresh-tyre extrapolation below the first knot
        # alone.
        shape = GlobalShape(
            knots_km=np.array([0.0, 10.0, 20.0]),
            knots_delta=np.array([0.0, 0.5, 0.5]),
            n_laps=40, n_stints=4, is_default=False,
            tail_rate_per_km=0.012,
        )
        self.assertAlmostEqual(shape.g(30.0), 0.5 + 0.012 * 10.0, places=12)
        self.assertAlmostEqual(shape.slope_per_km_at(30.0), 0.012, places=12)
        self.assertAlmostEqual(shape.slope_per_km_at(15.0), 0.0, places=12)
        self.assertLess(shape.g(-5.0), 0.0)  # below the first knot: edge slope


class TestShapeShrinkage(unittest.TestCase):
    """The shape gets the same empirical-Bayes discipline as k: a shape fitted
    from a handful of laps must not reach strategy unshrunk, or a GT tyre can
    claim an implausible 2.76 s/lap and collapse the wear cap below one lap.
    """

    def test_four_lap_pool_lands_on_the_prior_rate(self):
        # One stint, four laps, an absurd fitted rate (60x the truth). With no
        # stint-to-stint contrast there is no evidence to weigh, so the shape
        # is the prior line.
        samples = _synth_track_samples(
            k_track=60.0, rate_per_km=0.012, stint_lengths=[4],
            sigma_v=0.05, seed=3,
        )
        pooled = clean_pooled_laps(samples, compound_class="medium")
        self.assertEqual(pooled.n_laps, 4)
        self.assertEqual(pooled.stints, 1)
        shape = fit_global_shape(pooled)
        self.assertIsNotNone(shape)
        self.assertEqual(shape.data_weight, 0.0)
        prior_rate = DEFAULT_SHAPE_RATES_PER_KM["medium"]
        # Well inside the plausible band (3x either way) rather than the raw
        # fit's ~60x.
        self.assertLess(_mean_rate_per_km(shape), 3.0 * prior_rate)
        self.assertGreater(_mean_rate_per_km(shape), prior_rate / 3.0)

    def test_thin_pool_slope_is_strategy_sane(self):
        # Four laps in one stint on a 3.55 km circuit, each ~2.76 s slower than
        # the last: that is what the laps say, not what a tyre does.
        length_m = 3550.0
        samples = [
            _sample(session_id="lag", stint_index=0, tyre_age_laps=float(age),
                    lap_time_seconds=(90.0 + 2.76 * age) * (1.0 + W * 49.0),
                    fuel_start_liters=50.0, fuel_end_liters=48.0,
                    recorded_at=float(age), track_length_m=length_m,
                    compound_class="hard")
            for age in range(4)
        ]
        pooled = clean_pooled_laps(samples, compound_class="hard")
        shape = fit_global_shape(pooled)
        blended = blend_severity(
            fit_track_severity(pooled, shape, n_bootstrap=100, seed=0),
            prior_variance=DEFAULT_CROSS_TRACK_VARIANCE,
        )
        lin = linearized_slope(
            shape, blended, track_length_m=length_m, age_window=(0.0, 30.0)
        )
        # A hard tyre on a 3.55 km lap belongs near 0.008 * 3.55 = 0.028 s/lap.
        self.assertLess(lin.slope, 0.1)
        self.assertLess(lin.slope_high, 0.2)
        self.assertGreater(lin.slope, 0.0)
        # from_default_shape stays honest (this is a fitted object, not the
        # shipped one) — shape_data_weight is what says "no better than a
        # cold start".
        self.assertFalse(lin.from_default_shape)
        self.assertEqual(lin.shape_data_weight, 0.0)

    def test_rich_pool_recovers_its_rate_essentially_unshrunk(self):
        # 20 stints x 15 laps at twice the medium prior rate: the prior must
        # get out of the way almost entirely.
        true_rate = 0.024
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=true_rate, stint_lengths=[15] * 20,
            sigma_v=0.08, stint_offset_sigma=0.2, seed=31,
        )
        shape = fit_global_shape(clean_pooled_laps(samples, compound_class="medium"))
        self.assertIsNotNone(shape)
        self.assertGreater(shape.data_weight, 0.99)
        self.assertAlmostEqual(_mean_rate_per_km(shape), true_rate, delta=0.0015)

    def test_weight_grows_continuously_with_evidence(self):
        # No sample-count thresholds: the ladder from prior-dominated to
        # data-dominated must be a smooth climb, not a cliff. Same noisy 5-lap
        # stints, only more of them; noise is heavy (0.6 s) so the sweep is
        # visible across the range.
        weights = []
        rates = []
        for n_stints in (2, 3, 4, 6, 8, 12, 18, 26, 40):
            samples = _synth_track_samples(
                k_track=1.0, rate_per_km=0.024, stint_lengths=[5] * n_stints,
                sigma_v=0.6, stint_offset_sigma=0.5, seed=41,
            )
            shape = fit_global_shape(clean_pooled_laps(samples, compound_class="medium"))
            self.assertIsNotNone(shape)
            weights.append(shape.data_weight)
            rates.append(_mean_rate_per_km(shape))
        for lighter, heavier in zip(weights, weights[1:]):
            self.assertGreater(heavier, lighter)      # strictly evidence-driven
            self.assertLess(heavier - lighter, 0.25)  # and no cliff anywhere
        # Thin end leans on the prior, rich end has walked to the truth.
        self.assertLess(weights[0], 0.25)
        self.assertGreater(weights[-1], 0.75)
        prior_rate = DEFAULT_SHAPE_RATES_PER_KM["medium"]
        self.assertLess(abs(rates[0] - 0.024), abs(rates[-1] - prior_rate))

    def test_shrinkage_does_not_break_monotonicity(self):
        # A partially-shrunk shape is a convex combination of two
        # nondecreasing curves, so it must stay one: nothing the blend does
        # may make g claim a tyre un-wears.
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=0.024, stint_lengths=[5] * 4,
            sigma_v=0.6, stint_offset_sigma=0.5, seed=41,
        )
        shape = fit_global_shape(clean_pooled_laps(samples, compound_class="medium"))
        self.assertIsNotNone(shape)
        self.assertGreater(shape.data_weight, 0.0)
        self.assertLess(shape.data_weight, 1.0)  # genuinely mid-blend
        self.assertTrue(np.all(np.diff(shape.knots_delta) >= 0.0))


class TestDegenerateGuards(unittest.TestCase):
    def test_empty_input_never_raises(self):
        pooled = clean_pooled_laps([], compound_class="medium")
        self.assertEqual(pooled.n_laps, 0)
        self.assertEqual(pooled.stints, 0)
        self.assertIsNone(fit_global_shape(pooled))
        self.assertIsNone(
            fit_track_severity(pooled, DEFAULT_SHAPES["medium"], n_bootstrap=50, seed=0)
        )
        blended = blend_severity(None, prior_variance=0.25)
        self.assertEqual(blended.k_hat, 1.0)

    def test_single_stint_gives_no_severity(self):
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=0.012, stint_lengths=[10], seed=1
        )
        pooled = clean_pooled_laps(samples, compound_class="medium")
        self.assertIsNone(
            fit_track_severity(pooled, DEFAULT_SHAPES["medium"], n_bootstrap=50, seed=0)
        )

    def test_zero_information_stint_does_not_count_toward_minimum(self):
        # One informative 8-lap stint plus one single-clean-lap stint (the
        # classic installation stint whose out/in laps were dropped). The
        # single lap's demeaned statistics are num=0, den=0 — zero slope
        # information — so this is statistically a SINGLE stint: every valid
        # bootstrap resample evaluates to the same ratio, variance collapses
        # to ~0, and the blend would claim ~1e12 local precision. Severity
        # must be unidentified (None) instead.
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=0.012, stint_lengths=[8], sigma_v=0.05, seed=1
        )
        samples.append(_sample(
            session_id="sess", stint_index=1, tyre_age_laps=1.0,
            lap_time_seconds=91.0, fuel_start_liters=50.0,
            fuel_end_liters=48.0, recorded_at=100.0,
        ))
        pooled = clean_pooled_laps(samples, compound_class="medium")
        self.assertEqual(pooled.stints, 2)  # the naive count
        self.assertIsNone(
            fit_track_severity(pooled, DEFAULT_SHAPES["medium"], n_bootstrap=200, seed=0)
        )

    def test_informative_stints_still_fit_alongside_zero_information_ones(self):
        # Two real stints plus a zero-information single-lap stint: the fit
        # proceeds, and n_stints reports only the informative pair (it drives
        # the practice-gate local_stints count).
        samples = _synth_track_samples(
            k_track=1.0, rate_per_km=0.012, stint_lengths=[8, 8], sigma_v=0.05, seed=2
        )
        samples.append(_sample(
            session_id="sess", stint_index=2, tyre_age_laps=1.0,
            lap_time_seconds=91.0, fuel_start_liters=50.0,
            fuel_end_liters=48.0, recorded_at=100.0,
        ))
        pooled = clean_pooled_laps(samples, compound_class="medium")
        fit = fit_track_severity(pooled, DEFAULT_SHAPES["medium"], n_bootstrap=200, seed=0)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.n_stints, 2)
        self.assertGreater(fit.variance, 1e-10)  # a real, non-collapsed variance

    def test_exclude_seeded_drops_migrated_rows(self):
        live = _sample(session_id="a", stint_index=0, tyre_age_laps=1.0,
                       lap_time_seconds=90.0, fuel_start_liters=50.0,
                       fuel_end_liters=48.0, recorded_at=1.0)
        seeded = _sample(session_id="b", stint_index=0, tyre_age_laps=2.0,
                         lap_time_seconds=91.0, fuel_start_liters=50.0,
                         fuel_end_liters=48.0, recorded_at=2.0,
                         provenance="seeded")
        both = clean_pooled_laps([live, seeded], compound_class="medium")
        self.assertEqual(both.n_laps, 2)  # default keeps seeds (shape path)
        confidence = clean_pooled_laps(
            [live, seeded], compound_class="medium", exclude_seeded=True
        )
        self.assertEqual(confidence.n_laps, 1)  # confidence paths drop them

    def test_single_age_gives_no_shape_and_no_severity(self):
        samples = [
            _sample(session_id="a", stint_index=s, tyre_age_laps=3.0,
                    lap_time_seconds=90.0 + 0.01 * i,
                    fuel_start_liters=50.0, fuel_end_liters=48.0,
                    recorded_at=float(i))
            for i, s in enumerate([0, 0, 0, 1, 1, 1, 2, 2, 2])
        ]
        pooled = clean_pooled_laps(samples, compound_class="medium")
        self.assertIsNone(fit_global_shape(pooled))
        self.assertIsNone(
            fit_track_severity(pooled, DEFAULT_SHAPES["medium"], n_bootstrap=50, seed=0)
        )

    def test_degenerate_linearization_window_uses_tangent(self):
        blended = blend_severity(None, prior_variance=0.25)
        lin = linearized_slope(
            DEFAULT_SHAPES["hard"], blended,
            track_length_m=4000.0, age_window=(5.0, 5.0),
        )
        # age_hi <= age_lo -> tangent slope_per_km_at * L_km, not a crash.
        self.assertAlmostEqual(lin.slope, 0.008 * 4.0, places=9)

    def test_cross_track_prior_variance_paths(self):
        fit = SeverityFit(k=1.0, variance=0.05, n_stints=4, n_laps=40)
        self.assertEqual(cross_track_prior_variance([]), 0.25)
        self.assertEqual(cross_track_prior_variance([fit, fit]), 0.25)
        fits = [
            SeverityFit(k=0.8, variance=0.05, n_stints=4, n_laps=40),
            SeverityFit(k=1.0, variance=0.05, n_stints=4, n_laps=40),
            SeverityFit(k=1.6, variance=0.05, n_stints=4, n_laps=40),
        ]
        # Spread around the tracks' own mean PLUS the squared offset from the
        # shrinkage mean 1.0 the blend actually pulls toward: E[(k-1)^2].
        ks = [0.8, 1.0, 1.6]
        expected = float(np.var(ks, ddof=1)) + (float(np.mean(ks)) - 1.0) ** 2
        self.assertAlmostEqual(cross_track_prior_variance(fits), expected, places=12)

    def test_prior_offset_keeps_posterior_near_observed_severities(self):
        # Default-shape scenario: the shape's per-km rate is ~2x off, so every
        # fitted track lands near k=2 in unison with tiny spread. The prior is
        # still centred at 1.0; without the offset term its variance would be
        # ~0.005 and a correct local fit (k=2.08) would blend to ~1.25 with a
        # tight CI excluding every single observed severity. With the offset
        # the prior widens to ~0.88 and the local data dominates.
        fits = [
            SeverityFit(k=1.92, variance=0.02, n_stints=4, n_laps=40),
            SeverityFit(k=1.87, variance=0.02, n_stints=4, n_laps=40),
            SeverityFit(k=2.01, variance=0.02, n_stints=4, n_laps=40),
        ]
        prior_variance = cross_track_prior_variance(fits)
        offset_sq = (float(np.mean([1.92, 1.87, 2.01])) - 1.0) ** 2
        self.assertGreaterEqual(prior_variance, offset_sq)

        local = SeverityFit(k=2.08, variance=0.016, n_stints=3, n_laps=30)
        blended = blend_severity(local, prior_variance=prior_variance)
        # The posterior stays with the data instead of confidently excluding
        # every observed track severity.
        self.assertGreater(blended.k_hat, 1.9)
        self.assertGreater(blended.ci_high, 2.08)
        self.assertGreater(blended.local_weight, 0.9)


if __name__ == "__main__":
    unittest.main()
