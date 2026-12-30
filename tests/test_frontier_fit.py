# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import math
import unittest

import numpy as np

from coaching.frontier_fit import (
    MIN_LAPS_FOR_FIT,
    CleanLaps,
    exponential_recency_weights,
    extract_clean_laps,
    fit_compound_frontier,
    fit_frontier,
)
from coaching.strategy_config import DEFAULT_STRATEGY_PARAMETERS

W = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER


def _record(
    compound: str,
    tyre_age: float,
    lap_time: float,
    fuel_onboard: float,
    *,
    record_id: int,
    is_valid: bool = True,
    start_in_pit: bool = False,
    end_in_pit: bool = False,
) -> dict:
    return {
        "id": record_id,
        "tyre_compound": compound,
        "tyre_age_laps": tyre_age,
        "lap_time_seconds": lap_time,
        "is_valid": is_valid,
        "start_in_pit": start_in_pit,
        "end_in_pit": end_in_pit,
        "start_frame": {"fuel_liters": fuel_onboard},
        "end_frame": {"fuel_liters": fuel_onboard},
    }


def _synthesize_clean(
    *,
    tau0: float,
    k: float,
    sigma_u: float,
    sigma_v: float,
    n_laps: int,
    seed: int,
    learning_amplitude: float = 0.0,
    learning_half_life: float = 8.0,
    stint_length: int = 9999,
) -> CleanLaps:
    """Build CleanLaps from a known frontier plus half-normal driver loss + noise.

    tyre age resets every `stint_length` laps; an optional learning offset (decaying
    with session order) makes early laps systematically slow.
    """
    rng = np.random.default_rng(seed)
    ages = []
    times = []
    for i in range(n_laps):
        age = float(i % stint_length)
        u = abs(rng.normal(0.0, sigma_u))          # one-sided driver loss
        v = rng.normal(0.0, sigma_v)               # symmetric noise
        learning = learning_amplitude * (0.5 ** (i / learning_half_life))
        times.append(tau0 + k * age + learning + u + v)
        ages.append(age)
    return CleanLaps(
        compound="Soft",
        tyre_ages=np.array(ages, dtype=float),
        fuel_corrected_times=np.array(times, dtype=float),
        recency_rank=np.arange(n_laps, dtype=float),
    )


class TestExtractCleanLaps(unittest.TestCase):
    def test_filters_and_fuel_corrects(self):
        records = [
            _record("Soft", 1.0, 90.0, 80.0, record_id=1),
            _record("Soft", 2.0, 90.0, 0.0, record_id=2),               # no fuel -> no correction
            _record("Medium", 1.0, 95.0, 50.0, record_id=3),            # wrong compound
            _record("Soft", 3.0, 90.0, 50.0, record_id=4, is_valid=False),   # invalid
            _record("Soft", 4.0, 90.0, 50.0, record_id=5, start_in_pit=True),  # pit lap
        ]
        clean = extract_clean_laps(records, "Soft")
        # Only records 1 and 2 survive.
        self.assertEqual(clean.tyre_ages.tolist(), [1.0, 2.0])
        # Record 2 has zero fuel -> corrected time equals raw lap time.
        self.assertAlmostEqual(clean.fuel_corrected_times[1], 90.0, places=6)
        # Record 1 corrected = 90 / (1 + w*80) < 90.
        self.assertAlmostEqual(clean.fuel_corrected_times[0], 90.0 / (1.0 + W * 80.0), places=6)
        self.assertLess(clean.fuel_corrected_times[0], 90.0)

    def test_skips_laps_without_fuel_data(self):
        records = [
            _record("Soft", 1.0, 90.0, 50.0, record_id=1),
            {  # no frames at all
                "id": 2, "tyre_compound": "Soft", "tyre_age_laps": 2.0,
                "lap_time_seconds": 90.0, "is_valid": True,
                "start_in_pit": False, "end_in_pit": False,
            },
            {  # frames present but fuel missing
                "id": 3, "tyre_compound": "Soft", "tyre_age_laps": 3.0,
                "lap_time_seconds": 90.0, "is_valid": True,
                "start_in_pit": False, "end_in_pit": False,
                "start_frame": {"fuel_liters": None}, "end_frame": {"fuel_liters": None},
            },
        ]
        clean = extract_clean_laps(records, "Soft")
        self.assertEqual(clean.tyre_ages.tolist(), [1.0])

    def test_orders_by_record_id(self):
        records = [
            _record("Soft", 5.0, 90.0, 10.0, record_id=30),
            _record("Soft", 1.0, 90.0, 10.0, record_id=10),
            _record("Soft", 3.0, 90.0, 10.0, record_id=20),
        ]
        clean = extract_clean_laps(records, "Soft")
        self.assertEqual(clean.tyre_ages.tolist(), [1.0, 3.0, 5.0])


class TestRecencyWeights(unittest.TestCase):
    def test_uniform_when_no_half_life(self):
        w = exponential_recency_weights(5, half_life_laps=None)
        self.assertTrue(np.allclose(w, 1.0))

    def test_newest_weighted_highest(self):
        w = exponential_recency_weights(5, half_life_laps=2.0)
        self.assertAlmostEqual(w[-1], 1.0)               # most recent
        self.assertAlmostEqual(w[-3], 0.5)               # one half-life back
        self.assertTrue(np.all(np.diff(w) > 0))          # monotonic increasing


class TestFitFrontier(unittest.TestCase):
    def test_recovers_known_parameters(self):
        tau0, k = 88.5, 0.12
        clean = _synthesize_clean(
            tau0=tau0, k=k, sigma_u=0.30, sigma_v=0.12, n_laps=80, seed=7, stint_length=12
        )
        fit = fit_frontier(clean, n_bootstrap=400, seed=1)

        # Point estimates land near the true ceiling.
        self.assertAlmostEqual(fit.base_lap_time_seconds, tau0, delta=0.4)
        self.assertAlmostEqual(fit.degradation_per_lap_seconds, k, delta=0.03)
        # The CIs cover the true values (calibration).
        self.assertLessEqual(fit.base_ci[0], tau0)
        self.assertGreaterEqual(fit.base_ci[1], tau0)
        self.assertLessEqual(fit.degradation_ci[0], k)
        self.assertGreaterEqual(fit.degradation_ci[1], k)
        # A one-sided driver loss was detected.
        self.assertGreater(fit.driver_loss_sigma, 0.0)

    def test_ci_widens_with_fewer_laps(self):
        params = dict(tau0=90.0, k=0.10, sigma_u=0.30, sigma_v=0.12, stint_length=10)
        many = fit_frontier(
            _synthesize_clean(n_laps=60, seed=3, **params), n_bootstrap=400, seed=1
        )
        few = fit_frontier(
            _synthesize_clean(n_laps=8, seed=3, **params), n_bootstrap=400, seed=1
        )
        self.assertGreater(few.base_ci_halfwidth, many.base_ci_halfwidth)
        self.assertGreater(few.degradation_ci_halfwidth, many.degradation_ci_halfwidth)

    def test_sparse_data_reports_low_confidence(self):
        clean = _synthesize_clean(
            tau0=90.0, k=0.10, sigma_u=0.30, sigma_v=0.20, n_laps=5, seed=2, stint_length=5
        )
        fit = fit_frontier(clean, n_bootstrap=400, seed=1)
        # Five noisy laps cannot pin the base pace tightly.
        self.assertGreater(fit.base_ci_halfwidth, 0.25)

    def test_too_few_laps_raises(self):
        clean = _synthesize_clean(
            tau0=90.0, k=0.10, sigma_u=0.2, sigma_v=0.1,
            n_laps=MIN_LAPS_FOR_FIT - 1, seed=2, stint_length=5,
        )
        with self.assertRaises(ValueError):
            fit_frontier(clean, n_bootstrap=100, seed=1)

    def test_single_age_raises(self):
        clean = CleanLaps(
            compound="Soft",
            tyre_ages=np.array([3.0, 3.0, 3.0, 3.0, 3.0]),
            fuel_corrected_times=np.array([90.0, 90.1, 90.2, 89.9, 90.0]),
            recency_rank=np.arange(5, dtype=float),
        )
        with self.assertRaises(ValueError):
            fit_frontier(clean, n_bootstrap=100, seed=1)

    def test_tolerates_slow_outliers(self):
        tau0, k = 89.0, 0.10
        clean = _synthesize_clean(
            tau0=tau0, k=k, sigma_u=0.25, sigma_v=0.12, n_laps=60, seed=5, stint_length=12
        )
        # Inject three spins (+5s) into the data.
        times = clean.fuel_corrected_times.copy()
        for idx in (10, 25, 40):
            times[idx] += 5.0
        spun = CleanLaps(
            compound="Soft",
            tyre_ages=clean.tyre_ages,
            fuel_corrected_times=times,
            recency_rank=clean.recency_rank,
        )

        trimmed = fit_frontier(spun, n_bootstrap=300, slow_trim_mads=4.0, seed=1)
        untrimmed = fit_frontier(spun, n_bootstrap=300, slow_trim_mads=None, seed=1)

        # Trimming removes the spins and keeps the ceiling near truth.
        self.assertLess(trimmed.n_laps, spun.tyre_ages.size)
        self.assertAlmostEqual(trimmed.base_lap_time_seconds, tau0, delta=0.5)
        # And it is at least as accurate as not trimming.
        self.assertLessEqual(
            abs(trimmed.base_lap_time_seconds - tau0),
            abs(untrimmed.base_lap_time_seconds - tau0) + 1e-9,
        )

    def test_recency_weighting_tracks_improving_driver(self):
        # Driver starts 1.5s off and converges to the true ceiling over the session.
        tau0, k = 90.0, 0.10
        clean = _synthesize_clean(
            tau0=tau0, k=k, sigma_u=0.20, sigma_v=0.10, n_laps=30, seed=11,
            learning_amplitude=1.5, learning_half_life=6.0, stint_length=10,
        )
        n = clean.tyre_ages.size
        uniform = fit_frontier(
            clean, weights=exponential_recency_weights(n, half_life_laps=None),
            n_bootstrap=300, seed=1,
        )
        recent = fit_frontier(
            clean, weights=exponential_recency_weights(n, half_life_laps=5.0),
            n_bootstrap=300, seed=1,
        )
        # Recency weighting discounts the slow early laps, landing closer to the
        # driver's current ceiling than the uniform fit.
        self.assertLess(
            abs(recent.base_lap_time_seconds - tau0),
            abs(uniform.base_lap_time_seconds - tau0),
        )


class TestFitCompoundFrontier(unittest.TestCase):
    def test_end_to_end_from_records(self):
        tau0, k = 91.0, 0.08
        rng = np.random.default_rng(4)
        records = []
        for i in range(40):
            age = float(i % 10)
            fuel = 80.0 - age * 2.0
            corrected = tau0 + k * age + abs(rng.normal(0, 0.25)) + rng.normal(0, 0.1)
            raw = corrected * (1.0 + W * fuel)
            records.append(_record("Soft", age, raw, fuel, record_id=i))

        fit = fit_compound_frontier(records, "Soft", n_bootstrap=300, seed=1)
        self.assertAlmostEqual(fit.base_lap_time_seconds, tau0, delta=0.5)
        self.assertAlmostEqual(fit.degradation_per_lap_seconds, k, delta=0.03)
        self.assertEqual(fit.compound, "Soft")


if __name__ == "__main__":
    unittest.main()
