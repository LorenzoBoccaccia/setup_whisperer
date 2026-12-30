# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import math
import unittest
from types import SimpleNamespace

import numpy as np

from coaching.lift_model import (
    ZoneLiftResult,
    _integrate_decel,
    brake_decel_from_model,
    coast_decel_from_model,
    max_useful_lift_m,
    simulate_zone_lift,
)


def _const(value):
    return lambda v: np.full_like(np.asarray(v, dtype=float), value)


COAST = _const(1.0)
BRAKE = _const(10.0)


class TestIntegrate(unittest.TestCase):
    def test_constant_decel_matches_kinematics(self):
        # v: 30 -> 10 at 2 m/s^2. distance = (30^2-10^2)/(2*2)=200; time=(30-10)/2=10.
        dist, time = _integrate_decel(_const(2.0), 10.0, 30.0, 256)
        self.assertAlmostEqual(dist, 200.0, places=3)
        self.assertAlmostEqual(time, 10.0, places=4)

    def test_empty_range(self):
        self.assertEqual(_integrate_decel(_const(2.0), 30.0, 30.0, 256), (0.0, 0.0))

    def test_nonpositive_decel_raises(self):
        with self.assertRaises(ValueError):
            _integrate_decel(_const(0.0), 10.0, 30.0, 256)


class TestSimulateZoneLift(unittest.TestCase):
    def test_zero_lift_is_free(self):
        r = simulate_zone_lift(COAST, BRAKE, 60.0, 20.0, 0.0)
        self.assertEqual(r.applied_lift_m, 0.0)
        self.assertEqual(r.delta_time_s, 0.0)

    def test_no_braking_zone(self):
        # Approach not faster than corner entry -> nothing to lift for.
        r = simulate_zone_lift(COAST, BRAKE, 20.0, 20.0, 50.0)
        self.assertEqual(r.applied_lift_m, 0.0)
        self.assertEqual(r.delta_time_s, 0.0)

    def test_analytic_case(self):
        # c=1, b=10, v0=60, vc=20, N=500. Hand-solved: v_b1^2=22400/9, delta~0.7667s.
        r = simulate_zone_lift(COAST, BRAKE, 60.0, 20.0, 500.0)
        self.assertTrue(r.feasible)
        self.assertAlmostEqual(r.applied_lift_m, 500.0, places=3)
        self.assertAlmostEqual(r.delta_time_s, 0.7667, places=2)

    def test_delta_monotonic_in_lift(self):
        deltas = [
            simulate_zone_lift(COAST, BRAKE, 60.0, 20.0, n).delta_time_s
            for n in (50.0, 150.0, 300.0, 600.0)
        ]
        self.assertTrue(all(b > a for a, b in zip(deltas, deltas[1:])), deltas)

    def test_caps_at_max_useful(self):
        n_max = max_useful_lift_m(COAST, BRAKE, 60.0, 20.0)
        r = simulate_zone_lift(COAST, BRAKE, 60.0, 20.0, n_max + 500.0)
        self.assertFalse(r.feasible)
        self.assertAlmostEqual(r.applied_lift_m, n_max, places=3)

    def test_cheaper_on_faster_straight_into_heavier_braking(self):
        # Same lift + fuel rate: a fast straight into a slow corner costs fewer s/L
        # than a slow straight into a fast corner.
        wot = 0.01  # liters per meter
        fast = simulate_zone_lift(COAST, BRAKE, 80.0, 15.0, 100.0)
        slow = simulate_zone_lift(COAST, BRAKE, 45.0, 35.0, 100.0)
        self.assertLess(fast.seconds_per_liter(wot), slow.seconds_per_liter(wot))

    def test_fuel_and_rate_helpers(self):
        r = simulate_zone_lift(COAST, BRAKE, 60.0, 20.0, 200.0)
        self.assertAlmostEqual(r.fuel_saved_liters(0.01), r.applied_lift_m * 0.01, places=6)
        self.assertGreater(r.seconds_per_liter(0.01), 0.0)
        self.assertEqual(ZoneLiftResult(0, 0.0, 0.0, 0.0, True).seconds_per_liter(0.01), float("inf"))


class TestModelAdapters(unittest.TestCase):
    def test_adapters_yield_positive_decel(self):
        # Coast poly returns negative accel (drag); brake curve is a0 + a2*v^2.
        model = SimpleNamespace(
            coast_curve_poly=np.poly1d([-0.00002, -0.002, -0.3]),  # negative across speeds
            brake_curve_a0=8.0,
            brake_curve_a2=0.00005,
        )
        coast = coast_decel_from_model(model)
        brake = brake_decel_from_model(model)
        speeds = np.array([20.0, 40.0, 60.0])  # m/s
        self.assertTrue(np.all(coast(speeds) > 0.0))
        self.assertTrue(np.all(brake(speeds) > 0.0))
        # Drag grows with speed; braking capability too.
        self.assertTrue(np.all(np.diff(coast(speeds)) > 0.0))


if __name__ == "__main__":
    unittest.main()
