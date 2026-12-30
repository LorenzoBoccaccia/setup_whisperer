# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from types import SimpleNamespace

import numpy as np

from coaching.fuel_rate_model import FuelRateModel
from coaching.lift_model import simulate_zone_lift
from coaching.lift_plan import (
    DEFAULT_LIFT_STEP_M,
    DEFAULT_MAX_LIFT_ZONES,
    BrakingZone,
    LiftPlan,
    ZoneLift,
    find_braking_zones,
    plan_lifts,
    render_lift_plan,
)
from models.track.segment_sample import PHASE_ACCELERATION, PHASE_BRAKING

_KMH = 3.6


def _const(value):
    return lambda v: np.full_like(np.asarray(v, dtype=float), value)


COAST = _const(1.0)
BRAKE = _const(10.0)


def _fuel_model():
    # accel flow (L/s) = 0.02 + 0.0005 * v(m/s); coast ~ 0.
    return FuelRateModel(
        accel_flow_coeffs=np.array([0.0005, 0.02]),
        accel_flow_poly=np.poly1d([0.0005, 0.02]),
        coast_flow_lps=0.0,
        accel_samples=100,
        coast_samples=100,
        fit_speed_min_ms=0.0,
        fit_speed_max_ms=200.0,
    )


def _seg(index, speed_kph, phase):
    return SimpleNamespace(index=index, speed=speed_kph, phase=phase)


class TestFindBrakingZones(unittest.TestCase):
    def test_detects_two_zones(self):
        segments = []
        idx = 0
        # straight 1 (accelerate to 300 kph)
        for s in range(10):
            segments.append(_seg(idx, 100 + s * 20, PHASE_ACCELERATION)); idx += 1
        # braking 1 (down to 100 kph)
        for s in (260, 200, 140, 100):
            segments.append(_seg(idx, s, PHASE_BRAKING)); idx += 1
        # straight 2 (accelerate to 250)
        for s in range(10):
            segments.append(_seg(idx, 110 + s * 15, PHASE_ACCELERATION)); idx += 1
        # braking 2 (down to 120)
        for s in (220, 170, 120):
            segments.append(_seg(idx, s, PHASE_BRAKING)); idx += 1

        zones = find_braking_zones(segments)
        self.assertEqual(len(zones), 2)
        z1 = zones[0]
        self.assertAlmostEqual(z1.corner_entry_speed_ms, 100 / _KMH, places=3)
        self.assertAlmostEqual(z1.approach_speed_ms, 280 / _KMH, places=3)  # seg before braking
        self.assertEqual(z1.straight_length_m, 100.0)  # 10 accel segments * 10 m

    def test_ignores_shallow_speed_dips(self):
        segments = [_seg(i, 200, PHASE_ACCELERATION) for i in range(10)]
        # a tiny 2 kph dip flagged braking should not register as a zone
        segments += [_seg(10, 198, PHASE_BRAKING), _seg(11, 199, PHASE_ACCELERATION)]
        self.assertEqual(find_braking_zones(segments, min_corner_drop_ms=5.0), [])


class TestPlanLifts(unittest.TestCase):
    def test_zero_target_is_empty(self):
        zones = [BrakingZone(10, 80.0, 20.0, 500.0)]
        plan = plan_lifts(zones, COAST, BRAKE, _fuel_model(), 0.0)
        self.assertEqual(plan.lifts, [])

    def test_reaches_target_within_caps(self):
        zones = [
            BrakingZone(10, 90.0, 20.0, 500.0),
            BrakingZone(40, 70.0, 30.0, 500.0),
        ]
        model = _fuel_model()
        target = 0.15
        plan = plan_lifts(zones, COAST, BRAKE, model, target)
        self.assertGreaterEqual(plan.total_fuel_saved_liters, target)
        self.assertGreater(plan.total_delta_time_s, 0.0)
        for zl in plan.lifts:
            self.assertLessEqual(zl.lift_m, 500.0)

    def test_prefers_cheaper_zone(self):
        # A fast straight into heavy braking vs a slow straight into a fast corner.
        # The optimiser must spend its single step on whichever is actually cheaper
        # in seconds-per-litre (computed here, not assumed).
        a = BrakingZone(10, 90.0, 20.0, 500.0)
        b = BrakingZone(40, 55.0, 45.0, 500.0)
        model = _fuel_model()
        step = DEFAULT_LIFT_STEP_M

        def marginal_spl(z):
            dt = simulate_zone_lift(
                COAST, BRAKE, z.approach_speed_ms, z.corner_entry_speed_ms, step
            ).delta_time_s
            fuel = step * model.accel_liters_per_meter(z.approach_speed_ms)
            return dt / fuel

        cheaper = a if marginal_spl(a) < marginal_spl(b) else b
        target = step * model.accel_liters_per_meter(cheaper.approach_speed_ms)
        plan = plan_lifts([a, b], COAST, BRAKE, model, target)
        self.assertEqual(len(plan.lifts), 1)
        self.assertEqual(plan.lifts[0].zone, cheaper)

    def test_shortfall_when_capped(self):
        # Very short straights cap total saving below the (huge) target.
        zones = [BrakingZone(10, 90.0, 20.0, 120.0), BrakingZone(40, 80.0, 25.0, 120.0)]
        plan = plan_lifts(zones, COAST, BRAKE, _fuel_model(), 999.0)
        self.assertLess(plan.total_fuel_saved_liters, 999.0)
        # No crash; whatever lift exists is within the tiny caps.
        for zl in plan.lifts:
            self.assertLessEqual(zl.lift_m, 120.0)

    def test_straight_too_short_for_one_board_takes_no_lift(self):
        # A lift is executed off the boards, so a zone that cannot hold one
        # whole step is not worth asking for: it drops out rather than being
        # rounded into a distance the driver cannot hit.
        zones = [BrakingZone(10, 90.0, 20.0, DEFAULT_LIFT_STEP_M - 1.0)]
        plan = plan_lifts(zones, COAST, BRAKE, _fuel_model(), 999.0)
        self.assertEqual(plan.lifts, [])

    def test_every_lift_is_a_whole_board(self):
        zones = [BrakingZone(10 + 30 * i, 90.0, 20.0, 500.0) for i in range(6)]
        plan = plan_lifts(zones, COAST, BRAKE, _fuel_model(), 0.4)
        self.assertTrue(plan.lifts)
        for zl in plan.lifts:
            self.assertAlmostEqual(zl.lift_m % DEFAULT_LIFT_STEP_M, 0.0)

    def test_metres_concentrate_into_the_callable_few(self):
        # Nine zones available, as at Imola. The driver is given four to
        # remember, not nine; the rest of the saving deepens those four.
        zones = [BrakingZone(10 + 30 * i, 90.0, 20.0, 500.0) for i in range(9)]
        plan = plan_lifts(zones, COAST, BRAKE, _fuel_model(), 0.6)
        self.assertLessEqual(len(plan.lifts), DEFAULT_MAX_LIFT_ZONES)

    def test_max_zones_of_one_puts_everything_in_the_cheapest(self):
        zones = [BrakingZone(10 + 30 * i, 90.0, 20.0, 500.0) for i in range(4)]
        plan = plan_lifts(zones, COAST, BRAKE, _fuel_model(), 0.3, max_zones=1)
        self.assertEqual(len(plan.lifts), 1)

    def test_rejects_unusable_step_and_zone_bounds(self):
        zones = [BrakingZone(10, 90.0, 20.0, 500.0)]
        with self.assertRaises(ValueError):
            plan_lifts(zones, COAST, BRAKE, _fuel_model(), 0.1, lift_step_m=0.0)
        with self.assertRaises(ValueError):
            plan_lifts(zones, COAST, BRAKE, _fuel_model(), 0.1, max_zones=0)


class TestRenderLiftPlan(unittest.TestCase):
    def _zl(self, lift_m):
        return ZoneLift(BrakingZone(10, 80.0, 20.0, 500.0), lift_m, 0.5, 0.01)

    def test_empty_is_full_beans(self):
        self.assertEqual(render_lift_plan(LiftPlan([], 0.0, 0.0)), "Full beans, no fuel saving needed.")

    def test_single_zone(self):
        msg = render_lift_plan(LiftPlan([self._zl(100.0)], 0.5, 0.01))
        self.assertEqual(msg, "Lift 100 meters into your heaviest braking zone.")

    def test_multiple_zones_named_by_count_not_listed(self):
        # Upper median on an even split: this call fires because the driver is
        # short on fuel, so it errs towards the longer lift.
        plan = LiftPlan([self._zl(50.0), self._zl(100.0)], 1.0, 0.02)
        msg = render_lift_plan(plan)
        self.assertEqual(msg, "Lift 100 meters into your 2 heaviest braking zones.")

    def test_reports_the_imola_shape_verbatim(self):
        # What plan_lifts actually produces at Imola on the >10% tier. The
        # words quote the plan; nothing is rounded here to make them sayable.
        plan = LiftPlan([self._zl(m) for m in (100.0, 150.0, 100.0, 100.0)], 1.0, 0.34)
        self.assertEqual(
            render_lift_plan(plan),
            "Lift 100 meters into your 4 heaviest braking zones.",
        )


if __name__ == "__main__":
    unittest.main()
