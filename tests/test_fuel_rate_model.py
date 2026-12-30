# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest

from coaching.fuel_rate_model import build_fuel_rate_model
from player_laps import player_frame, player_lap

_KMH = 3.6


def _frame(t_ms, fuel, throttle, brake, speed_ms):
    return player_frame(
        time_from_lap_start_ms=t_ms,
        fuel_liters=fuel,
        throttle=throttle,
        brake=brake,
        speed_kph=speed_ms * _KMH,
    )


def _synthesize_lap(base_flow, slope_flow, *, dt_ms=100):
    """A lap: an acceleration phase (full throttle, fuel burns at base+slope*v) then
    a coasting phase (off throttle, ~zero fuel)."""
    frames = []
    t = 0
    fuel = 80.0
    v = 10.0
    # Acceleration phase: speed climbs, fuel burns per the true flow law.
    for _ in range(120):
        flow = base_flow + slope_flow * v  # L/s
        frames.append(_frame(t, fuel, throttle=1.0, brake=0.0, speed_ms=v))
        dt = dt_ms / 1000.0
        fuel -= flow * dt
        v = min(90.0, v + 2.0 * dt)  # ~2 m/s^2
        t += dt_ms
    # Coast phase: off throttle, fuel cut, speed bleeds off.
    for _ in range(60):
        frames.append(_frame(t, fuel, throttle=0.0, brake=0.0, speed_ms=v))
        v = max(15.0, v - 1.0 * (dt_ms / 1000.0))
        t += dt_ms
    return frames


class TestFuelRateModel(unittest.TestCase):
    def test_recovers_accel_and_coast(self):
        base, slope = 0.020, 0.0005
        model = build_fuel_rate_model(player_lap(_synthesize_lap(base, slope)))
        self.assertIsNotNone(model)
        # Coast flow is ~zero (injector cut).
        self.assertAlmostEqual(model.coast_flow_lps, 0.0, places=4)
        # Acceleration flow matches the true law WITHIN the speed range the lap
        # actually covered (~12.6-32.1 m/s). Outside it the model deliberately
        # stops answering from the polynomial - see the clamp tests below.
        for v in (15.0, 20.0, 30.0):
            self.assertAlmostEqual(model.accel_flow_lps(v), base + slope * v, delta=0.004)

    def test_liters_per_meter(self):
        model = build_fuel_rate_model(player_lap(_synthesize_lap(0.02, 0.0005)))
        v = 50.0
        self.assertAlmostEqual(
            model.accel_liters_per_meter(v), model.accel_flow_lps(v) / v, places=9
        )
        # Coasting saves nearly all the fuel a full-throttle metre would cost.
        self.assertLess(model.coast_liters_per_meter(v), model.accel_liters_per_meter(v))

    def test_insufficient_data_returns_none(self):
        short = [_frame(0, 80.0, 1.0, 0.0, 50.0), _frame(100, 79.9, 1.0, 0.0, 51.0)]
        self.assertIsNone(build_fuel_rate_model(player_lap(short)))

    def test_ignores_frame_gaps_and_missing_fuel(self):
        frames = _synthesize_lap(0.02, 0.0005)
        # A large time gap pair and a missing-fuel frame must not crash or skew.
        frames.append(_frame(999999, None, 1.0, 0.0, 50.0))
        model = build_fuel_rate_model(player_lap(frames))
        self.assertIsNotNone(model)
        self.assertGreater(model.accel_flow_lps(40.0), 0.0)


class TestFlowIsHeldOutsideTheFittedRange(unittest.TestCase):
    """A model must never answer a speed it has no data for with a fitted curve:
    the accel polynomial can go negative beyond its range, which would read as
    zero fuel and leave the lift planner no saving to find."""

    def _model(self):
        return build_fuel_rate_model(player_lap(_synthesize_lap(0.020, 0.0005)))

    def test_the_fitted_range_is_reported(self):
        model = self._model()

        self.assertGreater(model.fit_speed_max_ms, model.fit_speed_min_ms)
        self.assertLess(model.fit_speed_max_ms, 40.0)  # the lap never got there

    def test_racing_speeds_are_not_answered_with_zero(self):
        model = self._model()

        for v in (50.0, 70.0, 90.0):
            self.assertGreater(model.accel_flow_lps(v), 0.0)

    def test_above_the_range_holds_the_top_bucket(self):
        model = self._model()
        at_top = model.accel_flow_lps(model.fit_speed_max_ms)

        self.assertAlmostEqual(model.accel_flow_lps(90.0), at_top, places=9)

    def test_below_the_range_holds_the_bottom_bucket(self):
        model = self._model()
        at_bottom = model.accel_flow_lps(model.fit_speed_min_ms)

        self.assertAlmostEqual(model.accel_flow_lps(1.0), at_bottom, places=9)

    def test_liters_per_meter_still_divides_by_the_real_speed(self):
        # The FLOW is held; the distance it is spread over is not. Dividing by a
        # clamped speed would overstate the cost of a fast metre.
        model = self._model()
        v = 90.0

        self.assertAlmostEqual(
            model.accel_liters_per_meter(v), model.accel_flow_lps(v) / v, places=12
        )


if __name__ == "__main__":
    unittest.main()
