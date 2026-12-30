# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Ground-truth tests for the InputCurveModel coast (drag) fit.

The coast curve is the lift-vs-brake decision boundary in
estimate_segment_inputs and the coast leg of the lift-and-coast fuel
simulator, so it is verified against a car with known physics rather than
against its own output: full-throttle envelope samples are generated from
known thrust and loss terms, and the fitted coast curve must recover the
losses without absorbing the engine's power falloff.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from models.track.segment_sample import (
    SegmentSample,
    PHASE_ACCELERATION,
    PHASE_BRAKING,
)
from models.track.segmented_lap import (
    _fit_coast_curve_from_envelope,
    build_input_curve_model,
    estimate_segment_inputs,
    evaluate_coast_curve,
)
from utils.diagnostic_dump import DUMP_DIR

# Ground-truth GT3-like car (SI units; speeds in m/s)
MASS = 1300.0
POWER = 370e3
A_TRACTION = 11.5          # traction/torque-limited accel cap at low speed
C_LOSS = 4.887e-4          # aero drag decel coefficient: c * v^2
R_LOSS = 0.118             # rolling resistance decel
BRK_A0, BRK_A2 = 13.0, 0.0009

KPH = 3.6


def _true_envelope(v_ms):
    thrust = min(A_TRACTION, POWER / (MASS * max(v_ms, 1.0)))
    return thrust - (C_LOSS * v_ms ** 2 + R_LOSS)


def _true_coast_decel(v_ms):
    return C_LOSS * v_ms ** 2 + R_LOSS


def _linked_segments(samples):
    """Build a valid SegmentSample chain from (speed_kph, accel_lon, lat, phase)."""
    segs = [SegmentSample(i) for i in range(len(samples))]
    for i, (seg, (speed, lon, lat, phase)) in enumerate(zip(segs, samples)):
        seg.prev_segment = segs[i - 1]
        seg.next_segment = segs[(i + 1) % len(segs)]
        seg.samples = 1
        seg.speed = speed
        seg.accel_data_lon = lon
        seg.accel_data_lat = lat
        seg.phase = phase
    return segs


def _ground_truth_model():
    """A model fitted on ideal full-throttle + braking samples of the known car."""
    samples = []
    # Full-throttle sweep: 65 -> 265 kph, densely sampled
    for v_kph in np.linspace(65.0, 265.0, 120):
        v = v_kph / KPH
        samples.append((float(v_kph), _true_envelope(v), 0.0, PHASE_ACCELERATION))
    # Braking samples across the speed range
    for v_kph in np.linspace(80.0, 250.0, 40):
        v = v_kph / KPH
        samples.append((float(v_kph), -(BRK_A0 + BRK_A2 * v * v), 0.0, PHASE_BRAKING))
    return build_input_curve_model(_linked_segments(samples))


class TestCoastCurveGroundTruth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _ground_truth_model()

    def test_coast_decel_close_to_true_losses(self):
        # The fit must not absorb the power falloff: at 250 kph the falloff
        # alone is ~7 m/s^2, several times the true losses (~2.5 m/s^2).
        for v_kph in (100.0, 150.0, 200.0, 250.0):
            v = v_kph / KPH
            fitted = -evaluate_coast_curve(self.model, v_kph)
            true = _true_coast_decel(v)
            self.assertLess(abs(fitted - true), 0.5 * true + 0.2,
                            f"coast decel at {v_kph} kph: fitted={fitted:.2f} true={true:.2f}")

    def test_coast_decel_positive_across_speed_range(self):
        # A negative coast decel means "the car accelerates while coasting":
        # it inverts lift classification at low speed and crashes the
        # lift-and-coast integrator.
        for v_kph in np.linspace(40.0, 300.0, 27):
            self.assertLessEqual(evaluate_coast_curve(self.model, float(v_kph)), 0.0)

    def test_lift_not_classified_as_throttle(self):
        # A genuine lift (coast decel + engine braking) must not read as
        # substantial throttle at any speed.
        for v_kph in (120.0, 200.0, 260.0):
            v = v_kph / KPH
            lift_accel = -(_true_coast_decel(v) + 0.5)  # +0.5 engine braking
            segs = _linked_segments([
                (v_kph, 0.0, 0.0, PHASE_ACCELERATION),
                (v_kph, lift_accel, 0.0, PHASE_ACCELERATION),
                (v_kph, 0.0, 0.0, PHASE_ACCELERATION),
            ])
            estimates, _ = estimate_segment_inputs(segs, self.model)
            self.assertLess(estimates[0].throttle, 0.15,
                            f"lift at {v_kph} kph misread as throttle {estimates[0].throttle:.2f}")

    def test_light_braking_not_classified_as_throttle(self):
        # Light braking (2 m/s^2 beyond coasting) must register as braking,
        # not throttle — this is the lifting-vs-actively-braking boundary.
        for v_kph in (150.0, 220.0, 260.0):
            v = v_kph / KPH
            braking_accel = -(_true_coast_decel(v) + 2.0)
            segs = _linked_segments([
                (v_kph, 0.0, 0.0, PHASE_ACCELERATION),
                (v_kph, braking_accel, 0.0, PHASE_ACCELERATION),
                (v_kph, 0.0, 0.0, PHASE_ACCELERATION),
            ])
            estimates, _ = estimate_segment_inputs(segs, self.model)
            self.assertEqual(estimates[0].throttle, 0.0)
            self.assertGreater(estimates[0].brake, 0.0)


class TestCoastFitLossNoise(unittest.TestCase):
    """A lossless-looking envelope must fit, not be rejected as non-physical.

    When a*v rises with speed the non-increasing projection pools the whole
    envelope into one constant, whose exact fit is thrust-only with both loss
    terms at zero; lstsq expresses that zero as +-1e-19, and the sign of that
    rounding noise must not decide whether every candidate is rejected.
    """

    FLAT_PROJECTION = np.array([[50.0, 1.0], [100.0, 2.0], [150.0, 3.0]])

    # Envelope from a random search with the perturbed zero on the rejecting side.
    NOISE_REJECTED = np.array([
        [5.941763023030199, 14.026735632578646],
        [13.251083656922212, 12.239644776281766],
        [81.66622741539722, 0.05105011755051995],
        [163.54387244816144, 12.862490106047664],
        [182.3840969543868, 0.5134477738289107],
        [219.11947173421552, 10.947535141984861],
        [244.16780152088145, 2.6430777528323595],
        [273.9139176060388, 12.9490520460248],
    ])

    def test_flat_projection_fits_with_no_losses(self):
        coast_coeffs, coast_points = _fit_coast_curve_from_envelope(self.FLAT_PROJECTION)
        np.testing.assert_allclose(coast_coeffs, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(coast_points[:, 1], np.zeros(len(self.FLAT_PROJECTION)), atol=1e-12)

    def test_envelope_that_lost_the_coin_flip_now_fits(self):
        coast_coeffs, _ = _fit_coast_curve_from_envelope(self.NOISE_REJECTED)
        self.assertLessEqual(coast_coeffs[0], 0.0)  # negative-accel convention
        self.assertLessEqual(coast_coeffs[2], 0.0)


class TestCoastFitFailureDump(unittest.TestCase):
    """An unfittable envelope must leave its numbers behind, not just a message.

    The lap that produced it is gone by the time the log is read, so both the
    log line and the exception have to point at a file that replays the fit.
    A solver that cannot return a physical thrust/loss split is the only way
    left to reach that path, so the test makes lstsq do exactly that.
    """

    ENVELOPE = np.array([[50.0, 4.0], [100.0, 3.0], [150.0, 2.0]])

    def setUp(self):
        self._origin = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._origin)
        self._tmp.cleanup()

    def test_failed_fit_dumps_its_input_and_names_the_file(self):
        def negative_losses(design, _y, rcond=None):
            return np.full(design.shape[1], -1.0), None, None, None

        with mock.patch("numpy.linalg.lstsq", side_effect=negative_losses):
            with self.assertRaises(ValueError) as raised:
                _fit_coast_curve_from_envelope(self.ENVELOPE)

        dumps = list(Path(DUMP_DIR).glob("coast_curve_fit_*.json"))
        self.assertEqual(len(dumps), 1)
        self.assertIn(str(dumps[0]), str(raised.exception))

        dumped = json.loads(dumps[0].read_text(encoding="utf-8"))
        np.testing.assert_allclose(dumped["max_accel_points_kph_ms2"], self.ENVELOPE)
        self.assertEqual(
            [attempt["terms"] for attempt in dumped["rejected_fits"]],
            [["k", "c", "r"], ["k", "c"], ["k", "r"]],
        )

    def test_successful_fit_dumps_nothing(self):
        speeds = np.arange(60.0, 300.0, 20.0)
        envelope = np.column_stack((speeds, [_true_envelope(v / KPH) for v in speeds]))
        _fit_coast_curve_from_envelope(envelope)
        self.assertFalse(Path(DUMP_DIR).exists())


if __name__ == "__main__":
    unittest.main()
