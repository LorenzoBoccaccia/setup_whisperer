# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

from coaching.awareness_manager import AwarenessCoach
from coaching.rear_end_model import predict_rear_contact_time, reference_decel_mps2_at
from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetry
from models.track import SegmentedTrack

_KPH = 1.0 / 3.6


def _ref_lap(speeds_kph):
    """Fake reference lap: one 10 m segment per entry, speed in kph (or None)."""
    return SimpleNamespace(segments=[SimpleNamespace(speed=s) for s in speeds_kph], populated=True)


def _braking_profile_mps():
    """Reference in m/s vs distance: flat 70 up to 300 m, braking 70->20 over
    300..500 m, then flat 20. Returns a decel(distance)->m/s^2 callable."""
    speeds = []
    for i in range(120):
        s = i * 10
        if s < 300:
            v = 70.0
        elif s <= 500:
            v = 70.0 - 0.25 * (s - 300)
        else:
            v = 20.0
        speeds.append(v * 3.6)
    lap = _ref_lap(speeds)
    return lambda d: reference_decel_mps2_at(lap, d)


class TestReferenceDecel(unittest.TestCase):
    def test_zero_where_not_slowing(self):
        lap = _ref_lap([100.0, 100.0, 100.0])
        self.assertEqual(reference_decel_mps2_at(lap, 5.0), 0.0)

    def test_positive_where_braking(self):
        # 108 kph (30 m/s) -> 72 kph (20 m/s) over 10 m: (30^2-20^2)/(2*10)=25.0
        lap = _ref_lap([108.0, 72.0, 72.0])
        self.assertAlmostEqual(reference_decel_mps2_at(lap, 5.0), 25.0, places=3)

    def test_none_on_missing_speed(self):
        lap = _ref_lap([108.0, None, 72.0])
        self.assertIsNone(reference_decel_mps2_at(lap, 5.0))


class TestPredictRearContact(unittest.TestCase):
    def test_faster_only_because_earlier_in_zone_no_contact(self):
        # Trailer is 5 m/s faster but has room to brake at the braking point.
        decel = _braking_profile_mps()
        ttc = predict_rear_contact_time(
            lead_distance_m=450.0, lead_speed_mps=70.0 - 0.25 * 150,   # 32.5, on reference
            trail_distance_m=430.0, trail_speed_mps=70.0 - 0.25 * 130,  # 37.5, on reference
            reference_decel_at=decel,
        )
        self.assertIsNone(ttc)

    def test_offpace_pack_trailer_faster_and_close_makes_contact(self):
        # Both well below reference pace but the trailer is 2 m/s faster and 6 m back.
        decel = _braking_profile_mps()
        ttc = predict_rear_contact_time(
            lead_distance_m=450.0, lead_speed_mps=25.0,
            trail_distance_m=444.0, trail_speed_mps=27.0,
            reference_decel_at=decel,
        )
        self.assertIsNotNone(ttc)
        self.assertLess(ttc, 2.5)

    def test_late_braker_coming_in_hot_makes_contact(self):
        # Player is slowing past the braking point; the trailer arrives at full
        # straight speed (13 m/s faster) only 10 m back, too hot to shed speed.
        decel = _braking_profile_mps()
        ttc = predict_rear_contact_time(
            lead_distance_m=305.0, lead_speed_mps=55.0,
            trail_distance_m=295.0, trail_speed_mps=68.0,
            reference_decel_at=decel,
        )
        self.assertIsNotNone(ttc)
        self.assertLess(ttc, 2.5)

    def test_trailer_slower_no_contact(self):
        decel = _braking_profile_mps()
        ttc = predict_rear_contact_time(
            lead_distance_m=450.0, lead_speed_mps=35.0,
            trail_distance_m=444.0, trail_speed_mps=30.0,
            reference_decel_at=decel,
        )
        self.assertIsNone(ttc)

    def test_no_reference_decel_makes_no_prediction(self):
        ttc = predict_rear_contact_time(
            lead_distance_m=450.0, lead_speed_mps=35.0,
            trail_distance_m=430.0, trail_speed_mps=55.0,
            reference_decel_at=lambda d: None,
        )
        self.assertIsNone(ttc)

    def test_already_within_a_car_length_is_contact_now(self):
        decel = _braking_profile_mps()
        ttc = predict_rear_contact_time(
            lead_distance_m=450.0, lead_speed_mps=35.0,
            trail_distance_m=447.0, trail_speed_mps=35.0,  # 3 m centre gap < 4 m car
            reference_decel_at=decel,
        )
        self.assertEqual(ttc, 0.0)


def _fake_ref_lap(speeds_kph, seg_len=10.0):
    """Reference lap fake with both `.segments` and `.get_segment` — segments laid
    out along +x so the track tangent is (1, 0) and the left normal is (0, 1)."""
    segs = []
    for i, s in enumerate(speeds_kph):
        segs.append(SimpleNamespace(speed=s, position=SimpleNamespace(x=i * seg_len, z=0.0), next_segment=None))
    for i in range(len(segs) - 1):
        segs[i].next_segment = segs[i + 1]
    segs[-1].next_segment = segs[0]

    def get_segment(pd):
        idx = min(int(pd.lap_distance_meters // seg_len), len(segs) - 1)
        return segs[idx]

    return SimpleNamespace(segments=segs, populated=True, get_segment=get_segment)


def _drv(cls, **over):
    base = dict(
        driver_id="d", is_player=False, car_name="car", class_uuid=uuid4(),
        class_label="GT3", position_x=0.0, position_y=0.0, position_z=0.0,
        speed_kph=200.0, lap_progress=0.5, lap_distance_meters=1000.0,
        lap_number=3, is_valid_lap=True, is_in_pit=False,
        time_from_lap_start_ms=1000.0, session_time_s=100.0,
        velocity_x=55.5, velocity_y=0.0, velocity_z=0.0, wheel_compounds=[],
    )
    base.update(over)
    if cls is PlayerTelemetry:
        base.setdefault("ride_height_front_mm", 50.0)
        base.setdefault("ride_height_rear_mm", 60.0)
    return cls(**base)


class TestRearEndWarningWiring(unittest.TestCase):
    """Coach-level wiring on a straight (flat reference -> no braking): a hot
    trailer closing into you warns, a matched trailer stays silent."""

    def _player(self):
        return _drv(PlayerTelemetry, driver_id="p1", is_player=True, position_x=1000.0,
                    lap_distance_meters=1000.0, speed_kph=200.0)

    def _trailer(self, speed_kph, position_x=980.0, lap_distance=980.0):
        return _drv(DriverTelemetry, driver_id="t1", is_player=False, position_x=position_x,
                    lap_distance_meters=lap_distance, speed_kph=speed_kph)

    def _track(self):
        track = MagicMock(spec=SegmentedTrack)
        track.reference_lap = _fake_ref_lap([200.0] * 200)
        return track

    def _session(self):
        s = MagicMock(spec=TelemetrySession)
        s.track_length_meters = 2000.0
        return s

    def _said_watch_back(self, coach):
        return any("watch back" in str(c.args[0]).lower() for c in coach._voice.alert.call_args_list)

    def test_hot_trailer_warns(self):
        coach = AwarenessCoach(voice=MagicMock())
        coach.rear_end_warning([self._trailer(260.0)], self._player(), self._track(), self._session())
        self.assertTrue(self._said_watch_back(coach))

    def test_matched_trailer_is_silent(self):
        coach = AwarenessCoach(voice=MagicMock())
        coach.rear_end_warning([self._trailer(200.0)], self._player(), self._track(), self._session())
        self.assertFalse(self._said_watch_back(coach))

    def test_trailer_in_another_lane_is_silent(self):
        # Hot trailer but 5 m off line (lateral) -> not an in-lane rear-end.
        coach = AwarenessCoach(voice=MagicMock())
        trailer = self._trailer(260.0)
        trailer.position_z = 5.0
        coach.rear_end_warning([trailer], self._player(), self._track(), self._session())
        self.assertFalse(self._said_watch_back(coach))

    def test_no_reference_is_silent(self):
        coach = AwarenessCoach(voice=MagicMock())
        track = MagicMock(spec=SegmentedTrack)
        track.reference_lap = None
        coach.rear_end_warning([self._trailer(260.0)], self._player(), track, self._session())
        self.assertFalse(self._said_watch_back(coach))


if __name__ == "__main__":
    unittest.main()
