# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import ctypes
import math
import mmap
import sys
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from game_monitor.connectors.lmu import car_mapping
from game_monitor.connectors.lmu.lmu_connector import (
    MIN_SESSION_TOTAL_SECONDS,
    SESSION_DETACHED_GRACE_S,
    LMUConnector,
    _DriverRuntimeCache,
    _exceeds_track_limits,
)
from game_monitor.connectors.lmu.lmu_rest import ScheduledSessionLengthProbe
from game_monitor.connectors.shared_memory import named_mapping_exists
from game_monitor.connectors.lmu.rfactor2_shared_memory import (
    rF2Control,
    rF2GamePhase,
    rF2Scoring,
    rF2ScoringInfo,
    rF2Telemetry,
    rF2Vec3,
    rF2VehicleScoring,
    rF2VehicleTelemetry,
    rF2Wheel,
    rF2YellowFlagState,
)
from models.core import GameState
from models.session import RaceType, SessionFlag, SessionRunState, SessionStatus, SessionType
from models.telemetry.telemetry_models import WheelData
from utils.constants import STANDARD_GRAVITY_MS2
from voice.voice_client import VoiceClient


def _make_connector() -> LMUConnector:
    """A connector with the car catalogue already in hand.

    Supplying it is what start() would otherwise have fetched from the sim, so
    these tests can drive the parsing directly rather than through a poll loop.
    """
    return LMUConnector(
        MagicMock(spec=VoiceClient),
        car_catalog=car_mapping.CarCatalog({"Ford Mustang LMGT3": "Ford_Mustang_GT3_2024"}),
    )


def _scoring_with_completed_laps(completed_laps: int, num_vehicles: int = 3) -> rF2Scoring:
    scoring = rF2Scoring()
    scoring.mScoringInfo.mNumVehicles = num_vehicles
    for i in range(num_vehicles):
        veh = scoring.mVehicles[i]
        veh.mID = i + 1
        veh.mTotalLaps = completed_laps
    return scoring


class TestChassisChannels(unittest.TestCase):
    """G-forces and front wheel angle for the copy report."""

    def test_acceleration_is_read_in_the_car_frame(self):
        # Local +x is the car's left and +z its back.
        t_veh = rF2VehicleTelemetry()
        t_veh.mLocalAccel.x = STANDARD_GRAVITY_MS2
        t_veh.mLocalAccel.y = -STANDARD_GRAVITY_MS2 / 4.0
        t_veh.mLocalAccel.z = STANDARD_GRAVITY_MS2 / 2.0
        longitudinal_g, lateral_g, vertical_g = LMUConnector._car_frame_g(t_veh)
        self.assertAlmostEqual(lateral_g, 1.0)
        self.assertAlmostEqual(longitudinal_g, -0.5)
        self.assertAlmostEqual(vertical_g, -0.25)

    def test_yaw_rate_is_positive_turning_left(self):
        # rF2 yaws right about local +y.
        t_veh = rF2VehicleTelemetry()
        t_veh.mLocalRot.y = -0.4
        self.assertAlmostEqual(LMUConnector._yaw_rate_rad_s(t_veh), 0.4)

    def test_pitch_rate_is_positive_nose_up(self):
        # Right-handed about local +x, the car's left: the nose at local -z rises.
        t_veh = rF2VehicleTelemetry()
        t_veh.mLocalRot.x = 0.3
        self.assertAlmostEqual(LMUConnector._pitch_rate_rad_s(t_veh), 0.3)

    def test_a_nose_turned_up_about_the_cars_left_reads_as_positive_pitch(self):
        # mOri turned 0.05 rad right-handed about local +x, the car's left: forward, local -z, climbs.
        t_veh = rF2VehicleTelemetry()
        angle = 0.05
        for row, (x, y, z) in zip(t_veh.mOri, ((1.0, 0.0, 0.0), (0.0, math.cos(angle), -math.sin(angle)),
                                              (0.0, math.sin(angle), math.cos(angle)))):
            row.x, row.y, row.z = x, y, z
        world_forward = LMUConnector._local_to_world(t_veh.mOri, rF2Vec3(0.0, 0.0, -1.0))
        self.assertAlmostEqual(LMUConnector._pitch_rad(world_forward), angle)

    @staticmethod
    def _wheels(**per_wheel):
        connector = LMUConnector.__new__(LMUConnector)
        connector._preflight_check = MagicMock()
        connector._compute_slip = MagicMock(return_value=(0.0, 0.0))
        t_veh = rF2VehicleTelemetry()
        for idx, wheel in enumerate(t_veh.mWheels):
            wheel.mTemperature[1] = 363.15
            wheel.mTireCarcassTemperature = 363.15
            for name, values in per_wheel.items():
                setattr(wheel, name, values[idx])
        return connector._build_player_wheel_data(t_veh)

    def test_wheels_carry_where_they_point(self):
        # + is the wheel pointing towards the car's right, on either side.
        wheels = self._wheels(mToe=(0.1, 0.08, 0.0, 0.0))
        self.assertEqual([wheel.steer_angle_rad for wheel in wheels], [-0.1, -0.08, 0.0, 0.0])

    def test_each_wheel_carries_its_suspension_force(self):
        wheels = self._wheels(mSuspForce=(3100.0, 3200.0, 3900.0, 4000.0))
        self.assertEqual([wheel.load_n for wheel in wheels], [3100.0, 3200.0, 3900.0, 4000.0])


class TestAidInterventionDetection(unittest.TestCase):
    """LMU exposes no aid-activation flag. TC is derived from the raw-vs-filtered
    throttle gap (the filtered value is what physics applies after TC works),
    gated against the two non-aid filter sources: pit/speed limiter and rev
    limiter. The brake filter carries no ABS, so braking past the limit is read
    off the tyres instead — a wheel turning slower than the road."""

    @staticmethod
    def _telemetry(
        *,
        raw_throttle=0.0,
        filtered_throttle=None,
        raw_brake=0.0,
        filtered_brake=None,
        speed_limiter=0,
        rpm=5000.0,
        max_rpm=8000.0,
        speed_ms=50.0,
    ) -> rF2VehicleTelemetry:
        t_veh = rF2VehicleTelemetry()
        t_veh.mUnfilteredThrottle = raw_throttle
        t_veh.mFilteredThrottle = raw_throttle if filtered_throttle is None else filtered_throttle
        t_veh.mUnfilteredBrake = raw_brake
        t_veh.mFilteredBrake = raw_brake if filtered_brake is None else filtered_brake
        t_veh.mSpeedLimiter = speed_limiter
        t_veh.mEngineRPM = rpm
        t_veh.mEngineMaxRPM = max_rpm
        # rF2 local forward is -z, so road speed lives on the z component.
        t_veh.mLocalVel.z = -speed_ms
        return t_veh

    @staticmethod
    def _wheels(*slip_ratios: float) -> list[WheelData]:
        """Four wheels carrying the given slip ratios; negative means locking."""
        return [
            WheelData(
                index=idx,
                tyre_overall_temp_celsius=80.0,
                brake_temp_celsius=300.0,
                tyre_pressure_kpa=170.0,
                suspension_travel_mm=10.0,
                slip_ratio=slip,
                slip_angle_rad=0.0,
                rps=30.0,
            )
            for idx, slip in enumerate(slip_ratios)
        ]

    # Complementary states so swapped abs/tc wiring fails both tests.
    def test_tc_cut_flags_tc_not_abs(self):
        t_veh = self._telemetry(raw_throttle=1.0, filtered_throttle=0.6, raw_brake=0.0)
        wheels = self._wheels(0.0, 0.0, 0.06, 0.06)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), True)
        self.assertIs(LMUConnector._detect_abs_intervention(t_veh, wheels), False)

    def test_locking_wheel_under_braking_flags_abs_not_tc(self):
        t_veh = self._telemetry(raw_brake=0.9, raw_throttle=0.0)
        wheels = self._wheels(-0.20, -0.05, -0.03, -0.02)
        self.assertIs(LMUConnector._detect_abs_intervention(t_veh, wheels), True)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), False)

    def test_braking_within_grip_is_not_abs(self):
        """Normal hard braking sits near -0.07 on the fronts; that is not lockup."""
        t_veh = self._telemetry(raw_brake=0.9)
        self.assertIs(
            LMUConnector._detect_abs_intervention(t_veh, self._wheels(-0.07, -0.07, -0.04, -0.04)),
            False,
        )

    def test_wheelspin_never_flags_abs(self):
        """Positive slip is the tyre spinning up, not locking."""
        t_veh = self._telemetry(raw_brake=0.9)
        self.assertIs(
            LMUConnector._detect_abs_intervention(t_veh, self._wheels(0.0, 0.0, 0.5, 0.5)),
            False,
        )

    def test_lockup_off_the_brakes_is_not_abs(self):
        """A wheel dragging with no brake applied is someone else's bug."""
        t_veh = self._telemetry(raw_brake=0.0)
        self.assertIs(
            LMUConnector._detect_abs_intervention(t_veh, self._wheels(-0.9, 0.0, 0.0, 0.0)),
            False,
        )

    def test_lockup_at_parking_speed_is_noise(self):
        t_veh = self._telemetry(raw_brake=1.0, speed_ms=2.0)
        self.assertIs(
            LMUConnector._detect_abs_intervention(t_veh, self._wheels(-0.9, -0.9, -0.9, -0.9)),
            False,
        )

    def test_matching_pedals_report_idle(self):
        t_veh = self._telemetry(raw_throttle=0.8, raw_brake=0.0)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), False)
        self.assertIs(LMUConnector._detect_abs_intervention(t_veh, self._wheels(0, 0, 0, 0)), False)

    def test_pit_limiter_cut_is_not_tc(self):
        t_veh = self._telemetry(raw_throttle=1.0, filtered_throttle=0.3, speed_limiter=1)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), False)

    def test_rev_limiter_cut_is_not_tc(self):
        t_veh = self._telemetry(raw_throttle=1.0, filtered_throttle=0.6, rpm=7900.0, max_rpm=8000.0)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), False)

    def test_tiny_gap_below_threshold_is_noise(self):
        t_veh = self._telemetry(raw_throttle=1.0, filtered_throttle=0.97)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), False)

    def test_gap_at_zero_pedal_is_noise(self):
        t_veh = self._telemetry(raw_throttle=0.05, filtered_throttle=0.0, raw_brake=0.05, filtered_brake=0.0)
        self.assertIs(LMUConnector._detect_tc_intervention(t_veh), False)
        self.assertIs(
            LMUConnector._detect_abs_intervention(t_veh, self._wheels(-0.5, 0, 0, 0)), False
        )


class TestSlipRatio(unittest.TestCase):
    """mLongitudinalPatchVel is already relative to the road, so the slip ratio
    is that over ground speed — no subtraction. Ground velocity is negative
    moving forward."""

    @staticmethod
    def _wheel(*, patch_long, ground_long, patch_lat=0.0, ground_lat=0.0):
        wheel = rF2Wheel()
        wheel.mLongitudinalPatchVel = patch_long
        wheel.mLongitudinalGroundVel = ground_long
        wheel.mLateralPatchVel = patch_lat
        wheel.mLateralGroundVel = ground_lat
        return wheel

    def setUp(self):
        self.connector = LMUConnector.__new__(LMUConnector)

    def test_free_rolling_is_zero_slip(self):
        slip, _ = self.connector._compute_slip(self._wheel(patch_long=0.0, ground_long=-70.0))
        self.assertAlmostEqual(slip, 0.0, places=6)

    def test_locking_wheel_is_negative_slip(self):
        slip, _ = self.connector._compute_slip(self._wheel(patch_long=-7.0, ground_long=-70.0))
        self.assertAlmostEqual(slip, -0.1, places=6)

    def test_spinning_wheel_is_positive_slip(self):
        slip, _ = self.connector._compute_slip(self._wheel(patch_long=3.5, ground_long=-70.0))
        self.assertAlmostEqual(slip, 0.05, places=6)

    def test_stationary_car_reports_no_slip(self):
        slip, _ = self.connector._compute_slip(self._wheel(patch_long=-5.0, ground_long=0.0))
        self.assertEqual(slip, 0.0)


class TestBufferSnapshot(unittest.TestCase):
    def test_consistent_read_returns_independent_copy(self):
        live = rF2Scoring()
        live.mVersionUpdateBegin = 7
        live.mVersionUpdateEnd = 7
        live.mScoringInfo.mNumVehicles = 3

        snapshot = LMUConnector._read_buffer_snapshot(live)

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.mScoringInfo.mNumVehicles, 3)
        # Snapshot must not alias the live buffer
        live.mScoringInfo.mNumVehicles = 9
        self.assertEqual(snapshot.mScoringInfo.mNumVehicles, 3)

    def test_uninitialized_buffer_returns_none(self):
        self.assertIsNone(LMUConnector._read_buffer_snapshot(rF2Scoring()))

    def test_persistently_torn_buffer_returns_none(self):
        live = rF2Scoring()
        live.mVersionUpdateBegin = 8
        live.mVersionUpdateEnd = 7  # writer mid-update that never settles
        self.assertIsNone(LMUConnector._read_buffer_snapshot(live))

    def test_a_write_in_progress_is_waited_out(self):
        live = rF2Scoring()
        live.mVersionUpdateBegin = 8
        live.mVersionUpdateEnd = 7
        live.mScoringInfo.mNumVehicles = 30

        def writer_finishes(_seconds):
            live.mVersionUpdateEnd = 8

        with patch(
            "game_monitor.connectors.lmu.lmu_connector.time",
            **{"perf_counter.return_value": 0.0, "sleep.side_effect": writer_finishes},
        ):
            snapshot = LMUConnector._read_buffer_snapshot(live)

        self.assertEqual(snapshot.mScoringInfo.mNumVehicles, 30)

    def test_read_buffers_atomic_none_before_connect(self):
        connector = _make_connector()
        self.assertIsNone(connector._read_buffers_atomic())


class TestUpdateStateReadFailure(unittest.TestCase):
    def test_read_failure_skips_tick_without_disconnect(self):
        connector = _make_connector()
        connector._game_state = GameState.LOADED
        with patch.object(connector, "_read_buffers_atomic", return_value=None), \
             patch.object(connector, "_process_session") as mock_process_session:
            connector.update_state()
        mock_process_session.assert_not_called()
        self.assertEqual(connector._consecutive_read_failures, 1)
        self.assertEqual(connector.get_game_state(), GameState.LOADED)


class TestBufferStateDiagnostics(unittest.TestCase):
    def test_unmapped_before_connect(self):
        connector = _make_connector()
        self.assertEqual(
            connector._buffer_state_diagnostics(),
            "telemetry=unmapped scoring=unmapped",
        )

    def test_classifies_uninitialized_torn_and_ok(self):
        connector = _make_connector()
        telemetry = rF2Telemetry()  # begin=end=0 -> uninitialized
        scoring = rF2Scoring()
        scoring.mVersionUpdateBegin = 8
        scoring.mVersionUpdateEnd = 7  # writer mid-update -> torn
        connector._telemetry_struct = telemetry
        connector._scoring_struct = scoring
        self.assertEqual(
            connector._buffer_state_diagnostics(),
            "telemetry=uninitialized(begin=0,end=0) scoring=torn(begin=8,end=7)",
        )

        scoring.mVersionUpdateBegin = 5
        scoring.mVersionUpdateEnd = 5  # settled -> ok
        self.assertIn("scoring=ok(begin=5,end=5)", connector._buffer_state_diagnostics())


class TestConnectPrecondition(unittest.TestCase):
    def test_refuses_when_plugin_buffers_absent(self):
        connector = _make_connector()
        with patch("game_monitor.connectors.lmu.lmu_connector.named_mapping_exists", return_value=False), \
             patch("game_monitor.connectors.lmu.lmu_connector.mmap.mmap") as mock_mmap:
            connected = connector._connect()
        self.assertFalse(connected)
        # Must not have minted a phantom mapping, and stays disconnected.
        mock_mmap.assert_not_called()
        self.assertIsNone(connector._telemetry_map)
        self.assertEqual(connector.get_game_state(), GameState.DISCONNECTED)

    def test_indeterminable_probe_falls_through_to_open(self):
        # Off-Windows the probe returns None; _connect must still attempt the
        # legacy mmap open rather than refuse.
        connector = _make_connector()
        with patch("game_monitor.connectors.lmu.lmu_connector.named_mapping_exists", return_value=None), \
             patch("game_monitor.connectors.lmu.lmu_connector.mmap.mmap",
                   side_effect=OSError("no shared memory")) as mock_mmap:
            connected = connector._connect()
        self.assertFalse(connected)
        mock_mmap.assert_called()  # fell through to the open attempt

    @unittest.skipUnless(sys.platform == "win32", "named mappings are Windows-only")
    def test_named_mapping_exists_detects_presence(self):
        tag = "setup_whisperer_test_mapping_probe"
        self.assertFalse(named_mapping_exists(tag))
        backing = mmap.mmap(-1, 64, tag)
        try:
            self.assertTrue(named_mapping_exists(tag))
        finally:
            backing.close()


class TestSignedSharedMemoryFields(unittest.TestCase):
    def test_invalid_sentinels_read_as_negative(self):
        veh = rF2VehicleScoring()
        veh.mControl = -1
        veh.mSector = -1
        veh.mFinishStatus = -1
        self.assertEqual(veh.mControl, rF2Control.Nobody)
        self.assertEqual(veh.mSector, -1)
        self.assertEqual(veh.mFinishStatus, -1)

    def test_yellow_flag_invalid_sentinel(self):
        info = rF2ScoringInfo()
        info.mYellowFlagState = -1
        self.assertEqual(info.mYellowFlagState, rF2YellowFlagState.Invalid)


class TestTrackLimits(unittest.TestCase):
    """Values from a Daytona Road Course session."""

    @staticmethod
    def _veh(path_lateral: float, track_edge: float, in_pits: int = 0) -> rF2VehicleScoring:
        veh = rF2VehicleScoring()
        veh.mPathLateral = path_lateral
        veh.mTrackEdge = track_edge
        veh.mInPits = in_pits
        return veh

    def test_on_track_within_edges(self):
        self.assertFalse(_exceeds_track_limits(self._veh(-4.6597, -7.4000)))
        self.assertFalse(_exceeds_track_limits(self._veh(3.5741, 4.2420)))

    def test_car_flank_over_the_edge_counts_as_out(self):
        # Centre 1.5 m past a 7 m edge puts the whole car outside.
        self.assertTrue(_exceeds_track_limits(self._veh(-8.5, -7.0)))

    def test_straddling_the_edge_is_still_on_track(self):
        # Centre 0.5 m past the edge leaves the inside wheels on the tarmac.
        self.assertFalse(_exceeds_track_limits(self._veh(7.5, 7.0)))

    def test_garage_stub_edge_does_not_divide_or_flag(self):
        # LMU stops projecting onto the track spline in a garage stall and stubs
        # the edge, once to negative zero. Neither reading is a track-limit call.
        self.assertFalse(_exceeds_track_limits(self._veh(-12.8857, -0.0250, in_pits=1)))
        self.assertFalse(_exceeds_track_limits(self._veh(-0.7562, -0.0, in_pits=1)))

    def test_pit_lane_is_never_a_track_limit_violation(self):
        self.assertFalse(_exceeds_track_limits(self._veh(-14.2432, -16.6840, in_pits=1)))


class TestLocalToWorld(unittest.TestCase):
    def test_row_dot_product(self):
        # world_i = dot(mOri[i], local) per the rF2 header
        axes = (rF2Vec3 * 3)(
            rF2Vec3(0.0, 0.0, 1.0),
            rF2Vec3(0.0, 1.0, 0.0),
            rF2Vec3(-1.0, 0.0, 0.0),
        )
        world = LMUConnector._local_to_world(axes, rF2Vec3(2.0, 3.0, 5.0))
        self.assertAlmostEqual(world.x, 5.0)
        self.assertAlmostEqual(world.y, 3.0)
        self.assertAlmostEqual(world.z, -2.0)


class TestDriverIdentity(unittest.TestCase):
    def test_slot_reuse_invalidated_by_name_bytes(self):
        connector = _make_connector()
        veh = rF2VehicleScoring()
        veh.mID = 3
        ctypes.memmove(veh.mDriverName, b"Alice\0", 6)
        self.assertEqual(connector._get_driver_id(veh), "Alice")
        # Same slot id, new driver (multiplayer slot reuse)
        ctypes.memmove(veh.mDriverName, b"Bobby\0", 6)
        self.assertEqual(connector._get_driver_id(veh), "Bobby")

    def test_is_player_vehicle(self):
        veh = rF2VehicleScoring()
        veh.mIsPlayer = 0
        veh.mControl = rF2Control.Nobody
        self.assertFalse(LMUConnector._is_player_vehicle(veh))
        veh.mControl = rF2Control.Player
        self.assertTrue(LMUConnector._is_player_vehicle(veh))
        veh.mControl = rF2Control.AI
        veh.mIsPlayer = 1
        self.assertTrue(LMUConnector._is_player_vehicle(veh))



def _install_stub_receiver(connector) -> MagicMock:
    """Keep a stub receiver installed across the session-identity reset.

    A new session drops the previous receiver (its registry holds the old
    standings) and rebuilds one in the same tick; constructing a real
    TelemetryReceiver in a unit test would pull in the whole voice/DB stack, so
    re-install the stub instead.
    """
    receiver = MagicMock()
    connector._telemetry_receiver = receiver

    def _recreate(_track_length_m):
        connector._telemetry_receiver = receiver

    connector._maybe_create_telemetry_receiver = MagicMock(side_effect=_recreate)
    return receiver


class TestSessionStatusApi(unittest.TestCase):
    def test_connector_exposes_the_lifecycle_status_not_a_ui_state(self):
        """The connector publishes one lifecycle value that consumers branch on
        directly."""
        self.assertFalse(hasattr(LMUConnector, "get_visualization_state"))
        self.assertTrue(hasattr(LMUConnector, "get_session_status"))


class TestEmptyScoringGuard(unittest.TestCase):
    def test_zero_vehicle_frame_skips_lifecycle(self):
        # During pit/garage transitions LMU briefly publishes a re-initialized
        # scoring buffer (zero vehicles, zeroed clocks). Such a frame must not
        # drive IDLE -> LOADED, rewind detection, or session-key changes.
        connector = _make_connector()
        connector._game_state = GameState.IDLE
        scoring = rF2Scoring()
        scoring.mScoringInfo.mLapDist = 3500.0
        scoring.mScoringInfo.mNumVehicles = 0
        ctypes.memmove(scoring.mScoringInfo.mTrackName, b"Bahrain\0", 8)

        self.assertFalse(connector._process_session(scoring))
        self.assertEqual(connector.get_game_state(), GameState.IDLE)
        self.assertIsNone(connector._session_id)


class TestSessionOverShortCircuitGuard(unittest.TestCase):
    """The unchanged-buffer short-circuit must not fire without a receiver.

    After a session ends the connector rests in IDLE with a null telemetry
    receiver while LMU keeps republishing the finished session at a frozen
    scoring version, so the version short-circuit must also require a receiver.
    """

    @staticmethod
    def _parked_frame() -> rF2Scoring:
        """A republished finished session with the player no longer in it.

        The player's car being absent from the scoring array is what makes the
        lifecycle report a dead session, so _process_session takes the
        not-live early return and never builds a receiver. Vehicles must be
        given a non-player mControl explicitly: a zeroed rF2VehicleScoring has
        mControl == 0 == rF2Control.Player, so default slots would otherwise
        read as the player's own car.
        """
        scoring = rF2Scoring()
        scoring.mVersionUpdateEnd = 42
        scoring.mScoringInfo.mLapDist = 3500.0
        scoring.mScoringInfo.mNumVehicles = 3
        scoring.mScoringInfo.mSession = 10
        scoring.mScoringInfo.mGamePhase = rF2GamePhase.SessionOver
        ctypes.memmove(scoring.mScoringInfo.mTrackName, b"Bahrain\0", 8)
        for i in range(3):
            scoring.mVehicles[i].mID = i + 1
            scoring.mVehicles[i].mControl = rF2Control.AI
        return scoring

    def _parked_connector(self) -> LMUConnector:
        connector = _make_connector()
        connector._game_state = GameState.IDLE
        connector._telemetry_receiver = None
        # An established session whose scoring version has not advanced since
        # the previous tick: every clause of the short-circuit is satisfied
        # EXCEPT the receiver, so this isolates the receiver clause.
        connector._session_id = uuid4()
        connector._last_scoring_version = 42
        return connector

    def test_parked_idle_does_not_short_circuit_into_drivers(self):
        connector = self._parked_connector()

        # Must not short-circuit to True (which would run _process_drivers on a
        # null receiver) and must not raise.
        self.assertFalse(connector._process_session(self._parked_frame()))
        self.assertEqual(connector.get_game_state(), GameState.IDLE)
        self.assertIsNone(connector._telemetry_receiver)

    def test_short_circuit_still_fires_once_a_receiver_exists(self):
        """Positive control: the receiver clause is the only thing holding it.

        Without this, the guard could be satisfied by disabling the
        short-circuit outright and the performance skip would silently die.
        """
        connector = self._parked_connector()
        connector._telemetry_receiver = MagicMock()

        self.assertTrue(connector._process_session(self._parked_frame()))


class TestSessionDetachment(unittest.TestCase):
    """Only the sim ceasing to publish ends a session.

    LMU keeps the scoring buffer mapped and readable after a session is torn
    down, still reporting mGamePhase=GreenFlag with a full field under an
    unchanged session key. mInRealtime is the cockpit flag, not a session flag:
    it reports 0 while the player watches from the monitor or sits in the box.
    Whether the player is in the session is decided from the scoring array;
    where they are sitting is the overlay's business alone.
    """

    @staticmethod
    def _live_scoring(version: int, *, in_realtime: int = 1) -> rF2Scoring:
        scoring = rF2Scoring()
        scoring.mVersionUpdateEnd = version
        scoring.mScoringInfo.mInRealtime = in_realtime
        scoring.mScoringInfo.mNumVehicles = 3
        scoring.mScoringInfo.mSession = 10
        scoring.mScoringInfo.mGamePhase = rF2GamePhase.GreenFlag
        scoring.mScoringInfo.mLapDist = 3500.0
        ctypes.memmove(scoring.mScoringInfo.mTrackName, b"Bahrain\0", 8)
        return scoring

    def _racing_connector(self) -> LMUConnector:
        connector = _make_connector()
        connector._game_state = GameState.ACTIVE
        connector._telemetry_receiver = MagicMock()
        connector._last_session_hash = "Bahrain_10_local"
        return connector

    def test_spectating_from_the_box_never_ends_the_session(self):
        """Leaving the cockpit must NOT idle the app while the sim keeps
        publishing: mInRealtime is the cockpit flag and reads 0 for an entire
        session when the player watches from the monitor or sits in the box.
        Where the player sits drives the overlay and nothing else."""
        connector = self._racing_connector()

        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            # A whole race watched from the box: the cockpit flag never goes up,
            # and the run is 60x longer than the grace window so no amount of
            # patience can be mistaken for the reason it survived.
            for tick in range(300):
                clock.return_value = float(tick)
                self.assertFalse(
                    connector._session_detached(
                        self._live_scoring(version=100 + tick, in_realtime=0)
                    ),
                    f"cockpit flag ended a live session at t={tick}s",
                )
                self.assertEqual(connector.get_game_state(), GameState.ACTIVE)

    def test_stalled_buffer_ends_the_session_even_from_the_cockpit(self):
        """The one signal that ends a session is the buffer, not the player:
        mInRealtime=1 the whole way, so only the frozen scoring version can
        carry the tear-down."""
        connector = self._racing_connector()
        scoring = self._live_scoring(version=100, in_realtime=1)

        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = 1.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = 1.0 + SESSION_DETACHED_GRACE_S
            self.assertTrue(connector._session_detached(scoring))

        self.assertEqual(connector.get_game_state(), GameState.IDLE)

    def test_frozen_scoring_buffer_parks_connector_in_idle(self):
        # The other half of the failure: a torn-down session behind a mapped
        # buffer reads as a successful frame forever, never a read failure.
        connector = self._racing_connector()
        scoring = self._live_scoring(version=100)

        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(scoring))

            # Version never advances again while the player stays "in realtime".
            clock.return_value = 1.0
            self.assertFalse(connector._session_detached(scoring))
            self.assertEqual(connector.get_game_state(), GameState.ACTIVE)

            clock.return_value = 1.0 + SESSION_DETACHED_GRACE_S
            self.assertTrue(connector._session_detached(scoring))

        self.assertEqual(connector.get_game_state(), GameState.IDLE)

    def test_momentary_stall_does_not_end_a_live_session(self):
        # Polling faster than the game publishes is normal: the version repeats
        # constantly and must never be mistaken for a dead session.
        connector = self._racing_connector()

        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            for tick in range(200):
                clock.return_value = tick * 0.02  # 50 Hz poll
                # A fresh frame every 10 ticks -> 5 Hz publish rate.
                version = 100 + tick // 10
                self.assertFalse(
                    connector._session_detached(self._live_scoring(version)),
                    f"live session torn down at tick {tick}",
                )

        self.assertEqual(connector.get_game_state(), GameState.ACTIVE)

    def test_detached_connector_does_not_flicker_back_to_loaded(self):
        # _enter_inactive_state nulls the session-scoped _last_scoring_version.
        # If the gate reused that cursor, the next tick would read as
        # "advancing", re-promote IDLE -> LOADED and tear down again one grace
        # window later, forever.
        connector = self._racing_connector()
        # The buffer freezes with the player still in the cockpit: detachment
        # rests on the version alone, so mInRealtime plays no part in getting
        # here and is not needed to reproduce the flicker.
        scoring = self._live_scoring(version=100)

        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            # Three frames minimum: the first arms the cursor, the second finds
            # it unmoved and opens the grace window, the third outlasts it.
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = 1.0
            self.assertFalse(connector._session_detached(scoring))
            detached_at = 1.0 + SESSION_DETACHED_GRACE_S
            clock.return_value = detached_at
            self.assertTrue(connector._session_detached(scoring))
            self.assertEqual(connector.get_game_state(), GameState.IDLE)

            # Sitting on the menu screen: still detached, still idle, and
            # _process_session keeps skipping the tick.
            for tick in range(50):
                clock.return_value = detached_at + tick
                self.assertTrue(connector._session_detached(scoring))
                self.assertFalse(connector._process_session(scoring))
                self.assertEqual(connector.get_game_state(), GameState.IDLE)

    def test_new_session_resumes_tracking(self):
        connector = self._racing_connector()
        detached = self._live_scoring(version=100)

        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(detached))
            clock.return_value = 1.0
            self.assertFalse(connector._session_detached(detached))
            clock.return_value = 1.0 + SESSION_DETACHED_GRACE_S
            self.assertTrue(connector._session_detached(detached))
            self.assertEqual(connector.get_game_state(), GameState.IDLE)

            # Player loads into a new session: the buffer advances again. That
            # alone re-arms tracking - notably WITHOUT the cockpit flag, since
            # the new session may equally be watched from the box.
            clock.return_value = 2.0 + SESSION_DETACHED_GRACE_S
            self.assertFalse(
                connector._session_detached(self._live_scoring(version=200, in_realtime=0))
            )

        self.assertIsNone(connector._detached_since)


class TestSessionClockRebase(unittest.TestCase):
    """The corroborated-rewind rule lives in SessionLifecycle; LMU applies the
    offset the lifecycle reports so driver-facing session times stay
    continuous."""

    def test_reported_rebase_is_applied_to_the_clock_offset(self):
        connector = _make_connector()
        connector._game_state = GameState.LOADED
        _install_stub_receiver(connector)
        connector.emit_session = MagicMock()
        connector.emit_weather = MagicMock()
        connector._build_driver_roster = MagicMock(return_value=[])
        connector._extract_player_info_from_scoring = MagicMock(
            return_value=("Lorenzo", "Ford Mustang LMGT3", "GT3")
        )

        def scoring_at(version: int, clock: float, laps: int) -> rF2Scoring:
            scoring = _scoring_with_completed_laps(laps)
            scoring.mVersionUpdateEnd = version
            info = scoring.mScoringInfo
            info.mSession = 1
            info.mGamePhase = rF2GamePhase.GreenFlag
            info.mInRealtime = 1
            info.mLapDist = 5160.0
            info.mMaxLaps = 2147483647
            info.mCurrentET = clock
            ctypes.memmove(info.mTrackName, b"Bahrain\0", 8)
            return scoring

        connector._process_session(scoring_at(1, 916.6, 8))
        connector._process_session(scoring_at(2, 0.0, 8))

        self.assertAlmostEqual(connector._session_clock_offset_s, 916.6)
        self.assertEqual(connector.get_game_state(), GameState.LOADED)


class TestCarCatalog(unittest.TestCase):
    """Livery -> package -> car name, with the sim answering the first arrow.

    The strings are real display names, .VEH paths and package folders from a
    /rest/race/car response.
    """

    CATALOG = {
        "Vista AF Corse 2026 #21:WEC": "Ferrari_296GT3_2023",
        "Vista AF Corse 2025 #21:LM": "Ferrari_296GT3_2023",
        "United Autosports 2025 #23:ELMS": "McLaren_720sGT3Evo_2023",
        "United Autosports 2025 #23:LM": "Oreca_07_LM_2023",
        "Rebellion Racing #1:XX": "Rebellion_R13_2020",
    }

    def setUp(self):
        self.catalog = car_mapping.CarCatalog(dict(self.CATALOG))

    def test_a_livery_is_named_by_the_package_behind_it(self):
        self.assertEqual(
            self.catalog.car_name("Vista AF Corse 2026 #21:WEC"), "Ferrari 296 LMGT3"
        )

    def test_seasons_of_one_package_pool_under_one_name(self):
        """The 2026 Ferraris are labelled "296 LMGT3 Evo" by the sim's UI while
        sharing Ferrari_296GT3_2023 with the 2025 cars. Keying on the label
        would split one car's reference laps across two buckets."""
        self.assertEqual(
            self.catalog.car_name("Vista AF Corse 2026 #21:WEC"),
            self.catalog.car_name("Vista AF Corse 2025 #21:LM"),
        )

    def test_one_number_can_be_two_cars_in_one_season(self):
        """United Autosports ran #23 as an Oreca 07 at Le Mans and a McLaren
        720S in ELMS; team-and-number alone cannot identify the car."""
        self.assertEqual(
            self.catalog.car_name("United Autosports 2025 #23:LM"), "Oreca 07"
        )
        self.assertEqual(
            self.catalog.car_name("United Autosports 2025 #23:ELMS"),
            "McLaren 720S LMGT3 Evo",
        )

    def test_a_package_with_no_name_is_reported_once_by_package(self):
        """A car this build has never heard of. The warning has to name the
        package, because that is what somebody has to add a row for."""
        with self.assertLogs(car_mapping.logger, level="WARNING") as logs:
            self.assertEqual(
                self.catalog.car_name("Rebellion Racing #1:XX"), car_mapping.UNKNOWN_CAR
            )
            self.assertEqual(
                self.catalog.car_name("Rebellion Racing #1:XX"), car_mapping.UNKNOWN_CAR
            )

        self.assertEqual(len(logs.output), 1)
        self.assertIn("Rebellion_R13_2020", logs.output[0])

    def test_a_livery_the_sim_did_not_list_is_reported_once(self):
        with self.assertLogs(car_mapping.logger, level="WARNING") as logs:
            self.assertEqual(self.catalog.car_name("Nobody #0"), car_mapping.UNKNOWN_CAR)
            self.assertEqual(self.catalog.car_name("Nobody #0"), car_mapping.UNKNOWN_CAR)

        self.assertEqual(len(logs.output), 1)
        self.assertIn("Nobody #0", logs.output[0])

    def test_start_defers_until_the_sim_serves_its_content_list(self):
        """The REST server comes up a moment after the game process does, and
        the process is what makes the manager build a connector at all. Starting
        without the catalogue would poll while naming every car "Unknown" and
        cache that until the driver pitted, so not starting and being retried
        loses nothing.
        """
        connector = LMUConnector(MagicMock(spec=VoiceClient))

        with patch(
            "game_monitor.connectors.lmu.lmu_connector.fetch_installed_cars",
            return_value=None,
        ):
            connector.start()

        self.assertFalse(connector.is_running())

    def test_start_reads_the_catalogue_once(self):
        connector = LMUConnector(MagicMock(spec=VoiceClient))
        payload = [{
            "displayProperties": {"displayName": "Ford Team #1:WEC"},
            "vehFile": r"x\Vehicles\Ford_Mustang_GT3_2024\1.19\a.VEH",
        }]

        with patch(
            "game_monitor.connectors.lmu.lmu_connector.fetch_installed_cars",
            return_value=payload,
        ) as fetch, patch.object(LMUConnector, "_run"):
            connector.start()
            connector.start()

        self.addCleanup(connector.stop)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(
            connector._car_catalog.car_name("Ford Team #1:WEC"), "Ford Mustang LMGT3"
        )

    def test_every_name_is_one_the_stored_laps_already_use(self):
        """Two packages may share a name — one car shipped twice — but a name
        must never differ only by whitespace or case from another, which is how
        a rename hides as a duplicate and splits a car's history."""
        names = list(car_mapping._CAR_NAME_BY_PACKAGE.values())
        folded = [name.strip().casefold() for name in names]
        for name in names:
            self.assertEqual(name, name.strip())
            self.assertEqual(
                folded.count(name.strip().casefold()),
                names.count(name),
                f"{name!r} has a case- or space-only twin",
            )


class TestRaceLengthDiagnostics(unittest.TestCase):
    """The race-length diagnostic logs the driving scoring fields every frame;
    duplicate collapsing in the log handler (see DuplicateCollapsingHandler)
    relies on identical state producing byte-identical lines."""

    LOGGER = "game_monitor.connectors.lmu.lmu_connector"

    @staticmethod
    def _info(**overrides) -> rF2ScoringInfo:
        info = rF2ScoringInfo()
        info.mSession = 10
        info.mGamePhase = rF2GamePhase.Garage
        info.mMaxLaps = 2147483647
        info.mEndET = 0.0
        info.mNumVehicles = 3
        for name, value in overrides.items():
            setattr(info, name, value)
        return info

    def _diag_line(self, info: rF2ScoringInfo) -> str:
        conn = _make_connector()
        with self.assertLogs(self.LOGGER, level="INFO") as logs:
            conn._log_race_length_diagnostics(info)
        self.assertEqual(len(logs.records), 1)
        return logs.records[0].getMessage()

    def test_logs_every_race_length_field(self):
        line = self._diag_line(self._info())
        for name in LMUConnector._RACE_LENGTH_DIAG_FIELDS:
            self.assertIn(name, line)

    def test_identical_frames_produce_identical_lines(self):
        self.assertEqual(self._diag_line(self._info()), self._diag_line(self._info()))

    def test_changed_field_produces_distinct_line_with_new_value(self):
        idle = self._diag_line(self._info())
        loaded = self._diag_line(self._info(mMaxLaps=30))
        self.assertNotEqual(idle, loaded)
        self.assertIn("'mMaxLaps': 30", loaded)


class TestRaceLengthResolution(unittest.TestCase):
    """CREDIBILITY of mEndET decides the source, not which stage we are in.

    mEndET is garbage for most of a session's life (grid-walk end values,
    INT32_MIN through the formation lap, "now" during Countdown), so a credible
    reading - MIN_SESSION_TOTAL_SECONDS <= mEndET < NO_END_TIME_SENTINEL_S -
    wins, and anything else falls back to the REST lookup at every stage.
    """

    @staticmethod
    def _info(**overrides) -> rF2ScoringInfo:
        info = rF2ScoringInfo()
        info.mSession = 10
        info.mGamePhase = rF2GamePhase.Garage
        info.mMaxLaps = 2147483647
        info.mEndET = 62.0
        info.mCurrentET = 51.8
        for name, value in overrides.items():
            setattr(info, name, value)
        return info

    def test_pre_race_uses_rest_length(self):
        conn = _make_connector()
        conn._race_length_probe = MagicMock()
        conn._race_length_probe.poll.return_value = 1800.0
        race_type, total, progress, remaining = conn._resolve_race_length(
            self._info(), SessionStatus.PRE_RACE
        )
        self.assertEqual(
            (race_type, total, progress, remaining),
            (RaceType.TIME, 1800.0, 0.0, 1800.0),
        )

    def test_pre_race_without_rest_reports_unknown_length(self):
        conn = _make_connector()
        conn._race_length_probe = MagicMock()
        conn._race_length_probe.poll.return_value = None
        race_type, total, progress, remaining = conn._resolve_race_length(
            self._info(), SessionStatus.PRE_RACE
        )
        self.assertEqual((race_type, total, progress, remaining), (RaceType.TIME, None, 0.0, None))

    def test_green_flag_uses_scoring_end_time(self):
        conn = _make_connector()
        info = self._info(mGamePhase=rF2GamePhase.GreenFlag, mEndET=1939.0, mCurrentET=139.2)
        race_type, total, progress, remaining = conn._resolve_race_length(info, SessionStatus.RACE)
        self.assertEqual((race_type, total), (RaceType.TIME, 1939.0))
        self.assertAlmostEqual(progress, 139.2, places=3)
        self.assertAlmostEqual(remaining, 1799.8, places=3)

    def test_running_session_prefers_a_credible_scoring_end_time(self):
        """A running stage with a credible mEndET must ignore the REST answer.

        Running stages may consult REST - the probe is non-blocking - but the
        SCORING value wins whenever it is credible, because it tracks
        mid-session changes.
        """
        conn = _make_connector()
        conn._race_length_probe = MagicMock()
        # A REST answer that disagrees loudly, so preferring it would show.
        conn._race_length_probe.poll.return_value = 9999.0
        info = self._info(mSession=1, mEndET=3600.0, mCurrentET=600.0)
        race_type, total, progress, remaining = conn._resolve_race_length(
            info, SessionStatus.PRACTICE
        )
        self.assertEqual((race_type, total), (RaceType.TIME, 3600.0))
        self.assertAlmostEqual(progress, 600.0, places=3)
        self.assertAlmostEqual(remaining, 3000.0, places=3)

    def test_formation_lap_sentinel_falls_back_to_rest(self):
        """The formation lap is RUNNING, and publishes mEndET = INT32_MIN; a
        running stage with an incredible end time must fall back to REST."""
        conn = _make_connector()
        conn._race_length_probe = MagicMock()
        conn._race_length_probe.poll.return_value = 2400.0
        info = self._info(
            mGamePhase=rF2GamePhase.Formation, mEndET=-2147483648.0, mCurrentET=12.0
        )
        race_type, total, progress, remaining = conn._resolve_race_length(info, SessionStatus.RACE)
        self.assertEqual((race_type, total), (RaceType.TIME, 2400.0))
        self.assertAlmostEqual(progress, 12.0, places=3)
        # A negative end time yields no meaningful countdown, not a negative one.
        self.assertIsNone(remaining)

    def test_end_time_below_the_credible_floor_falls_back_to_rest(self):
        """Leftovers from the preamble are short, not sentinel-shaped: the
        grid-walk end time (tens of seconds) is finite and positive, so only the
        MIN_SESSION_TOTAL_SECONDS floor rejects it."""
        conn = _make_connector()
        conn._race_length_probe = MagicMock()
        conn._race_length_probe.poll.return_value = 2400.0
        info = self._info(mEndET=MIN_SESSION_TOTAL_SECONDS - 1.0, mCurrentET=10.0)
        _, total, _, _ = conn._resolve_race_length(info, SessionStatus.RACE)
        self.assertEqual(total, 2400.0)

    def test_race_length_is_continuous_from_pre_race_to_the_green_flag(self):
        """The length must never collapse mid-start: walk the real sequence
        from PreRace through the green flag and assert one unbroken length."""
        conn = _make_connector()
        conn._race_length_probe = MagicMock()
        conn._race_length_probe.poll.return_value = 2400.0

        stages = [
            # (status, mGamePhase, mEndET, mCurrentET)
            (SessionStatus.PRE_RACE, rF2GamePhase.Garage, 62.0, 51.8),
            (SessionStatus.PRE_RACE, rF2GamePhase.GridWalk, 62.0, 58.0),
            # Under way, and the sim has not published an end time yet.
            (SessionStatus.RACE, rF2GamePhase.Formation, -2147483648.0, 12.0),
            (SessionStatus.RACE, rF2GamePhase.Countdown, -2147483648.0, 55.0),
            # Green: scoring finally carries a credible end time and takes over.
            (SessionStatus.RACE, rF2GamePhase.GreenFlag, 2400.0, 0.5),
            (SessionStatus.RACE, rF2GamePhase.GreenFlag, 2400.0, 900.0),
        ]
        for status, phase, end_et, current_et in stages:
            info = self._info(mGamePhase=phase, mEndET=end_et, mCurrentET=current_et)
            race_type, total, _, _ = conn._resolve_race_length(info, status)
            self.assertEqual(race_type, RaceType.TIME)
            self.assertEqual(
                total, 2400.0,
                f"race length broke at {status.name}/{phase} (mEndET={end_et})",
            )

    def test_lap_race_uses_max_laps(self):
        conn = _make_connector()
        info = self._info(mMaxLaps=30, mGamePhase=rF2GamePhase.GreenFlag)
        race_type, total, progress, _ = conn._resolve_race_length(info, SessionStatus.RACE)
        self.assertEqual((race_type, total, progress), (RaceType.LAP, 30.0, 0.0))

    def test_connector_starts_with_a_real_probe(self):
        # The probe owns the off-thread fetch; the connector must not do an
        # inline blocking lookup on the tracking thread.
        self.assertIsInstance(_make_connector()._race_length_probe, ScheduledSessionLengthProbe)


class TestPreRaceGridWindow(unittest.TestCase):
    """Sitting in the box before the start is the only moment starting fuel
    and tyres can still be chosen, so every pre-start race frame must map to a
    pre-start stage rather than ENDED."""

    @staticmethod
    def _garage_race_scoring(version: int = 5, phase=rF2GamePhase.Garage) -> rF2Scoring:
        scoring = rF2Scoring()
        scoring.mVersionUpdateEnd = version
        info = scoring.mScoringInfo
        info.mSession = 10
        info.mGamePhase = phase
        info.mInRealtime = 0  # in the box, not driving
        info.mLapDist = 5160.0
        info.mNumVehicles = 2
        info.mMaxLaps = 2147483647
        info.mEndET = 62.0  # grid-walk leftover: must not be trusted
        info.mCurrentET = 51.8
        ctypes.memmove(info.mTrackName, b"Bahrain\0", 8)
        return scoring

    def _loaded_connector(self) -> LMUConnector:
        connector = _make_connector()
        connector._game_state = GameState.LOADED
        _install_stub_receiver(connector)
        connector._race_length_probe = MagicMock()
        connector._race_length_probe.poll.return_value = 1800.0
        connector.emit_session = MagicMock()
        connector.emit_weather = MagicMock()
        connector._build_driver_roster = MagicMock(return_value=[])
        connector._extract_player_info_from_scoring = MagicMock(
            return_value=("Lorenzo", "Ford Mustang LMGT3", "GT3")
        )
        return connector

    def test_garage_race_frame_emits_pre_race_with_the_rest_length(self):
        connector = self._loaded_connector()
        # First frame establishes the session, which mints a fresh REST probe
        # (event settings can change between sessions).
        self.assertTrue(connector._process_session(self._garage_race_scoring(version=5)))
        connector._race_length_probe = MagicMock()
        connector._race_length_probe.poll.return_value = 1800.0
        self.assertTrue(connector._process_session(self._garage_race_scoring(version=6)))
        session = connector.emit_session.call_args[0][0]
        self.assertEqual(session.session_type, SessionType.RACE)
        self.assertEqual(session.status, SessionStatus.PRE_RACE)
        # The grid is not under a full-course yellow, so the pre-race frame
        # carries no flag: keeping the frame alive is the lifecycle stage's
        # job, never a fabricated yellow.
        self.assertEqual(session.flag, SessionFlag.NONE)
        self.assertEqual(session.race_type, RaceType.TIME)
        self.assertEqual(session.session_total, 1800.0)
        self.assertEqual(session.session_progress, 0.0)

    def test_emitted_without_player_telemetry(self):
        # The grid strategy is built from stored lap history, so it must not
        # wait for player frames that only start once the car is live.
        connector = self._loaded_connector()
        connector._process_session(self._garage_race_scoring())
        self.assertIsNone(connector.emit_session.call_args[0][1])

    def test_unknown_race_length_is_absence_not_an_error(self):
        """The REST probe returns None on its FIRST poll by contract, so the
        very first frame of every pre-race window has no length; that absence
        is not an error."""
        connector = self._loaded_connector()
        connector._race_length_probe = MagicMock()
        connector._race_length_probe.poll.return_value = None
        self.assertTrue(connector._process_session(self._garage_race_scoring()))
        session = connector.emit_session.call_args[0][0]
        self.assertEqual(session.status, SessionStatus.PRE_RACE)
        self.assertIsNone(session.session_total)

    def _emitted_after_two_frames(self, stated):
        """The session LMU emits once the cars-collide probe has said ``stated``
        (None while unread or with REST off)."""
        connector = self._loaded_connector()
        connector._process_session(self._garage_race_scoring(version=5))
        connector._cars_collide_probe = MagicMock()
        connector._cars_collide_probe.poll.return_value = stated
        self.assertTrue(connector._process_session(self._garage_race_scoring(version=6)))
        return connector, connector.emit_session.call_args[0][0]

    def test_the_games_answer_that_cars_are_ghosts_is_the_session_answer(self):
        _, session = self._emitted_after_two_frames(stated=False)

        self.assertFalse(session.cars_collide)

    def test_with_rest_off_the_cars_are_solid_and_the_session_still_emits(self):
        _, session = self._emitted_after_two_frames(stated=None)
        self.assertTrue(session.cars_collide)

    def test_pre_start_race_survives_mInRealtime_zero(self):
        connector = self._loaded_connector()
        scoring = self._garage_race_scoring(version=1)
        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = SESSION_DETACHED_GRACE_S + 1.0
            scoring.mVersionUpdateEnd = 2
            self.assertFalse(connector._session_detached(scoring))
        self.assertEqual(connector.get_game_state(), GameState.LOADED)

    def test_pre_start_race_still_detaches_when_the_buffer_stalls(self):
        connector = self._loaded_connector()
        scoring = self._garage_race_scoring(version=9)
        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = 1.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = SESSION_DETACHED_GRACE_S + 2.0
            self.assertTrue(connector._session_detached(scoring))
        self.assertEqual(connector.get_game_state(), GameState.IDLE)

    def test_pre_practice_is_a_real_state(self):
        """Practice and qualifying garage frames map to PRE_PRACTICE and
        PRE_QUALIFYING rather than a terminal phase, so those stages exist as
        data and the session is tracked from the garage onwards."""
        connector = self._loaded_connector()
        scoring = self._garage_race_scoring()
        scoring.mScoringInfo.mSession = 1  # practice
        self.assertTrue(connector._process_session(scoring))
        session = connector.emit_session.call_args[0][0]
        self.assertEqual(session.status, SessionStatus.PRE_PRACTICE)

    def test_pre_qualifying_is_a_real_state(self):
        connector = self._loaded_connector()
        scoring = self._garage_race_scoring()
        scoring.mScoringInfo.mSession = 5  # qualifying
        self.assertTrue(connector._process_session(scoring))
        session = connector.emit_session.call_args[0][0]
        self.assertEqual(session.status, SessionStatus.PRE_QUALIFYING)

    def test_pre_practice_survives_mInRealtime_zero(self):
        """The cockpit-liveness exemption covers every discipline, so a practice
        garage survives the detach grace instead of tearing down to IDLE."""
        connector = self._loaded_connector()
        scoring = self._garage_race_scoring(version=1)
        scoring.mScoringInfo.mSession = 1
        with patch("game_monitor.connectors.lmu.lmu_connector.time.perf_counter") as clock:
            clock.return_value = 0.0
            self.assertFalse(connector._session_detached(scoring))
            clock.return_value = SESSION_DETACHED_GRACE_S + 1.0
            scoring.mVersionUpdateEnd = 2
            self.assertFalse(connector._session_detached(scoring))
        self.assertEqual(connector.get_game_state(), GameState.LOADED)

    def test_formation_is_running_not_pre(self):
        # By the formation lap the car is under way: a mid-race replan, not a
        # grid strategy, and the cockpit-liveness gate applies again.
        connector = self._loaded_connector()
        scoring = self._garage_race_scoring(phase=rF2GamePhase.Formation)
        scoring.mScoringInfo.mInRealtime = 1
        connector._process_session(scoring)
        session = connector.emit_session.call_args[0][0]
        self.assertEqual(session.status, SessionStatus.RACE)
        self.assertEqual(session.flag, SessionFlag.YELLOW)


class TestSessionOverCheckeredPhase(unittest.TestCase):
    """LMU raises SessionOver the moment the leader finishes while the player
    is still racing to the flag; the deferral window must emit CHECKERED
    (non-terminal, overlay stays alive), not COMPETITION_ENDED (which
    collapses visualization to IDLE)."""

    def test_deferral_window_emits_checkered(self):
        connector = _make_connector()
        connector._game_state = GameState.ACTIVE
        _install_stub_receiver(connector)
        player = MagicMock()
        player.lap_number = 16
        player.wheel_compounds = [MagicMock()] * 4
        connector._last_player_telemetry = player
        connector.emit_session = MagicMock()
        connector.emit_weather = MagicMock()
        connector._build_driver_roster = MagicMock(return_value=[])
        connector._extract_player_info_from_scoring = MagicMock(
            return_value=("Lorenzo", "Ford Mustang LMGT3", "GT3")
        )

        scoring = rF2Scoring()
        scoring.mVersionUpdateEnd = 7
        info = scoring.mScoringInfo
        info.mInRealtime = 1
        info.mLapDist = 5160.0
        info.mNumVehicles = 3
        info.mSession = 10
        info.mGamePhase = rF2GamePhase.SessionOver
        info.mMaxLaps = 2147483647
        info.mEndET = 1939.0
        info.mCurrentET = 1991.6
        ctypes.memmove(info.mTrackName, b"Bahrain\0", 8)

        self.assertTrue(connector._process_session(scoring))
        emitted = connector.emit_session.call_args[0][0]
        self.assertEqual(emitted.status, SessionStatus.RACE_CHECKERED)
        # LIVE, deliberately: telemetry, the overlay, lap recording and stint
        # close-out all stay alive while the player runs to the flag.
        self.assertTrue(emitted.status.is_live)
        self.assertTrue(emitted.status.is_checkered)


if __name__ == "__main__":
    unittest.main()


class TestGamePhaseMapping(unittest.TestCase):
    """mGamePhase is a raw c_ubyte from another process. The whole acceptance of
    that risk is concentrated in these two mappings."""

    def setUp(self):
        self.connector = _make_connector()

    def test_pre_start_phases_are_not_started_for_every_discipline(self):
        """PRE_PRACTICE and PRE_QUALIFYING exist for every discipline, not
        just RACE."""
        for phase in (
            rF2GamePhase.Garage,
            rF2GamePhase.WarmUp,
            rF2GamePhase.GridWalk,
            rF2GamePhase.Countdown,
        ):
            self.assertEqual(self.connector._map_run_state(phase), SessionRunState.NOT_STARTED)

    def test_running_phases(self):
        for phase in (
            rF2GamePhase.Formation,
            rF2GamePhase.GreenFlag,
            rF2GamePhase.FullCourseYellow,
            rF2GamePhase.SessionStopped,
        ):
            self.assertEqual(self.connector._map_run_state(phase), SessionRunState.RUNNING)

    def test_session_over_is_finished(self):
        self.assertEqual(
            self.connector._map_run_state(rF2GamePhase.SessionOver), SessionRunState.FINISHED
        )

    def test_paused_holds_the_stage(self):
        """A pause carries no lifecycle information. Returning a stage here
        would let a pause destroy the session's stage for its duration."""
        self.assertIsNone(self.connector._map_run_state(rF2GamePhase.PausedOrHeartbeat))

    def test_unknown_phase_raises(self):
        for phase in (10, 42, 255):
            with self.assertRaises(ValueError):
                self.connector._map_run_state(phase)

    def test_flags(self):
        m = self.connector._map_flag
        self.assertEqual(m(rF2GamePhase.Garage, 0), SessionFlag.NONE)
        self.assertEqual(m(rF2GamePhase.Countdown, 0), SessionFlag.NONE)
        self.assertEqual(m(rF2GamePhase.Formation, 0), SessionFlag.YELLOW)
        self.assertEqual(m(rF2GamePhase.GreenFlag, 0), SessionFlag.GREEN)
        self.assertEqual(m(rF2GamePhase.GreenFlag, 3), SessionFlag.YELLOW)
        self.assertEqual(m(rF2GamePhase.FullCourseYellow, 0), SessionFlag.YELLOW)
        self.assertEqual(m(rF2GamePhase.SessionStopped, 0), SessionFlag.RED)
        self.assertEqual(m(rF2GamePhase.SessionOver, 0), SessionFlag.NONE)
        self.assertEqual(m(rF2GamePhase.PausedOrHeartbeat, 0), SessionFlag.PAUSED)

    def test_unmapped_session_index_raises(self):
        """An unmapped session index raises: a silent `return PRACTICE` fallback
        would quietly coach a race as a practice session."""
        for idx in (14, 99, 255):
            with self.assertRaises(ValueError):
                self.connector._map_session_type(idx)


class TestObservedPlayerLapNumber(unittest.TestCase):
    """player_lap_number must mean LAPS COMPLETED and nothing else.

    telemetry mLapNumber is the lap being RUN, one higher than scoring
    mTotalLaps; the field must not flip meaning when player telemetry arrives.
    """

    @staticmethod
    def _scoring(total_laps: int) -> rF2Scoring:
        scoring = rF2Scoring()
        info = scoring.mScoringInfo
        info.mNumVehicles = 1
        info.mSession = 10
        info.mGamePhase = rF2GamePhase.GreenFlag
        info.mLapDist = 5160.0
        ctypes.memmove(info.mTrackName, b"Bahrain\0", 8)
        veh = scoring.mVehicles[0]
        veh.mID = 0
        veh.mPlace = 1
        veh.mTotalLaps = total_laps
        veh.mIsPlayer = 1
        veh.mControl = rF2Control.Player
        ctypes.memmove(veh.mDriverName, b"Lorenzo\0", 8)
        return scoring

    def test_reports_completed_laps_before_any_player_telemetry(self):
        connector = _make_connector()
        self.assertEqual(connector._build_observation(self._scoring(4)).player_lap_number, 4)

    def test_ingested_player_telemetry_does_not_shift_the_meaning_by_one(self):
        connector = _make_connector()
        # Telemetry reports the lap being RUN: one higher than laps completed.
        connector._last_player_telemetry = MagicMock(lap_number=5)
        self.assertEqual(connector._build_observation(self._scoring(4)).player_lap_number, 4)


class TestCompletedLapTime(unittest.TestCase):
    """A completed lap is timed from the telemetry lap starts, never scoring.

    Scoring's mLastLapTime lags the telemetry lap number by a scoring tick, so
    at the lap change it still names the lap before; the gap between telemetry
    lap starts matches the sim's own lap time.
    """

    def test_the_first_frame_times_nothing(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        self.assertFalse(cache.observe_lap(4, 1000.0, 1030.0).moved_on)
        self.assertIsNone(cache.previous_lap_time_s)

    def test_moving_on_one_lap_times_it_from_the_two_lap_starts(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(4, 1000.0, 1030.0)
        cache.observe_lap(4, 1000.0, 1060.0)
        self.assertTrue(cache.observe_lap(5, 1081.678, 1081.7).moved_on)
        self.assertAlmostEqual(cache.previous_lap_time_s, 81.678)

    def test_the_time_is_carried_through_the_next_lap(self):
        # A lap change the tracking layer only sees on a later frame still
        # finds the right time on that frame.
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(4, 1000.0, 1080.0)
        cache.observe_lap(5, 1081.678, 1081.7)
        self.assertFalse(cache.observe_lap(5, 1081.678, 1081.72).moved_on)
        self.assertAlmostEqual(cache.previous_lap_time_s, 81.678)

    def test_a_lap_joined_midway_is_still_timed_in_full(self):
        # The lap start is published on every frame, so a lap first seen
        # halfway round still has its true start.
        cache = _DriverRuntimeCache(vehicle_id=1)
        self.assertAlmostEqual(cache.observe_lap(4, 1000.0, 1040.0).time_into_lap_s, 40.0)
        cache.observe_lap(5, 1080.5, 1080.6)
        self.assertAlmostEqual(cache.previous_lap_time_s, 80.5)

    def test_a_jump_in_lap_number_is_not_a_lap(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(4, 1000.0, 1000.1)
        cache.observe_lap(5, 1080.0, 1080.1)
        cache.observe_lap(7, 1300.0, 1300.1)
        self.assertIsNone(cache.previous_lap_time_s)

    def test_a_lap_start_that_goes_back_is_not_a_lap(self):
        # A return to the garage rebases the sim clock.
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(4, 1000.0, 1000.1)
        cache.observe_lap(5, 12.0, 12.1)
        self.assertIsNone(cache.previous_lap_time_s)


class TestUntimedLap(unittest.TestCase):
    """A lap LMU never timed publishes a lap start that is not positive.

    Other drivers' first lap after joining reads mLapStartET 0.0 and an out-lap
    reads -1.0; taken as a start, that lap would read as tens of minutes long
    on both the completed-lap time and the running delta clock.
    """

    def test_the_players_lap_out_of_the_pits_is_untimed_too(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        self.assertEqual(cache.observe_lap(0, -1.0, 5484.02).time_into_lap_s, 0.0)
        self.assertAlmostEqual(cache.observe_lap(0, -1.0, 5494.02).time_into_lap_s, 10.0)
        cache.observe_lap(1, 5570.4, 5570.42)
        self.assertIsNone(cache.previous_lap_time_s)

    def test_finishing_it_times_nothing(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(0, 0.0, 4100.0)
        cache.observe_lap(1, 4118.52, 4118.54)
        self.assertIsNone(cache.previous_lap_time_s)

    def test_its_clock_runs_from_the_first_frame_seen_of_it(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        self.assertEqual(cache.observe_lap(0, 0.0, 4100.0).time_into_lap_s, 0.0)
        self.assertAlmostEqual(cache.observe_lap(0, 0.0, 4110.0).time_into_lap_s, 10.0)

    def test_the_lap_after_it_runs_on_its_own_start(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(0, 0.0, 4100.0)
        self.assertAlmostEqual(cache.observe_lap(1, 4118.52, 4120.52).time_into_lap_s, 2.0)
        cache.observe_lap(2, 4200.0, 4200.1)
        self.assertAlmostEqual(cache.previous_lap_time_s, 81.48)

    def test_a_new_untimed_lap_restarts_the_clock(self):
        cache = _DriverRuntimeCache(vehicle_id=1)
        cache.observe_lap(0, 0.0, 4100.0)
        self.assertEqual(cache.observe_lap(1, 0.0, 4200.0).time_into_lap_s, 0.0)


def _player_buffers(
    version: int,
    *,
    lap: int,
    lap_start_et: float,
    elapsed: float,
    scoring_last_lap_time: float = 0.0,
    forward_speed_ms: float = 0.0,
    position_z: float = 0.0,
) -> tuple[rF2Scoring, rF2Telemetry]:
    """One tick of the two buffers, holding only the player's car, pointing down world -z."""
    scoring = rF2Scoring()
    scoring.mScoringInfo.mNumVehicles = 1
    scoring.mScoringInfo.mLapDist = 4080.0
    veh = scoring.mVehicles[0]
    veh.mID = 7
    veh.mControl = rF2Control.Player
    veh.mLastLapTime = scoring_last_lap_time
    veh.mLapDist = 10.0
    ctypes.memmove(veh.mDriverName, b"Lorenzo\0", 8)
    ctypes.memmove(veh.mVehicleClass, b"GT3\0", 4)
    ctypes.memmove(veh.mVehicleName, b"Ford Mustang LMGT3\0", 19)
    telemetry = rF2Telemetry()
    telemetry.mVersionUpdateEnd = version
    telemetry.mNumVehicles = 1
    t_veh = telemetry.mVehicles[0]
    t_veh.mID = 7
    t_veh.mLapNumber = lap
    t_veh.mLapStartET = lap_start_et
    t_veh.mElapsedTime = elapsed
    t_veh.mOri[0].x = t_veh.mOri[1].y = t_veh.mOri[2].z = 1.0
    # rF2 local forward is -z.
    t_veh.mLocalVel.z = -forward_speed_ms
    t_veh.mPos.z = position_z
    ctypes.memmove(t_veh.mFrontTireCompoundName, b"Medium\0", 7)
    ctypes.memmove(t_veh.mRearTireCompoundName, b"Medium\0", 7)
    return scoring, telemetry


class TestPlayerSpeedIsTheSims(unittest.TestCase):
    """Every player frame is handed over at the speed the sim gives it, whatever frames came before."""

    def setUp(self):
        self.connector = _make_connector()
        self.connector._game_state = GameState.ACTIVE
        receiver = _install_stub_receiver(self.connector)
        receiver.registry.get.return_value = None
        self.frames = []
        receiver.get_ongoing_lap.side_effect = self._ongoing_lap
        self.connector._ingest_player_frame = MagicMock(side_effect=self._hand_over)

    def _hand_over(self, **kw) -> None:
        self.frames.append(kw["telemetry"])

    def _ongoing_lap(self, driver_id):
        return MagicMock(latest_frame=self.frames[-1]) if self.frames else None

    def test_a_frame_that_hardly_moved_hides_none_of_the_frames_after_it(self):
        # A hitch: the clock runs on for a second while the car barely moves.
        ticks = ((1000.0, 45.0, 0.0), (1001.08, 45.0, -3.2), (1001.1, 45.0, -4.1), (1001.12, 45.0, -5.0))
        for version, (elapsed, speed_ms, position_z) in enumerate(ticks, start=1):
            scoring, telemetry = _player_buffers(
                version,
                lap=3,
                lap_start_et=990.0,
                elapsed=elapsed,
                forward_speed_ms=speed_ms,
                position_z=position_z,
            )
            self.connector._process_drivers(scoring, telemetry)

        self.assertEqual([frame.session_time_s for frame in self.frames], [elapsed for elapsed, _, _ in ticks])
        for frame in self.frames:
            self.assertAlmostEqual(frame.speed_kph, 162.0)
            self.assertAlmostEqual(frame.velocity_z, -45.0)


class TestCompletedLapTimeReachesTheLap(unittest.TestCase):
    """The lap change hands the tracking layer the time of the lap it closes."""

    def setUp(self):
        self.connector = _make_connector()
        self.connector._game_state = GameState.ACTIVE
        receiver = _install_stub_receiver(self.connector)
        receiver.registry.get.return_value = None
        receiver.get_ongoing_lap.return_value = None
        self.handed_over = []
        self.lap_clocks_ms = []
        self.connector._ingest_player_frame = MagicMock(side_effect=self._hand_over)
        self.version = 0

    def _hand_over(self, **kw) -> None:
        self.handed_over.append((kw["telemetry"].lap_number, kw["lap_time_seconds"]))
        self.lap_clocks_ms.append(kw["telemetry"].time_from_lap_start_ms)

    def _tick(self, lap: int, lap_start_et: float, elapsed: float, scoring_last_lap_time: float) -> None:
        self.version += 1
        scoring, telemetry = _player_buffers(
            self.version,
            lap=lap,
            lap_start_et=lap_start_et,
            elapsed=elapsed,
            scoring_last_lap_time=scoring_last_lap_time,
        )
        self.connector._process_drivers(scoring, telemetry)

    def test_scoring_still_naming_the_lap_before_does_not_reach_the_lap(self):
        self._tick(lap=4, lap_start_et=1000.0, elapsed=1080.0, scoring_last_lap_time=79.9)
        self._tick(lap=5, lap_start_et=1081.678, elapsed=1081.7, scoring_last_lap_time=79.9)
        self._tick(lap=5, lap_start_et=1081.678, elapsed=1081.72, scoring_last_lap_time=81.678)
        self.assertEqual([lap for lap, _ in self.handed_over], [4, 5, 5])
        self.assertIsNone(self.handed_over[0][1])
        self.assertAlmostEqual(self.handed_over[1][1], 81.678, places=6)
        self.assertAlmostEqual(self.handed_over[2][1], 81.678, places=6)

    def test_an_untimed_lap_reaches_the_lap_on_its_own_clock_and_untimed(self):
        self._tick(lap=0, lap_start_et=0.0, elapsed=4110.0, scoring_last_lap_time=0.0)
        self._tick(lap=0, lap_start_et=0.0, elapsed=4150.0, scoring_last_lap_time=0.0)
        self._tick(lap=1, lap_start_et=4184.291, elapsed=4184.3, scoring_last_lap_time=0.0)
        self.assertEqual([t for _, t in self.handed_over], [None, None, None])
        self.assertEqual(self.lap_clocks_ms[0], 0.0)
        self.assertAlmostEqual(self.lap_clocks_ms[1], 40_000.0, places=3)
        self.assertAlmostEqual(self.lap_clocks_ms[2], 9.0, places=3)


class TestUnassignedGridPosition(unittest.TestCase):
    def test_roster_tolerates_an_unassigned_position(self):
        """mPlace is 0 until the sim classifies the field, which is the
        garage/grid window every pre-session stage lives in; raising there
        would kill the tracking thread on entry to every new pre-state."""
        connector = _make_connector()
        scoring = rF2Scoring()
        info = scoring.mScoringInfo
        info.mNumVehicles = 2
        for idx, (name, place) in enumerate(((b"Alpha", 0), (b"Bravo", 1))):
            veh = scoring.mVehicles[idx]
            veh.mID = idx
            veh.mPlace = place
            ctypes.memmove(veh.mDriverName, name + b"\0", len(name) + 1)
            ctypes.memmove(veh.mVehicleClass, b"GT3\0", 4)
            ctypes.memmove(veh.mVehicleName, b"Ford Mustang LMGT3\0", 19)

        roster = connector._build_driver_roster(scoring)

        self.assertEqual([e.driver_name for e in roster], ["Bravo", "Alpha"])
        self.assertIsNone(roster[1].race_position)
        self.assertEqual(roster[0].race_position, 1)
