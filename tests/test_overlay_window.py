# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from player_laps import player_lap


def _mock_sdl2_video() -> MagicMock:
    """A stand-in for pygame's SDL video module with a real window size.

    A bare MagicMock turns ``window.size`` into 1 via ``int()``, leaving no room for the overlay layout."""
    sdl2 = MagicMock()
    sdl2.Window.return_value.size = (900, 500)
    return sdl2


class TestDeltaGraphWindow(unittest.TestCase):
    def setUp(self):
        self.sdl2_patcher = patch('ui.overlay_window.sdl2_video', _mock_sdl2_video())
        self.sdl2_patcher.start()

        self.os_patcher = patch('ui.overlay_window.os')
        self.mock_os = self.os_patcher.start()
        self.mock_os.name = 'posix'

        from ui.overlay_window import DeltaGraphWindow
        self.window = DeltaGraphWindow(use_mock_renderer=True)

    def tearDown(self):
        patch.stopall()

    def test_init_state_is_clean(self):
        self.assertFalse(self.window._destroyed)
        self.assertEqual(self.window._cached_speed_points, [])
        self.assertEqual(self.window._cached_speed_tc_flags, [])
        self.assertEqual(self.window._cached_ref_speed_points, [])
        self.assertEqual(self.window._cached_time_points, [])
        self.assertEqual(self.window._cached_brake_points, [])
        self.assertEqual(self.window._cached_player_brake_points, [])
        self.assertEqual(self.window._cached_player_brake_abs_flags, [])
        self.assertEqual(self.window._prev_speed_points, [])
        self.assertEqual(self.window._prev_ref_speed_points, [])
        self.assertEqual(self.window._prev_time_points, [])
        self.assertEqual(self.window._prev_brake_points, [])

    def test_clear_buffer_helpers_zero_lists(self):
        self.window._cached_speed_points = [(1.0, 2.0)]
        self.window._cached_speed_tc_flags = [True]
        self.window._cached_ref_speed_points = [(1.0, 2.0)]
        self.window._cached_time_points = [(1.0, 2.0)]
        self.window._cached_brake_points = [(1.0, 2.0)]
        self.window._cached_player_brake_points = [(1.0, 0.5)]
        self.window._cached_player_brake_abs_flags = [True]
        self.window._prev_speed_points = [(1.0, 2.0)]
        self.window._prev_ref_speed_points = [(1.0, 2.0)]
        self.window._prev_time_points = [(1.0, 2.0)]
        self.window._prev_brake_points = [(1.0, 2.0)]

        self.window._clear_current_lap_buffers()
        self.assertEqual(self.window._cached_speed_points, [])
        self.assertEqual(self.window._cached_speed_tc_flags, [])
        self.assertEqual(self.window._cached_ref_speed_points, [])
        self.assertEqual(self.window._cached_time_points, [])
        self.assertEqual(self.window._cached_brake_points, [])
        self.assertEqual(self.window._cached_player_brake_points, [])
        self.assertEqual(self.window._cached_player_brake_abs_flags, [])
        self.assertEqual(self.window._prev_speed_points, [(1.0, 2.0)])

        self.window._clear_previous_lap_buffers()
        self.assertEqual(self.window._prev_speed_points, [])
        self.assertEqual(self.window._prev_ref_speed_points, [])
        self.assertEqual(self.window._prev_time_points, [])
        self.assertEqual(self.window._prev_brake_points, [])


class TestDeltaGraphVisibility(unittest.TestCase):
    """The window is shown only while the player is lapping on track."""

    def setUp(self):
        self.sdl2_patcher = patch('ui.overlay_window.sdl2_video', _mock_sdl2_video())
        self.sdl2_patcher.start()
        self.os_patcher = patch('ui.overlay_window.os')
        self.mock_os = self.os_patcher.start()
        self.mock_os.name = 'posix'

        from ui.overlay_window import DeltaGraphWindow
        self.window = DeltaGraphWindow(use_mock_renderer=True)

    def tearDown(self):
        patch.stopall()

    @staticmethod
    def _snapshot(
        state,
        *,
        track=object(),
        has_lap=True,
        show_overlay=True,
        frames=1,
        frame_in_pit=False,
        has_session=True,
    ):
        """Build a UI snapshot.

        ``show_overlay`` is the connector's live verdict on its own game state
        — the one the window reads. ``frame_in_pit`` is the unrelated pit
        reading carried on the newest lap frame, set apart so a stalled
        telemetry feed (frame contradicting the connector) is reproducible.
        """
        from models.core.controller_data_access import UISnapshot, LapDataSnapshot
        lap = None
        if has_lap:
            lap = SimpleNamespace(
                frames=[SimpleNamespace(is_in_pit=frame_in_pit) for _ in range(frames)]
            )
        return UISnapshot(
            session=SimpleNamespace(show_overlay=show_overlay) if has_session else None,
            track=track,
            laps=LapDataSnapshot(player_current_lap=lap),
            session_status=state,
        )

    def _on_track(self, snapshot) -> bool:
        return self.window._should_show_overlay(snapshot)

    def test_active_on_track_is_on_track(self):
        from models.session import SessionStatus
        self.assertTrue(self._on_track(self._snapshot(SessionStatus.RACE)))

    def test_idle_is_not_on_track(self):
        from models.session import SessionStatus
        self.assertFalse(self._on_track(self._snapshot(SessionStatus.NO_SESSION)))

    def test_countdown_is_not_on_track(self):
        from models.session import SessionStatus
        self.assertFalse(self._on_track(self._snapshot(SessionStatus.PRE_RACE)))

    def test_connector_hiding_the_overlay_hides_it(self):
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, show_overlay=False)
        self.assertFalse(self._on_track(snap))

    def test_garage_return_hides_while_the_newest_frame_says_on_track(self):
        # In the garage LMU stops the player telemetry feed, so
        # the connector's show_overlay verdict is the only thing that can
        # hide the overlay.
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, show_overlay=False, frame_in_pit=False)
        self.assertFalse(self._on_track(snap))

    def test_frame_pit_state_alone_does_not_hide(self):
        # Only show_overlay decides visibility; the frame's pit flag is unrelated.
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, show_overlay=True, frame_in_pit=True)
        self.assertTrue(self._on_track(snap))

    def test_missing_session_is_not_on_track(self):
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, has_session=False)
        self.assertFalse(self._on_track(snap))

    def test_missing_track_is_not_on_track(self):
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, track=None)
        self.assertFalse(self._on_track(snap))

    def test_missing_lap_is_not_on_track(self):
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, has_lap=False)
        self.assertFalse(self._on_track(snap))

    def test_empty_frames_is_not_on_track(self):
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.RACE, frames=0)
        self.assertFalse(self._on_track(snap))

    def test_update_from_controller_hides_when_not_on_track(self):
        from models.session import SessionStatus
        snap = self._snapshot(SessionStatus.NO_SESSION)
        self.window._controller = SimpleNamespace(get_ui_data=lambda: snap)
        self.assertTrue(self.window._window_visible)
        self.window.update_from_controller()
        self.assertFalse(self.window._window_visible)

    def test_update_from_controller_shows_when_on_track(self):
        from models.session import SessionStatus
        self.window._window_visible = False
        snap = self._snapshot(SessionStatus.RACE)
        self.window._controller = SimpleNamespace(get_ui_data=lambda: snap)
        self.window.update_from_controller()
        self.assertTrue(self.window._window_visible)

    def test_set_window_visible_is_idempotent(self):
        self.window.window = MagicMock()
        self.window._use_mock_renderer = False
        self.window._window_visible = True
        self.window._set_window_visible(True)
        self.window.window.show.assert_not_called()
        self.window.window.hide.assert_not_called()
        self.window._set_window_visible(False)
        self.window.window.hide.assert_called_once()


class _GraphDrivenByFrames(unittest.TestCase):
    """A delta graph over a 10-segment reference lap, fed player frames."""

    WIDTH = 640
    HEIGHT = 280

    def setUp(self):
        self.sdl2_patcher = patch('ui.overlay_window.sdl2_video', _mock_sdl2_video())
        self.sdl2_patcher.start()
        self.os_patcher = patch('ui.overlay_window.os')
        self.mock_os = self.os_patcher.start()
        self.mock_os.name = 'posix'
        # Pin the window size so construction does not depend on saved config geometry.
        self.config_patcher = patch('ui.overlay_window.Config')
        config_cls = self.config_patcher.start()
        config_cls.return_value.get.return_value = f"{self.WIDTH}x{self.HEIGHT}+100+100"

        from ui.overlay_window import DeltaGraphWindow
        self.window = DeltaGraphWindow(use_mock_renderer=True)
        self.window.window.size = (self.WIDTH, self.HEIGHT)
        self.window.set_track_info(self._make_track_info())

    def tearDown(self):
        patch.stopall()

    @staticmethod
    def _make_track_info(num_segments=10):
        benchmark = SimpleNamespace(
            corner_stack_start_idx=0,
            corner_stack_end_idx=1,
            min_speed_segment=SimpleNamespace(index=0),
            segments=[SimpleNamespace(index=0), SimpleNamespace(index=1)],
        )
        reference_lap = SimpleNamespace(
            segments=[
                SimpleNamespace(samples=10, speed=100.0, elapsed_time=idx * 500.0, brake=0.25)
                for idx in range(num_segments)
            ],
            lap_time=60.0,
            max_speed=150.0,
            get_sector_benchmark_at_distance=lambda dist: benchmark,
        )
        return SimpleNamespace(reference_lap=reference_lap)

    @staticmethod
    def _frame(dist, *, lap_number=1, brake=None, abs_active=None, tc_active=None):
        from uuid import uuid4
        from models.telemetry import PlayerTelemetry
        return PlayerTelemetry(
            driver_id="player",
            is_player=True,
            car_name="TestCar",
            class_uuid=uuid4(),
            class_label="GT3",
            position_x=0.0,
            position_y=0.0,
            position_z=0.0,
            speed_kph=100.0,
            lap_progress=0.0,
            lap_distance_meters=float(dist),
            lap_number=lap_number,
            is_valid_lap=True,
            is_in_pit=False,
            time_from_lap_start_ms=float(dist) * 100.0,
            session_time_s=0.0,
            velocity_x=0.0,
            velocity_y=0.0,
            velocity_z=0.0,
            wheel_compounds=[],
            ride_height_front_mm=50.0,
            ride_height_rear_mm=50.0,
            brake=brake,
            abs_active=abs_active,
            tc_active=tc_active,
        )

    def _drive(self, frames):
        from models.session import SessionStatus
        self.window.update_and_render(player_lap(frames), SessionStatus.RACE)


class TestDeltaGraphAidFlagsPipeline(_GraphDrivenByFrames):
    """Player brake series and ABS/TC yellow-highlight run splitting."""

    def _aid_lap_frames(self, lap_number=1):
        """Walk segments 0-4 with brake/abs/tc toggling per segment.

        Expected per-segment outcomes:
        seg 0: brake mean 0.3 (None frame skipped), abs False, tc False
        seg 1: brake mean 0.7, abs True (any frame), tc None
        seg 2: no brake data (all None), tc True (any frame)
        seg 3: brake mean 0.5, abs False, tc False
        seg 4: brake mean 1.0, abs True, tc False
        """
        return [
            self._frame(2.0, lap_number=lap_number, brake=0.2, abs_active=False, tc_active=False),
            self._frame(4.0, lap_number=lap_number, brake=None, abs_active=False, tc_active=False),
            self._frame(5.0, lap_number=lap_number, brake=0.4, abs_active=False, tc_active=False),
            self._frame(12.0, lap_number=lap_number, brake=0.6, abs_active=True, tc_active=None),
            self._frame(15.0, lap_number=lap_number, brake=0.8, abs_active=False, tc_active=None),
            self._frame(22.0, lap_number=lap_number, brake=None, abs_active=None, tc_active=True),
            self._frame(25.0, lap_number=lap_number, brake=None, abs_active=None, tc_active=False),
            self._frame(35.0, lap_number=lap_number, brake=0.5, abs_active=False, tc_active=False),
            self._frame(45.0, lap_number=lap_number, brake=1.0, abs_active=True, tc_active=False),
        ]

    def _assert_points_almost_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for (a_dist, a_val), (e_dist, e_val) in zip(actual, expected):
            self.assertAlmostEqual(a_dist, e_dist)
            self.assertAlmostEqual(a_val, e_val)

    def test_player_brake_series_has_per_segment_means_and_flags(self):
        self._drive(self._aid_lap_frames())

        self._assert_points_almost_equal(
            self.window._cached_player_brake_points,
            [(5.0, 0.3), (15.0, 0.7), (35.0, 0.5), (45.0, 1.0)],
        )
        self.assertEqual(
            self.window._cached_player_brake_abs_flags,
            [False, True, False, True],
        )
        self._assert_points_almost_equal(
            self.window._cached_speed_points,
            [(5.0, 100.0), (15.0, 100.0), (25.0, 100.0), (35.0, 100.0), (45.0, 100.0)],
        )
        self.assertEqual(
            self.window._cached_speed_tc_flags,
            [False, False, True, False, False],
        )

    def test_split_flag_runs_duplicates_boundary_points(self):
        from ui.overlay_window import DeltaGraphWindow
        points = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
        runs = DeltaGraphWindow._split_flag_runs(points, [False, True, True, False])
        self.assertEqual(
            runs,
            [
                (False, [(0.0, 0.0)]),
                (True, [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]),
                (False, [(2.0, 2.0), (3.0, 3.0)]),
            ],
        )

    def test_split_flag_runs_rejects_length_mismatch(self):
        from ui.overlay_window import DeltaGraphWindow
        with self.assertRaises(ValueError):
            DeltaGraphWindow._split_flag_runs([(0.0, 0.0)], [False, True])

    def test_draw_cache_splits_flagged_series_into_continuous_runs(self):
        self._drive(self._aid_lap_frames())
        points = self.window._cached_draw_data["points"]

        brake_runs = points["player_brake_runs"]
        self.assertEqual([flag for flag, _ in brake_runs], [False, True, False, True])
        # First run holds a single data point, which is not drawable alone.
        self.assertEqual([len(pts) for _, pts in brake_runs], [0, 2, 2, 2])
        self.assertEqual(brake_runs[2][1][0], brake_runs[1][1][-1])
        self.assertEqual(brake_runs[3][1][0], brake_runs[2][1][-1])

        speed_runs = points["speed_runs"]
        self.assertEqual([flag for flag, _ in speed_runs], [False, True, False])
        self.assertEqual([len(pts) for _, pts in speed_runs], [2, 2, 3])
        self.assertEqual(speed_runs[1][1][0], speed_runs[0][1][-1])
        self.assertEqual(speed_runs[2][1][0], speed_runs[1][1][-1])

    def test_none_aid_signals_yield_single_base_color_run(self):
        frames = [
            self._frame(5.0, brake=0.5),
            self._frame(15.0, brake=0.6),
            self._frame(25.0, brake=0.7),
        ]
        self._drive(frames)

        self.assertEqual(self.window._cached_player_brake_abs_flags, [False, False, False])
        self.assertEqual(self.window._cached_speed_tc_flags, [False, False, False])

        points = self.window._cached_draw_data["points"]
        brake_runs = points["player_brake_runs"]
        self.assertEqual(len(brake_runs), 1)
        self.assertFalse(brake_runs[0][0])
        self.assertEqual(len(brake_runs[0][1]), 3)
        speed_runs = points["speed_runs"]
        self.assertEqual(len(speed_runs), 1)
        self.assertFalse(speed_runs[0][0])
        self.assertEqual(len(speed_runs[0][1]), 3)

    def test_draw_selects_aid_color_per_run_and_draws_player_brake_over_reference(self):
        self._drive(self._aid_lap_frames())
        calls = []

        def record(surface, points, color, width_px=2):
            calls.append(color)

        with patch.object(self.window, "_draw_series_points", side_effect=record):
            self.window.render("1:00.000")

        # Player brake runs come right after the reference brake line so they
        # draw on top of it, alternating base red and aid yellow per run.
        self.assertEqual(
            calls[1:6],
            [
                self.window._brake_color,
                self.window._player_brake_color,
                self.window._aid_active_color,
                self.window._player_brake_color,
                self.window._aid_active_color,
            ],
        )
        # Speed runs draw last, yellow only where TC was active.
        self.assertEqual(
            calls[-3:],
            [
                self.window._speed_color,
                self.window._aid_active_color,
                self.window._speed_color,
            ],
        )

    def test_a_frame_appended_during_an_update_is_taken_by_the_next(self):
        # A frame appended after the accumulators ran must not count as processed
        # without being accumulated.
        from models.session import SessionStatus
        frames = self._aid_lap_frames()
        lap = player_lap(frames[:5])
        accumulate = self.window._take_frames

        def accumulate_while_the_tracker_appends(*args):
            accumulate(*args)
            lap.frames.append(frames[5])

        self.window._take_frames = accumulate_while_the_tracker_appends
        self.window.update_and_render(lap, SessionStatus.RACE)
        self.window._take_frames = accumulate
        self.window.update_and_render(lap, SessionStatus.RACE)

        self.assertTrue(self.window._segment_accumulators[2]["tc_any"])

    def test_lap_rollover_resets_flags_and_player_brake_series(self):
        self._drive(self._aid_lap_frames(lap_number=1))
        self.assertTrue(any(self.window._cached_player_brake_abs_flags))

        lap2 = [
            self._frame(3.0, lap_number=2, brake=0.1),
            self._frame(7.0, lap_number=2, brake=0.3),
            self._frame(12.0, lap_number=2, brake=None),
        ]
        self._drive(lap2)

        self._assert_points_almost_equal(
            self.window._cached_player_brake_points, [(7.0, 0.2)]
        )
        self.assertEqual(self.window._cached_player_brake_abs_flags, [False])
        for acc in self.window._segment_accumulators.values():
            self.assertFalse(acc["abs_any"])
            self.assertFalse(acc["tc_any"])

        # The previous-lap ghost carries the existing series only: no player
        # brake series or flags are promoted.
        self.assertTrue(self.window._prev_brake_points)
        self.assertTrue(self.window._prev_speed_points)
        self.assertFalse(hasattr(self.window, "_prev_player_brake_points"))

    def test_reset_and_zero_accumulators_carry_aid_keys(self):
        self.window._segment_count = 3
        self.window._reset_segment_accumulators()
        acc = self.window._segment_accumulators[1]
        for key in ("brake_sum", "brake_count", "brake_avg", "abs_any", "tc_any"):
            self.assertIn(key, acc)

        acc["brake_sum"] = 2.0
        acc["brake_count"] = 4
        acc["brake_avg"] = 0.5
        acc["abs_any"] = True
        acc["tc_any"] = True
        self.window._zero_segment_accumulator(1)
        self.assertEqual(acc["brake_sum"], 0.0)
        self.assertEqual(acc["brake_count"], 0)
        self.assertIsNone(acc["brake_avg"])
        self.assertFalse(acc["abs_any"])
        self.assertFalse(acc["tc_any"])

    def test_non_finite_brake_frame_raises_at_ingestion(self):
        # The bad frame must fail loudly before it poisons the accumulator,
        # like the sibling speed/time guards.
        frames = [
            self._frame(2.0, brake=0.2),
            self._frame(4.0, brake=float("nan")),
        ]
        with self.assertRaisesRegex(ValueError, "Non-finite brake"):
            self._drive(frames)

    def test_negative_brake_frame_raises_at_ingestion(self):
        with self.assertRaisesRegex(ValueError, "Negative brake"):
            self._drive([self._frame(2.0, brake=-0.1)])


class TestLapEndOnTheGraph(_GraphDrivenByFrames):
    """One crossing of the line ends one lap, whichever frame the sim gives the new lap number."""

    LAP_1 = (1.0, 5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0, 99.0)
    # Lap 1's ghost has a speed on segments 1-9; segment 0 is cleared as the
    # next one when the lap reaches segment 9.
    LAP_1_GHOST_POINTS = 9

    def setUp(self):
        super().setUp()
        self.frames_taken = 0
        take = self.window._take_frames

        def counted(frames, start_index, end_index):
            self.frames_taken += end_index - start_index
            take(frames, start_index, end_index)

        self.window._take_frames = counted

    def _update(self, lap):
        from models.session import SessionStatus
        self.window.update_and_render(lap, SessionStatus.RACE)

    def _open_lap(self, distances, lap_number):
        """A lap the tracker opens on the first of these frames, the graph updating after each frame."""
        lap = player_lap([self._frame(distances[0], lap_number=lap_number)])
        self._update(lap)
        self._extend_lap(lap, distances[1:], lap_number)
        return lap

    def _extend_lap(self, lap, distances, lap_number):
        for distance in distances:
            lap.frames.append(self._frame(distance, lap_number=lap_number))
            self._update(lap)

    def _ghost_points(self):
        return [distance for distance, speed in self.window._prev_speed_points if math.isfinite(speed)]

    def test_a_distance_wrapping_before_the_lap_number_ticks_ends_the_lap_once(self):
        # AC and ACC: a lap's last frames are already past the line.
        lap_1 = self._open_lap(self.LAP_1, lap_number=1)
        self._extend_lap(lap_1, (0.5, 1.5), lap_number=1)
        self._open_lap((2.5, 8.0), lap_number=2)

        self.assertEqual(len(self._ghost_points()), self.LAP_1_GHOST_POINTS)
        self.assertEqual(self.frames_taken, len(self.LAP_1) + 4)

    def test_a_lap_opening_on_the_line_ends_the_lap_once(self):
        # LMU: the new lap number and the wrapped distance arrive on one frame.
        self._open_lap(self.LAP_1, lap_number=1)
        self._open_lap((0.5, 1.5, 2.5, 8.0), lap_number=2)

        self.assertEqual(len(self._ghost_points()), self.LAP_1_GHOST_POINTS)
        self.assertEqual(self.frames_taken, len(self.LAP_1) + 4)

    def test_a_lap_number_ticking_short_of_the_line_ends_the_lap_at_the_line(self):
        self._open_lap(self.LAP_1[:-1], lap_number=1)
        lap_2 = self._open_lap((self.LAP_1[-1],), lap_number=2)
        self._extend_lap(lap_2, (0.5, 1.5, 8.0), lap_number=2)

        self.assertEqual(len(self._ghost_points()), self.LAP_1_GHOST_POINTS)

    def test_the_forecast_holds_over_the_first_frames_past_the_line(self):
        lap_1 = self._open_lap(self.LAP_1, lap_number=1)
        held = self.window._last_forecast_time
        self._extend_lap(lap_1, (0.5, 1.5), lap_number=1)

        self.assertIsNotNone(held)
        self.assertEqual(self.window._last_forecast_time, held)


class TestDeltaBars(unittest.TestCase):
    """A centred bar under each graph, growing right when the player is faster."""

    WIDTH = 640
    HEIGHT = 280
    REF_SPEED = 120.0
    PLAYER_SPEED = 100.0

    def setUp(self):
        self.sdl2_patcher = patch('ui.overlay_window.sdl2_video', _mock_sdl2_video())
        self.sdl2_patcher.start()
        self.os_patcher = patch('ui.overlay_window.os')
        self.os_patcher.start().name = 'posix'
        self.config_patcher = patch('ui.overlay_window.Config')
        config_cls = self.config_patcher.start()
        config_cls.return_value.get.return_value = f"{self.WIDTH}x{self.HEIGHT}+100+100"

        from ui.overlay_window import DeltaGraphWindow
        self.window = DeltaGraphWindow(use_mock_renderer=True)
        self.window.window.size = (self.WIDTH, self.HEIGHT)
        self.window.set_track_info(self._track_info())

    def tearDown(self):
        patch.stopall()

    def _track_info(self, num_segments=10):
        benchmark = SimpleNamespace(
            corner_stack_start_idx=0,
            corner_stack_end_idx=1,
            min_speed_segment=SimpleNamespace(index=0),
            segments=[SimpleNamespace(index=0), SimpleNamespace(index=1)],
        )
        reference_lap = SimpleNamespace(
            segments=[
                SimpleNamespace(
                    samples=10, speed=self.REF_SPEED, elapsed_time=idx * 500.0, brake=0.25
                )
                for idx in range(num_segments)
            ],
            lap_time=60.0,
            max_speed=150.0,
            get_sector_benchmark_at_distance=lambda dist: benchmark,
        )
        return SimpleNamespace(reference_lap=reference_lap)

    def _drive(self):
        """Five segments at a constant speed, losing 0.5s of the reference each."""
        from uuid import uuid4
        from models.session import SessionStatus
        from models.telemetry import PlayerTelemetry

        frames = [
            PlayerTelemetry(
                driver_id="player",
                is_player=True,
                car_name="TestCar",
                class_uuid=uuid4(),
                class_label="GT3",
                position_x=0.0,
                position_y=0.0,
                position_z=0.0,
                speed_kph=self.PLAYER_SPEED,
                lap_progress=0.0,
                lap_distance_meters=float(dist),
                lap_number=1,
                is_valid_lap=True,
                is_in_pit=False,
                time_from_lap_start_ms=float(dist) * 100.0,
                session_time_s=0.0,
                velocity_x=0.0,
                velocity_y=0.0,
                velocity_z=0.0,
                wheel_compounds=[],
                ride_height_front_mm=50.0,
                ride_height_rear_mm=50.0,
            )
            for dist in (5.0, 15.0, 25.0, 35.0, 45.0)
        ]
        self.window.update_and_render(player_lap(frames), SessionStatus.RACE)

    def _bands(self):
        return self.window._graph_bands(self.HEIGHT)

    def _bar_pixel(self, surface, band, offset):
        track = self.window._bar_track_rect(self.WIDTH, band)
        return surface.get_at((track.centerx + offset, track.centery))[:3]

    def test_a_bar_band_sits_under_each_graph_and_the_footer_follows(self):
        bands = self._bands()
        self.assertEqual(bands.time_bar.origin_y, bands.time_graph.bottom)
        self.assertGreater(bands.speed_graph.origin_y, bands.time_bar.bottom)
        self.assertEqual(bands.speed_bar.origin_y, bands.speed_graph.bottom)
        self.assertEqual(bands.footer.origin_y, bands.speed_bar.bottom)
        self.assertLessEqual(bands.footer.bottom, self.HEIGHT)

    def test_layout_rejects_a_window_too_short_for_the_bands(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            self.window._graph_bands(self.window.MARGIN * 2)

    def test_speed_advantage_is_the_player_speed_over_the_reference(self):
        self._drive()
        self.assertAlmostEqual(
            self.window._speed_advantage(), self.PLAYER_SPEED - self.REF_SPEED
        )

    def test_time_advantage_flips_the_running_delta(self):
        self._drive()
        # The reference reaches the last frame's distance 2.5s before the
        # player does; the bar shows that as time owed, not time in hand.
        self.assertLess(self.window._time_advantage(), 0.0)
        self.assertAlmostEqual(self.window._time_advantage(), -2.5, places=2)

    def test_no_advantage_before_any_lap_data(self):
        self.assertIsNone(self.window._speed_advantage())
        self.assertIsNone(self.window._time_advantage())

    def test_bar_grows_right_from_the_centre_when_ahead(self):
        import pygame
        surface = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
        band = self._bands().speed_bar
        self.window._draw_delta_bar(
            surface, self.WIDTH, band, 10.0, 20.0, 1.0,
            self.window._speed_ahead_color, self.window._speed_behind_color,
        )
        self.assertEqual(self._bar_pixel(surface, band, 4), self.window._speed_ahead_color)
        self.assertEqual(self._bar_pixel(surface, band, -4), (0, 0, 0))

    def test_bar_grows_left_from_the_centre_when_behind(self):
        import pygame
        surface = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
        band = self._bands().time_bar
        self.window._draw_delta_bar(
            surface, self.WIDTH, band, -1.0, 2.0, 0.05,
            self.window._time_ahead_color, self.window._time_behind_color,
        )
        self.assertEqual(self._bar_pixel(surface, band, -4), self.window._time_behind_color)
        self.assertEqual(self._bar_pixel(surface, band, 4), (0, 0, 0))

    def test_bar_stops_at_the_end_of_its_track(self):
        import pygame
        surface = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
        band = self._bands().speed_bar
        track = self.window._bar_track_rect(self.WIDTH, band)
        self.window._draw_delta_bar(
            surface, self.WIDTH, band, 500.0, 20.0, 1.0,
            self.window._speed_ahead_color, self.window._speed_behind_color,
        )
        self.assertEqual(
            surface.get_at((track.right - 1, track.centery))[:3],
            self.window._speed_ahead_color,
        )
        self.assertEqual(surface.get_at((track.right + 1, track.centery))[:3], (0, 0, 0))

    def test_rendering_a_lap_fills_both_bars_towards_the_slower_side(self):
        self._drive()
        surface = self.window._frame_surface
        bands = self._bands()
        self.assertEqual(
            self._bar_pixel(surface, bands.speed_bar, -4), self.window._speed_behind_color
        )
        self.assertEqual(
            self._bar_pixel(surface, bands.time_bar, -4), self.window._time_behind_color
        )


class TestReferenceInterpolation(unittest.TestCase):
    """The reference is read between segments, not held for ten metres at a time."""

    def setUp(self):
        from ui.overlay_window import DeltaGraphWindow
        self.read = DeltaGraphWindow._reference_at_distance

    def test_a_segments_value_lands_on_its_midpoint(self):
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 5.0), 10.0)
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 15.0), 20.0)
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 25.0), 30.0)

    def test_between_midpoints_the_reference_runs_straight(self):
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 10.0), 15.0)
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 12.5), 17.5)

    def test_the_ends_hold_rather_than_extrapolate(self):
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 0.0), 10.0)
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 2.0), 10.0)
        self.assertAlmostEqual(self.read([10.0, 20.0, 30.0], 500.0), 30.0)

    def test_an_empty_reference_is_not_readable(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            self.read([], 5.0)

    def test_a_steady_pace_no_longer_saws_within_a_segment(self):
        """A constant-speed lap on a constant-speed reference holds one delta."""
        elapsed = [i * 0.5 for i in range(20)]    # 10m per half second
        deltas = [
            d / 20.0 - self.read(elapsed, d)
            for d in [5.0 + 0.5 * i for i in range(40)]
        ]
        self.assertLess(max(deltas) - min(deltas), 1e-9)


class TestBarScales(unittest.TestCase):
    """The bar's range comes from the lap, and its scale is compressed."""

    def setUp(self):
        self.sdl2_patcher = patch('ui.overlay_window.sdl2_video', _mock_sdl2_video())
        self.sdl2_patcher.start()
        self.os_patcher = patch('ui.overlay_window.os')
        self.os_patcher.start().name = 'posix'
        self.config_patcher = patch('ui.overlay_window.Config')
        self.config_patcher.start().return_value.get.return_value = "640x280+100+100"

        from ui.overlay_window import DeltaGraphWindow
        self.cls = DeltaGraphWindow
        self.window = DeltaGraphWindow(use_mock_renderer=True)

    def tearDown(self):
        patch.stopall()

    def test_the_time_bar_spans_half_a_reference_lap(self):
        self.window._reference_lap_time_s = 92.0
        self.assertAlmostEqual(self.window._time_bar_scale(), 46.0)

    def test_the_time_bar_falls_back_before_a_reference_is_known(self):
        self.assertAlmostEqual(self.window._time_bar_scale(), self.cls.TIME_SCALE)

    def test_the_speed_bar_spans_the_fastest_the_car_has_been_seen(self):
        self.window._reference_max_speed_kph = 250.0
        self.assertAlmostEqual(self.window._speed_bar_scale(), 250.0)
        self.window._lap_max_speed_kph = 268.0
        self.assertAlmostEqual(self.window._speed_bar_scale(), 268.0)

    def test_the_speed_bar_falls_back_before_any_speed_is_known(self):
        self.assertAlmostEqual(
            self.window._speed_bar_scale(), self.cls.SPEED_DELTA_SCALE
        )

    def test_the_deflection_keeps_its_sign_and_stays_within_the_bar(self):
        self.assertAlmostEqual(self.cls._bar_deflection(46.0, 46.0, 0.05), 1.0)
        self.assertAlmostEqual(self.cls._bar_deflection(-500.0, 46.0, 0.05), -1.0)
        self.assertAlmostEqual(self.cls._bar_deflection(0.0, 46.0, 0.05), 0.0)

    def test_small_deltas_get_far_more_bar_than_their_share(self):
        """A tenth is 0.2% of a 46s span but must not be 0.2% of the bar."""
        deflection = self.cls._bar_deflection(0.1, 46.0, 0.05)
        self.assertGreater(deflection, 0.15)
        self.assertLess(deflection, 0.30)

    def test_the_scale_stays_monotonic_so_a_bigger_delta_reads_bigger(self):
        previous = -1.0
        for value in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 20.0, 46.0):
            deflection = self.cls._bar_deflection(value, 46.0, 0.05)
            self.assertGreater(deflection, previous)
            previous = deflection

    def test_a_scale_or_knee_of_zero_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "scale"):
            self.cls._bar_deflection(1.0, 0.0, 0.05)
        with self.assertRaisesRegex(ValueError, "knee"):
            self.cls._bar_deflection(1.0, 46.0, 0.0)


class TestLapDeltaAccountingOnRetire(unittest.TestCase):
    """Retiring a lap accounts for it before the accumulators are wiped."""

    def setUp(self):
        self.sdl2_patcher = patch('ui.overlay_window.sdl2_video', _mock_sdl2_video())
        self.sdl2_patcher.start()
        self.os_patcher = patch('ui.overlay_window.os')
        self.os_patcher.start().name = 'posix'

        from ui.overlay_window import DeltaGraphWindow
        self.window = DeltaGraphWindow(use_mock_renderer=True)
        self.window._segment_count = 10
        self.window._reset_segment_accumulators()
        # The lap ran to segment 9 and the graph carries +1.20s there.
        self.window._current_latest_distance = 95.0
        accumulator = self.window._segment_accumulators[9]
        accumulator["time_count"] = 1
        accumulator["time_avg"] = 1.20

    def tearDown(self):
        patch.stopall()

    def _record_sequence(self):
        from ui.segment_delta_report import (
            MARK_BRAKING,
            PhaseRun,
            RunGroup,
            SegmentDeltaReport,
        )
        self.window._lap_delta_ledger.record(
            SegmentDeltaReport(
                sector_start_segment=2,
                groups=(
                    RunGroup(
                        is_corner=True,
                        runs=(
                            PhaseRun(
                                mark=MARK_BRAKING,
                                delta_s=0.30,
                                start_segment=2,
                                end_segment=4,
                            ),
                        ),
                    ),
                ),
                straight=None,
                start_delta_s=0.10,
            )
        )

    def test_the_lap_is_accounted_against_its_own_running_delta(self):
        self._record_sequence()
        with self.assertLogs("ui.lap_delta_ledger", level="INFO") as captured:
            self.window._retire_lap(95.0)
        accounting = [line for line in captured.output if "Lap delta accounting" in line]
        self.assertEqual(len(accounting), 1)
        self.assertIn("measured +0.300s over 1 sequences (3 segments, 30m)", accounting[0])
        # +0.10 before the span and +0.80 after it reached the strip in
        # neither currency: this sequence forecast no straight.
        self.assertIn("uncovered +0.900s over 7 segments (70m)", accounting[0])
        self.assertIn("lap delta +1.200s", accounting[0])

    def test_the_next_lap_starts_from_an_empty_ledger(self):
        self._record_sequence()
        self.window._retire_lap(95.0)
        self.assertIsNone(self.window._lap_delta_ledger.account(lap_delta_s=1.0))

    def test_a_lap_with_no_running_delta_is_not_accounted(self):
        self._record_sequence()
        self.window._current_latest_distance = None
        with self.assertNoLogs("ui.lap_delta_ledger", level="INFO"):
            self.window._retire_lap(0.0)


if __name__ == '__main__':
    unittest.main()
