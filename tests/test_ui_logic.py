# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class MockRect:
    def __init__(self, x, y, w, h):
        self.x = x
        self.y = y
        self.width = w
        self.height = h
        self.left = x
        self.top = y
        self.right = x + w
        self.bottom = y + h
        self.centerx = x + w // 2
        self.centery = y + h // 2
        self.center = (self.centerx, self.centery)

    def collidepoint(self, pos):
        return False

    def inflate(self, x, y):
        return self

    def get_rect(self, **kwargs):
        return self


TrackVisualizer = None
SessionStatus = None
_module_patcher = None


def setUpModule():
    global TrackVisualizer, SessionStatus, _module_patcher

    mock_pygame = MagicMock()
    mock_pygame.Rect = MockRect

    class MockBaseModel:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

        @classmethod
        def model_validate(cls, obj):
            return obj

        def model_dump(self):
            return self.__dict__

    mock_pydantic = MagicMock()
    mock_pydantic.BaseModel = MockBaseModel
    mock_pydantic.Field = MagicMock(return_value=MagicMock())
    mock_pydantic.field_validator = MagicMock(return_value=lambda x: x)

    _module_patcher = patch.dict(
        sys.modules,
        {
            "pygame": mock_pygame,
            "numpy": MagicMock(),
            "ormsgpack": MagicMock(),
            "pydantic": mock_pydantic,
        },
    )
    _module_patcher.start()

    for mod in ("ui.track_visualizer", "models.session.session_status"):
        sys.modules.pop(mod, None)

    from models.session import SessionStatus as ImportedSessionStatus
    from ui.track_visualizer import TrackVisualizer as ImportedTrackVisualizer

    SessionStatus = ImportedSessionStatus
    TrackVisualizer = ImportedTrackVisualizer


def tearDownModule():
    if _module_patcher is not None:
        _module_patcher.stop()


class TestTrackVisualizer(unittest.TestCase):
    def setUp(self):
        self.mock_registry = MagicMock()
        self.mock_registry.get_session_status.return_value = SessionStatus.NO_SESSION
        self.mock_registry.get_track_info.return_value = None
        self.mock_registry.get_driver_snapshot.return_value = {}
        self.mock_registry.get_session_info.return_value = None

        mock_font = MagicMock()
        mock_font.size.return_value = (10, 10)
        mock_font.get_linesize.return_value = 12
        mock_font.get_height.return_value = 12

        mock_font_small = MagicMock()
        mock_font_small.size.return_value = (8, 8)
        mock_font_small.get_linesize.return_value = 10
        mock_font_small.get_height.return_value = 10

        self.visualizer = TrackVisualizer(
            width=800,
            height=600,
            font=mock_font,
            font_small=mock_font_small,
            data_access=self.mock_registry,
        )

    def test_initialization(self):
        self.assertIsNone(self.visualizer._track_surface)

    def test_render_idle(self):
        screen = MagicMock()
        self.visualizer.render(
            screen,
            mouse_pos=(0, 0),
            fps_value=60.0,
            pit_strategy=None,
            session_status=SessionStatus.NO_SESSION,
        )
        screen.fill.assert_called()

    def test_copy_buttons_stay_clickable_in_idle(self):
        """A finished race collapses the UI to IDLE; copying it must still work."""
        self.visualizer.render(
            MagicMock(),
            mouse_pos=(0, 0),
            fps_value=60.0,
            pit_strategy=None,
            has_last_lap_data=True,
            has_fast_lap_data=True,
            session_status=SessionStatus.NO_SESSION,
        )
        self.assertIn("copy_last_lap", self.visualizer._copy_buttons)
        self.assertIn("copy_fast_lap", self.visualizer._copy_buttons)

    def test_build_track_surface(self):
        track_info = MagicMock()
        track_info.reference_lap = MagicMock()
        track_info.reference_lap.accel_data = {
            "under_75": {"longitudinal": 1.0, "lateral": 1.0},
            "75_to_150": {"longitudinal": 1.0, "lateral": 1.0},
            "above_150": {"longitudinal": 1.0, "lateral": 1.0},
        }

        segments = []
        for i in range(10):
            segment = SimpleNamespace(
                position=SimpleNamespace(x=float(i * 10), z=0.0),
                speed=100.0,
                samples=1,
                normal_dx=0.0,
                normal_dz=-1.0,
                angle=0.0,
                accel_data_lon=0.0,
                accel_data_lat=0.0,
                phase=1,
            )
            segment.next_segment = segment
            segments.append(segment)

        track_info.reference_lap.segments = segments
        self.mock_registry.get_track_info.return_value = track_info

        self.visualizer._scale = 1.0
        self.visualizer._shift_x = 0.0
        self.visualizer._shift_y = 0.0

        with patch("ui.layout.LayoutHelper.compute_rects") as mock_layout:
            mock_panels = MagicMock()
            mock_panels.map_panel = MockRect(0, 0, 800, 600)
            mock_layout.return_value = mock_panels
            surface, start_points = self.visualizer._build_track_surface(track_info.reference_lap)

        self.assertIsNotNone(surface)
        self.assertEqual(len(start_points), 10)

    def test_filter_drivers_sorting_with_zero(self):
        driver0 = MagicMock()
        driver0.race_position = 0
        driver0.lap_number = 1

        driver1 = MagicMock()
        driver1.race_position = 1
        driver1.lap_number = 1

        driver_none = MagicMock()
        driver_none.race_position = None
        driver_none.lap_number = 1

        drivers = {"d1": driver1, "d0": driver0, "dn": driver_none}

        self.visualizer._timing_tower_renderer._view_mode = MagicMock()
        self.visualizer._timing_tower_renderer._view_mode.value = "Leaders"

        filtered = self.visualizer._timing_tower_renderer._filter_drivers(drivers, "d0", max_rows=10)

        self.assertEqual(filtered[0][0], "d0")
        self.assertEqual(filtered[0][2], 1)

        self.assertEqual(filtered[1][0], "d1")
        self.assertEqual(filtered[1][2], 2)

        self.assertEqual(filtered[2][0], "dn")
        self.assertEqual(filtered[2][2], 3)


class TestMarkerOrientation(unittest.TestCase):
    """Driver map markers are triangles pointing along the car's direction —
    heading when available, velocity otherwise — in the position frame."""

    def test_uses_heading_when_present(self):
        car = SimpleNamespace(heading_x=1.0, heading_z=0.0, velocity_x=0.0, velocity_z=9.0)
        dx, dy = TrackVisualizer._marker_direction(car, 3.0)
        self.assertAlmostEqual(dx, 1.0)
        self.assertAlmostEqual(dy, 0.0)

    def test_falls_back_to_velocity_without_heading(self):
        car = SimpleNamespace(velocity_x=0.0, velocity_z=4.0)  # no heading_* attrs
        dx, dy = TrackVisualizer._marker_direction(car, 3.0)
        self.assertAlmostEqual(dx, 0.0)
        self.assertAlmostEqual(dy, 1.0)

    def test_falls_back_when_heading_is_none(self):
        car = SimpleNamespace(heading_x=None, heading_z=None, velocity_x=5.0, velocity_z=0.0)
        dx, dy = TrackVisualizer._marker_direction(car, 3.0)
        self.assertAlmostEqual(dx, 1.0)
        self.assertAlmostEqual(dy, 0.0)

    def test_negative_scale_mirrors_direction_with_the_map(self):
        # position and direction share the scale, so a mirrored map mirrors the marker
        car = SimpleNamespace(heading_x=1.0, heading_z=0.0, velocity_x=0.0, velocity_z=0.0)
        dx, dy = TrackVisualizer._marker_direction(car, -2.0)
        self.assertAlmostEqual(dx, -1.0)
        self.assertAlmostEqual(dy, 0.0)

    def test_none_when_no_direction_available(self):
        car = SimpleNamespace(heading_x=None, heading_z=None, velocity_x=0.0, velocity_z=0.0)
        self.assertIsNone(TrackVisualizer._marker_direction(car, 2.0))

    def test_draw_marker_triangle_tip_points_along_direction(self):
        import ui.track_visualizer as tv
        tv.pygame.draw.polygon.reset_mock()
        tv.pygame.draw.circle.reset_mock()
        TrackVisualizer._draw_marker(MagicMock(), (10, 20), 6, (1, 2, 3), (1.0, 0.0))
        tv.pygame.draw.polygon.assert_called_once()
        tv.pygame.draw.circle.assert_not_called()
        vertices = tv.pygame.draw.polygon.call_args.args[2]
        self.assertEqual(len(vertices), 3)
        self.assertAlmostEqual(vertices[0][0], 16.0)
        self.assertAlmostEqual(vertices[0][1], 20.0)

    def test_draw_marker_falls_back_to_circle_without_direction(self):
        import ui.track_visualizer as tv
        tv.pygame.draw.polygon.reset_mock()
        tv.pygame.draw.circle.reset_mock()
        TrackVisualizer._draw_marker(MagicMock(), (10, 20), 6, (1, 2, 3), None)
        tv.pygame.draw.circle.assert_called_once()
        tv.pygame.draw.polygon.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class TestCrashCheckFollowsTheTrack(unittest.TestCase):
    """A slow car is crashed when it points across the track, not along it."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from synthetic_circuit import PATH_LENGTH_M, drive_lap
        from models.track import SegmentedLap

        reference = SegmentedLap(PATH_LENGTH_M, tyre_compound="Medium")
        reference.put_data(drive_lap())
        self.segments = reference.segments
        segment, following = self.segments[45], self.segments[46]
        dx = following.position.x - segment.position.x
        dz = following.position.z - segment.position.z
        length = (dx * dx + dz * dz) ** 0.5
        self.along = (dx / length, dz / length)

    def _car(self, direction):
        from uuid import uuid4

        speed_ms = 5.0
        return SimpleNamespace(
            lap_distance_meters=455.0,
            class_uuid=uuid4(),
            speed_kph=speed_ms * 3.6,
            velocity_x=direction[0] * speed_ms,
            velocity_z=direction[1] * speed_ms,
        )

    def test_a_slow_car_driving_along_the_track_is_not_crashed(self):
        self.assertFalse(TrackVisualizer._is_crashed(self._car(self.along), self.segments, None))

    def test_a_slow_car_across_the_track_is_crashed(self):
        across = (-self.along[1], self.along[0])
        self.assertTrue(TrackVisualizer._is_crashed(self._car(across), self.segments, None))


class TestUnknownSessionLengthIsSurvivable(unittest.TestCase):
    """An unknown session length must not kill the app."""

    def _visualizer(self):
        with patch.object(TrackVisualizer, "__init__", lambda self: None):
            viz = TrackVisualizer()
        viz._session_total_time_adjust_seconds = 0.0
        viz._session_total_lap_adjust = 0
        return viz

    def _session(self, race_type, total=None):
        session = MagicMock()
        session.race_type = race_type
        session.session_total = total
        session.overloaded_session_total = None
        return session

    def test_unknown_time_total_returns_none_instead_of_raising(self):
        from models.session import RaceType
        viz = self._visualizer()
        self.assertIsNone(viz._get_adjusted_session_total(self._session(RaceType.TIME)))

    def test_unknown_lap_total_returns_none_instead_of_raising(self):
        from models.session import RaceType
        viz = self._visualizer()
        self.assertIsNone(viz._get_adjusted_session_total(self._session(RaceType.LAP)))

    def test_known_total_still_resolves(self):
        from models.session import RaceType
        viz = self._visualizer()
        self.assertEqual(
            viz._get_adjusted_session_total(self._session(RaceType.TIME, 1800.0)), 1800.0
        )

    def test_adjustment_is_ignored_while_the_length_is_unknown(self):
        """There is no base to offset from; inventing one would manufacture a
        race length the sim never reported."""
        from models.session import RaceType
        viz = self._visualizer()
        viz._last_session_info = self._session(RaceType.TIME)
        self.assertIsNone(viz.apply_session_total_adjustment("session_total_inc_small"))


class TestUnassignedGridPositionSorting(unittest.TestCase):
    def test_unknown_positions_sort_last_and_stay_stable(self):
        """Before a session goes under way the sim has not classified the field,
        so roster entries carry no position. They must be representable and
        ordered deterministically rather than crashing the roster build."""
        from models.session import SessionDriverEntry
        from uuid import uuid4

        def entry(name, position):
            return SessionDriverEntry(
                driver_id=name,
                driver_name=name,
                car_name="Porsche 963",
                class_uuid=uuid4(),
                class_label="HY",
                race_position=position,
                is_player=False,
            )

        roster = [entry("Zoe", None), entry("Adam", None), entry("Lead", 1), entry("Second", 2)]
        ordered = sorted(roster, key=lambda e: e.grid_order)
        self.assertEqual([e.driver_name for e in ordered], ["Lead", "Second", "Adam", "Zoe"])
