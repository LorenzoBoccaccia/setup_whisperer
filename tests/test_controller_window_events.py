# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Window-scoped event routing for the two windows the app owns.

The track window is the pygame.display window; the delta overlay is a separate
pygame._sdl2 window. Events that name their source window must only drive the
window they came from.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pygame

from controller import PygameController
from utils.constants import USER_TERMINATED_LOG_MARKER


OVERLAY_WINDOW = SimpleNamespace(id=2)


def _make_controller():
    """A PygameController with only the state the event loop touches."""
    controller = PygameController.__new__(PygameController)
    controller.delta_window = SimpleNamespace(
        window=OVERLAY_WINDOW,
        handle_pygame_event=MagicMock(),
    )
    controller.track_visualizer = MagicMock()
    controller.clock = MagicMock()
    controller.width = 1024
    controller.height = 768
    controller._fatal_shutdown = False
    controller.tick = MagicMock()
    controller._shutdown = MagicMock()
    controller._persist_geometry = MagicMock()
    controller._update_button_positions = MagicMock()
    return controller


def _run_loop_with(events):
    """Drive PygameController.start over `events`, then quit. Returns (controller, set_mode)."""
    controller = _make_controller()
    queued = [list(events), [pygame.event.Event(pygame.QUIT)]]

    with patch("pygame.event.get", side_effect=queued), \
            patch("pygame.display.set_mode") as set_mode:
        controller.start()

    return controller, set_mode


class TestWindowResizeRouting(unittest.TestCase):
    def test_overlay_resize_leaves_the_track_window_alone(self):
        """Resizing the overlay leaves the track window alone."""
        event = pygame.event.Event(
            pygame.WINDOWRESIZED, x=640, y=280, window=OVERLAY_WINDOW
        )

        controller, set_mode = _run_loop_with([event])

        set_mode.assert_not_called()
        controller.track_visualizer.resize.assert_not_called()
        controller._persist_geometry.assert_not_called()
        self.assertEqual((controller.width, controller.height), (1024, 768))
        controller.delta_window.handle_pygame_event.assert_called_once_with(event)

    def test_track_window_resize_relays_out_the_track_window(self):
        event = pygame.event.Event(pygame.WINDOWRESIZED, x=800, y=600, window=None)

        controller, set_mode = _run_loop_with([event])

        self.assertEqual((controller.width, controller.height), (800, 600))
        set_mode.assert_called_once_with(
            (800, 600), pygame.DOUBLEBUF | pygame.RESIZABLE
        )
        controller.track_visualizer.resize.assert_called_once_with(800, 600)
        controller._update_button_positions.assert_called_once()
        controller._persist_geometry.assert_called_once()

    def test_videoresize_is_ignored_because_it_names_no_window(self):
        """pygame pushes a legacy VIDEORESIZE per SDL window, with no window
        attribute; the loop listens on WINDOWRESIZED (same SDL source, plus the
        window) instead."""
        event = pygame.event.Event(pygame.VIDEORESIZE, size=(640, 280), w=640, h=280)

        controller, set_mode = _run_loop_with([event])

        set_mode.assert_not_called()
        controller.track_visualizer.resize.assert_not_called()
        self.assertEqual((controller.width, controller.height), (1024, 768))


class TestUserTerminationMarker(unittest.TestCase):
    """A supervisor restarts on exit unless the log says the user meant it.

    Both kinds of stop run the same teardown and leave the same exit status, so
    the marker is the only thing separating them. It has to appear on every path
    the user can close the app by, and on none of the fault paths.
    """

    LOGGER = "controller"

    def test_closing_a_window_marks_the_shutdown_as_the_users(self):
        for description, event in (
            ("quit", pygame.event.Event(pygame.QUIT)),
            ("main window", pygame.event.Event(pygame.WINDOWCLOSE)),
            ("overlay window", pygame.event.Event(pygame.WINDOWCLOSE, window=OVERLAY_WINDOW)),
        ):
            with self.subTest(description):
                with self.assertLogs(self.LOGGER, level="INFO") as logs:
                    _run_loop_with([event])

                self.assertTrue(
                    any(USER_TERMINATED_LOG_MARKER in line for line in logs.output),
                    f"closing by {description} left no marker in {logs.output}",
                )

    def test_a_fault_shutdown_stays_unmarked(self):
        controller = _make_controller()

        with self.assertLogs(self.LOGGER, level="INFO") as logs:
            PygameController._shutdown(controller)

        self.assertTrue(controller._fatal_shutdown)
        self.assertFalse(any(USER_TERMINATED_LOG_MARKER in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
