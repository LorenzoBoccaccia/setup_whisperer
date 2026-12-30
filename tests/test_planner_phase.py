# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the planner's session phase; a pure state holder, no mocks."""

import itertools
import unittest

from coaching.planner_phase import (
    PlannerPhase as P,
    PlannerPhaseEvent as E,
    PlannerPhaseState,
)


class TestTransitionTable(unittest.TestCase):
    EXPECTED = {
        (P.NO_SESSION, E.SESSION_SEEN): P.PRE,
        (P.NO_SESSION, E.DRIVER_STARTED): None,
        (P.NO_SESSION, E.CHECKERED): P.NO_SESSION,
        (P.NO_SESSION, E.SESSION_ENDED): P.NO_SESSION,

        (P.PRE, E.SESSION_SEEN): P.PRE,
        (P.PRE, E.DRIVER_STARTED): P.UNDER_WAY,
        (P.PRE, E.CHECKERED): P.CLOSED,
        (P.PRE, E.SESSION_ENDED): P.NO_SESSION,

        (P.UNDER_WAY, E.SESSION_SEEN): P.PRE,
        (P.UNDER_WAY, E.DRIVER_STARTED): P.UNDER_WAY,
        (P.UNDER_WAY, E.CHECKERED): P.CLOSED,
        (P.UNDER_WAY, E.SESSION_ENDED): P.NO_SESSION,

        (P.CLOSED, E.SESSION_SEEN): P.PRE,
        (P.CLOSED, E.DRIVER_STARTED): P.CLOSED,
        (P.CLOSED, E.CHECKERED): P.CLOSED,
        (P.CLOSED, E.SESSION_ENDED): P.NO_SESSION,
    }

    def _at(self, phase):
        machine = PlannerPhaseState()
        if phase is P.NO_SESSION:
            return machine
        machine.apply(E.SESSION_SEEN)
        if phase is P.PRE:
            return machine
        if phase is P.CLOSED:
            machine.apply(E.CHECKERED)
            return machine
        machine.apply(E.DRIVER_STARTED)
        self.assertIs(machine.phase, P.UNDER_WAY)
        return machine

    def test_every_pair_is_covered_by_this_test(self):
        self.assertEqual(
            set(self.EXPECTED),
            set(itertools.product(P, E)),
            "a phase or event was added without a row here",
        )

    def test_the_whole_table(self):
        for (phase, event), expected in sorted(
            self.EXPECTED.items(), key=lambda kv: (kv[0][0].value, kv[0][1].value)
        ):
            with self.subTest(phase=phase.value, event=event.value):
                machine = self._at(phase)
                if expected is None:
                    with self.assertRaises(ValueError):
                        machine.apply(event)
                    self.assertIs(machine.phase, phase)
                else:
                    self.assertIs(machine.apply(event), expected)


class TestEverySessionHasAGarage(unittest.TestCase):
    """A session cannot be coached as under way without first being a garage."""

    def test_under_way_is_reachable_only_through_pre(self):
        """UNDER_WAY is reachable only from PRE via DRIVER_STARTED."""
        entering_under_way = [
            (phase, event)
            for (phase, event), result in TestTransitionTable.EXPECTED.items()
            if result is P.UNDER_WAY and phase is not P.UNDER_WAY
        ]
        self.assertEqual(entering_under_way, [(P.PRE, E.DRIVER_STARTED)])

    def test_a_session_seen_from_nothing_is_always_a_garage(self):
        for phase in P:
            with self.subTest(phase=phase.value):
                machine = TestTransitionTable()._at(phase)
                machine.apply(E.SESSION_SEEN)
                self.assertIn(machine.phase, (P.PRE, P.UNDER_WAY))
                if phase is not P.UNDER_WAY:
                    self.assertTrue(machine.in_garage)

    def test_only_the_driver_ends_the_garage(self):
        """A driver who has turned no laps stays in the garage."""
        machine = PlannerPhaseState()
        machine.apply(E.SESSION_SEEN)
        for event in (E.SESSION_SEEN, E.SESSION_SEEN):
            machine.apply(event)
            self.assertTrue(machine.in_garage)
        machine.apply(E.DRIVER_STARTED)
        self.assertFalse(machine.in_garage)

    def test_the_flag_ends_the_garage_without_starting_the_driver(self):
        machine = PlannerPhaseState()
        machine.apply(E.SESSION_SEEN)
        machine.apply(E.CHECKERED)
        self.assertFalse(machine.in_garage)
        self.assertFalse(machine.driver_has_started)

    def test_a_lap_completed_before_any_session_is_a_contradiction(self):
        """DRIVER_STARTED before any session was seen raises ValueError."""
        machine = PlannerPhaseState()
        with self.assertRaises(ValueError) as ctx:
            machine.apply(E.DRIVER_STARTED)
        self.assertIn("DriverStarted", str(ctx.exception))
        self.assertIn("NoSession", str(ctx.exception))

    def test_the_two_properties_are_never_both_true(self):
        for phase in P:
            with self.subTest(phase=phase.value):
                machine = TestTransitionTable()._at(phase)
                self.assertFalse(machine.in_garage and machine.driver_has_started)


if __name__ == "__main__":
    unittest.main()
