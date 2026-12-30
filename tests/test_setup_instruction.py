# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the setup-instruction state machine; a pure state holder, no mocks."""

import itertools
import unittest

from coaching.setup_instruction import (
    SetupInstruction,
    SetupInstructionEvent as E,
    SetupInstructionState as S,
)


class TestTransitionTable(unittest.TestCase):
    """Every (state, event) pair, spelled out."""

    #: The complete expected table. None means the pair is a contradiction and
    #: must raise. Written out longhand rather than derived from the
    #: implementation.
    EXPECTED = {
        (S.NOT_APPLICABLE, E.ARM): S.OWED,
        (S.NOT_APPLICABLE, E.NOT_A_RACE): S.NOT_APPLICABLE,
        (S.NOT_APPLICABLE, E.CHECKERED): S.NOT_APPLICABLE,
        (S.NOT_APPLICABLE, E.SPOKEN): None,
        (S.NOT_APPLICABLE, E.RE_ARM): S.NOT_APPLICABLE,

        (S.OWED, E.ARM): S.OWED,
        (S.OWED, E.NOT_A_RACE): S.NOT_APPLICABLE,
        (S.OWED, E.CHECKERED): S.CLOSED,
        (S.OWED, E.SPOKEN): S.DELIVERED,
        (S.OWED, E.RE_ARM): S.OWED,

        (S.DELIVERED, E.ARM): S.DELIVERED,
        (S.DELIVERED, E.NOT_A_RACE): S.NOT_APPLICABLE,
        (S.DELIVERED, E.CHECKERED): S.CLOSED,
        (S.DELIVERED, E.SPOKEN): None,
        (S.DELIVERED, E.RE_ARM): S.OWED,

        (S.CLOSED, E.ARM): S.CLOSED,
        (S.CLOSED, E.NOT_A_RACE): S.NOT_APPLICABLE,
        (S.CLOSED, E.CHECKERED): S.CLOSED,
        (S.CLOSED, E.SPOKEN): None,
        (S.CLOSED, E.RE_ARM): S.CLOSED,
    }

    def _at(self, state):
        """A machine parked in `state`, reached only through legal transitions."""
        machine = SetupInstruction()
        if state is S.NOT_APPLICABLE:
            return machine
        machine.apply(E.ARM)
        if state is S.OWED:
            return machine
        if state is S.CLOSED:
            machine.apply(E.CHECKERED)
            return machine
        machine.apply(E.SPOKEN)
        self.assertIs(machine.state, S.DELIVERED)
        return machine

    def test_every_pair_is_covered_by_this_test(self):
        """The table under test and the asserted table have the same keys."""
        self.assertEqual(
            set(self.EXPECTED),
            set(itertools.product(S, E)),
            "a state or event was added without a row here",
        )

    def test_the_whole_table(self):
        for (state, event), expected in sorted(
            self.EXPECTED.items(), key=lambda kv: (kv[0][0].value, kv[0][1].value)
        ):
            with self.subTest(state=state.value, event=event.value):
                machine = self._at(state)
                if expected is None:
                    with self.assertRaises(ValueError):
                        machine.apply(event)
                    self.assertIs(
                        machine.state, state, "a rejected event must not move the state"
                    )
                else:
                    self.assertIs(machine.apply(event), expected)


class TestStructuralGuarantees(unittest.TestCase):
    """Structural properties the machine exists to make unrepresentable."""

    def test_the_obligation_is_discharged_only_by_speaking(self):
        """DELIVERED is reachable from OWED only by SPEAKING."""
        entering_delivered = [
            (state, event)
            for (state, event), result in TestTransitionTable.EXPECTED.items()
            # Self-loops are not entries: DELIVERED -> DELIVERED on ARM is the
            # latch holding, which is the opposite of the concern here.
            if result is S.DELIVERED and state is not S.DELIVERED
        ]
        self.assertEqual(entering_delivered, [(S.OWED, E.SPOKEN)])

    def test_an_owed_instruction_survives_everything_except_the_flag(self):
        """Only the checkered flag or a new session may take it away unsaid."""
        for event in (E.ARM, E.RE_ARM):
            with self.subTest(event=event.value):
                machine = SetupInstruction()
                machine.apply(E.ARM)
                machine.apply(event)
                self.assertTrue(machine.is_owed)

    def test_speaking_twice_is_a_contradiction_not_a_no_op(self):
        """SPEAKING twice raises rather than being ignored."""
        machine = SetupInstruction()
        machine.apply(E.ARM)
        machine.apply(E.SPOKEN)
        with self.assertRaises(ValueError):
            machine.apply(E.SPOKEN)

    def test_the_checkered_flag_does_not_resurrect_an_unsaid_instruction(self):
        """The checkered flag clears an unsaid instruction."""
        machine = SetupInstruction()
        machine.apply(E.ARM)
        machine.apply(E.CHECKERED)
        self.assertFalse(machine.is_owed)
        self.assertFalse(machine.shot_is_available, "nothing may be spoken after the flag")

    def test_a_new_session_starts_from_nothing_owed(self):
        """A new session resets to nothing owed."""
        machine = SetupInstruction()
        machine.apply(E.ARM)
        machine.apply(E.SPOKEN)
        machine.apply(E.NOT_A_RACE)
        self.assertIs(machine.state, S.NOT_APPLICABLE)
        self.assertFalse(machine.is_owed)
        self.assertTrue(machine.shot_is_available, "a new session may speak again")

    def test_an_owed_instruction_always_still_has_its_shot(self):
        """An owed instruction always remains sayable."""
        for state in S:
            with self.subTest(state=state.value):
                machine = TestTransitionTable()._at(state)
                if machine.is_owed:
                    self.assertTrue(machine.shot_is_available)


class TestInitialState(unittest.TestCase):
    def test_a_fresh_machine_owes_nothing_but_could_still_speak(self):
        """A fresh machine owes nothing and can still speak."""
        machine = SetupInstruction()
        self.assertIs(machine.state, S.NOT_APPLICABLE)
        self.assertFalse(machine.is_owed)
        self.assertTrue(machine.shot_is_available)

    def test_the_error_names_the_state_and_the_event(self):
        """The error names the state and the event."""
        machine = SetupInstruction()
        machine.apply(E.ARM)
        machine.apply(E.CHECKERED)
        with self.assertRaises(ValueError) as ctx:
            machine.apply(E.SPOKEN)
        self.assertIn("Spoken", str(ctx.exception))
        self.assertIn("Closed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
