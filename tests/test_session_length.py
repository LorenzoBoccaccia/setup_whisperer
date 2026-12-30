# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the session-length resolver; a pure function over four optional scalars."""

import unittest

from coaching.session_length import (
    SessionLength,
    effective_session_total,
    resolve_session_length,
)
from models.session import RaceType


class TestResolveSessionLength(unittest.TestCase):
    def test_missing_race_type_raises_with_the_original_message(self):
        """A missing race type raises with the contract's original message."""
        with self.assertRaises(ValueError) as ctx:
            resolve_session_length(
                race_type=None,
                session_total=1800.0,
                overloaded_total=None,
                session_progress=0.0,
            )
        self.assertEqual(str(ctx.exception), "Race type not set, cannot determine race length")

    def test_lap_session_yields_lap_counts_and_no_seconds(self):
        """session_total is a lap count for a lap race, not seconds; both total and remainder are carried."""
        length = resolve_session_length(
            race_type=RaceType.LAP,
            session_total=20.0,
            overloaded_total=None,
            session_progress=3.0,
        )
        # On lap 3 of 20, laps 3 through 20 are still to be driven: 18, not 17.
        # session_progress is a 1-BASED CURRENT LAP, so the lap under way is
        # already counted in it (see TestLapRemainderCountsTheLapUnderWay).
        self.assertEqual(length, SessionLength(RaceType.LAP, 20, 18, None))
        self.assertTrue(length.is_known)

    def test_time_session_yields_seconds_remaining(self):
        """A time race's length is what is left, not what was declared."""
        length = resolve_session_length(
            race_type=RaceType.TIME,
            session_total=1800.0,
            overloaded_total=None,
            session_progress=300.0,
        )
        self.assertEqual(length, SessionLength(RaceType.TIME, None, None, 1500.0))
        self.assertTrue(length.is_known)

    def test_a_lap_session_two_laps_from_the_flag_has_two_laps_left(self):
        """Progress is subtracted on both branches; two laps from the flag leaves two laps."""
        length = resolve_session_length(
            race_type=RaceType.LAP,
            session_total=40.0,
            overloaded_total=None,
            session_progress=39.0,
        )
        self.assertEqual(length.total_laps, 40)
        self.assertEqual(length.remaining_laps, 2)

    def test_a_remainder_is_never_negative(self):
        """A remainder is never negative."""
        laps = resolve_session_length(
            race_type=RaceType.LAP,
            session_total=10.0,
            overloaded_total=None,
            session_progress=11.0,
        )
        seconds = resolve_session_length(
            race_type=RaceType.TIME,
            session_total=600.0,
            overloaded_total=None,
            session_progress=620.0,
        )
        self.assertEqual(laps.remaining_laps, 0)
        self.assertEqual(seconds.remaining_seconds, 0.0)

    def test_unknown_total_yields_none_fields_rather_than_a_guess(self):
        """An unknown total yields None fields rather than a guess."""
        for race_type in (RaceType.LAP, RaceType.TIME):
            with self.subTest(race_type=race_type):
                length = resolve_session_length(
                    race_type=race_type,
                    session_total=None,
                    overloaded_total=None,
                    session_progress=0.0,
                )
                self.assertIsNone(length.total_laps)
                self.assertIsNone(length.remaining_seconds)
                self.assertFalse(length.is_known)

    def test_time_session_with_unknown_progress_is_not_known(self):
        """A time session with unknown progress yields None."""
        length = resolve_session_length(
            race_type=RaceType.TIME,
            session_total=1800.0,
            overloaded_total=None,
            session_progress=None,
        )
        self.assertIsNone(length.remaining_seconds)
        self.assertFalse(length.is_known)

    def test_lap_session_keeps_its_total_but_not_its_remainder_without_progress(self):
        """A lap total survives unknown progress; the remainder is None."""
        length = resolve_session_length(
            race_type=RaceType.LAP,
            session_total=20.0,
            overloaded_total=None,
            session_progress=None,
        )
        self.assertEqual(length.total_laps, 20)
        self.assertIsNone(length.remaining_laps)

    def test_overload_wins_over_the_reported_total(self):
        """The user override wins over the reported total."""
        length = resolve_session_length(
            race_type=RaceType.TIME,
            session_total=1800.0,
            overloaded_total=2400.0,
            session_progress=0.0,
        )
        self.assertEqual(length.remaining_seconds, 2400.0)

    def test_overload_of_zero_still_wins(self):
        """A present zero override still wins over the reported total."""
        length = resolve_session_length(
            race_type=RaceType.LAP,
            session_total=20.0,
            overloaded_total=0.0,
            session_progress=None,
        )
        self.assertEqual(length.total_laps, 0)

    def test_effective_total_prefers_the_override_and_tolerates_both_none(self):
        """effective_total prefers the override and tolerates both inputs being None."""
        self.assertEqual(
            effective_session_total(session_total=1800.0, overloaded_total=2400.0), 2400.0
        )
        self.assertEqual(
            effective_session_total(session_total=1800.0, overloaded_total=None), 1800.0
        )
        self.assertIsNone(
            effective_session_total(session_total=None, overloaded_total=None)
        )


class TestLapRemainderCountsTheLapUnderWay(unittest.TestCase):
    """The lap remainder treats session_progress as a 1-based current lap, not a completed count."""

    def _remaining(self, progress):
        return resolve_session_length(
            race_type=RaceType.LAP,
            session_total=40.0,
            overloaded_total=None,
            session_progress=progress,
        ).remaining_laps

    def test_the_lap_under_way_still_counts_as_a_lap_to_run(self):
        """A driver starting lap 1 of 40 has forty laps left."""
        self.assertEqual(self._remaining(1.0), 40)
        self.assertEqual(self._remaining(20.0), 21)

    def test_the_final_lap_has_one_lap_left_not_zero(self):
        """The final lap has one lap left, not zero."""
        self.assertEqual(self._remaining(40.0), 1)

    def test_a_progress_past_the_total_is_spent_not_negative(self):
        """Progress past the total has zero remainder, not negative."""
        self.assertEqual(self._remaining(45.0), 0)

    def test_before_green_the_whole_session_is_still_to_run(self):
        """Before green the whole session is still to run."""
        self.assertEqual(self._remaining(0.0), 40)


class TestHeaderCountdownAgreesWithTheCoach(unittest.TestCase):
    """The overlay's lap countdown and the coach's budget read the same number."""

    def _remaining(self, progress, total=40.0):
        return resolve_session_length(
            race_type=RaceType.LAP,
            session_total=total,
            overloaded_total=None,
            session_progress=progress,
        ).remaining_laps

    def test_the_opening_lap_shows_the_whole_race(self):
        self.assertEqual(self._remaining(1.0), 40)

    def test_the_final_lap_shows_one_not_zero(self):
        self.assertEqual(self._remaining(40.0), 1)


if __name__ == "__main__":
    unittest.main()
