# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""CspConditions trusts the Setup Whisperer app's page only while its sequence moves,
and the Lua app and the Python reader agree on the page they share."""

import ctypes
import re
import unittest
from unittest.mock import patch

from game_monitor.connectors.assetto_corsa.csp_app_installer import BUNDLED_APP
from game_monitor.connectors.assetto_corsa.csp_conditions import CspConditions
from game_monitor.connectors.assetto_corsa.memory_layout import SetupWhispererConditions


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TestCspConditionsLiveness(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.conditions = CspConditions(clock=self.clock)

    def _read(self, page):
        with patch.object(self.conditions._page, "read", return_value=page):
            return self.conditions.track_wetness()

    def test_absent_page_reports_nothing_and_is_known_absent(self):
        self.assertIsNone(self._read(None))
        self.assertTrue(self.conditions.known_absent)

    def test_first_sighting_is_not_trusted_until_the_sequence_advances(self):
        self.assertIsNone(self._read(SetupWhispererConditions(sequence=5, rainWetness=0.8)))

        self.clock.now = 10.0
        self.assertAlmostEqual(self._read(SetupWhispererConditions(sequence=6, rainWetness=0.8)), 0.8, places=6)
        self.assertFalse(self.conditions.known_absent)

    def test_page_that_stops_advancing_goes_stale(self):
        self._read(SetupWhispererConditions(sequence=1))
        self._read(SetupWhispererConditions(sequence=2, rainWetness=0.5))

        self.clock.now = CspConditions.STALE_AFTER_S
        self.assertIsNotNone(self._read(SetupWhispererConditions(sequence=2, rainWetness=0.5)))
        self.clock.now = CspConditions.STALE_AFTER_S + 0.1
        self.assertIsNone(self._read(SetupWhispererConditions(sequence=2, rainWetness=0.5)))

    def test_once_live_the_app_is_never_reported_absent(self):
        self._read(SetupWhispererConditions(sequence=1))
        self._read(SetupWhispererConditions(sequence=2))
        self._read(None)
        self.assertFalse(self.conditions.known_absent)


class TestCspTrackWetness(unittest.TestCase):
    """The track is as wet as the wetter of the surface film and standing water."""

    def _live_wetness(self, film, water):
        conditions = CspConditions()
        pages = [
            SetupWhispererConditions(sequence=1),
            SetupWhispererConditions(sequence=2, rainWetness=film, rainWater=water),
        ]
        with patch.object(conditions._page, "read", side_effect=pages):
            conditions.track_wetness()
            return conditions.track_wetness()

    def test_during_a_shower_the_surface_film_counts(self):
        self.assertAlmostEqual(self._live_wetness(film=0.4, water=0.1), 0.4, places=6)

    def test_after_the_rain_the_standing_water_counts(self):
        # Read live from Pure after a shower: rain stopped, film cleared, puddles left.
        self.assertAlmostEqual(self._live_wetness(film=0.125, water=0.598), 0.598, places=6)


class TestLuaAppMatchesReader(unittest.TestCase):
    """The page is defined twice, once per language; they must not drift."""

    C_TYPES = {"uint32_t": ctypes.c_uint32, "float": ctypes.c_float}

    def setUp(self):
        self.lua = (BUNDLED_APP / "SetupWhisperer.lua").read_text(encoding="utf-8")

    def test_page_name(self):
        self.assertIn(f"ac.writeMemoryMappedFile('{CspConditions.PAGE_NAME}'", self.lua)

    def test_layout(self):
        body = re.search(r"\[\[(.*?)\]\]", self.lua, re.S).group(1)
        lua_fields = [(name, self.C_TYPES[c_type]) for c_type, name in re.findall(r"(\w+)\s+(\w+);", body)]
        self.assertEqual(lua_fields, SetupWhispererConditions._fields_)

    def test_publish_period(self):
        period = float(re.search(r"PUBLISH_PERIOD_S = (\d+)", self.lua).group(1))
        self.assertEqual(period, CspConditions.PUBLISH_PERIOD_S)


if __name__ == "__main__":
    unittest.main()
