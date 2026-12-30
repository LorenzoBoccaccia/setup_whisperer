# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""SetupJournal: a record of setups tried, not a sample log.

The mod republishes the whole setup on every handshake and on every change, so
the journal's job is deciding which of those is news.
"""

import tempfile
import unittest
from pathlib import Path

from game_monitor.connectors.beamng import car_packet
from game_monitor.connectors.beamng.setup_journal import (
    SetupJournal,
    diff_variables,
    read_entries,
    variables_by_name,
)


def _car(**overrides):
    car = car_packet.decode_car(bytes(car_packet.CAR_PACKET_BYTES))
    car["magic"] = "SWT1"
    car.update(overrides)
    return car


def _setup(*, camber_front=-3.5, spring_front=0.0):
    return {
        "type": "setup",
        "veh": 23691,
        "variables": [
            {"name": "$camber_F", "title": "Front camber", "category": "Wheel Alignment",
             "subCategory": "Front", "unit": "°", "val": camber_front,
             "default": -2.0, "min": -5.0, "max": 1.0},
            {"name": "$springstiffness_F", "title": "Front spring rate",
             "category": "Suspension", "subCategory": "Front", "unit": "%",
             "val": spring_front, "default": 0.0, "min": -100.0, "max": 100.0},
        ],
    }


class SetupJournalTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.path = Path(self._dir.name) / "setups.jsonl"

    def test_first_setup_is_recorded(self):
        SetupJournal(self.path).observe(_setup(), _car(), "SR-01 GT3")
        entries = read_entries(self.path)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["car"], "SR-01 GT3")
        self.assertEqual(entries[0]["variables"]["$camber_F"]["val"], -3.5)

    def test_an_unchanged_setup_is_not_recorded_again(self):
        journal = SetupJournal(self.path)
        for _ in range(5):
            journal.observe(_setup(), _car(), "SR-01 GT3")
        self.assertEqual(len(read_entries(self.path)), 1)

    def test_a_changed_value_is_recorded(self):
        journal = SetupJournal(self.path)
        journal.observe(_setup(camber_front=-3.5), _car(), "SR-01 GT3")
        journal.observe(_setup(camber_front=-4.0), _car(), "SR-01 GT3")
        entries = read_entries(self.path)
        self.assertEqual([e["variables"]["$camber_F"]["val"] for e in entries], [-3.5, -4.0])

    def test_restarting_does_not_duplicate_the_last_entry(self):
        """The mod force-sends the setup on every handshake, so attaching again
        would otherwise append an identical line for every run of the app."""
        SetupJournal(self.path).observe(_setup(), _car(), "SR-01 GT3")
        SetupJournal(self.path).observe(_setup(), _car(), "SR-01 GT3")
        self.assertEqual(len(read_entries(self.path)), 1)

    def test_restarting_still_records_a_change_made_while_it_was_down(self):
        SetupJournal(self.path).observe(_setup(camber_front=-3.5), _car(), "SR-01 GT3")
        SetupJournal(self.path).observe(_setup(camber_front=-4.0), _car(), "SR-01 GT3")
        self.assertEqual(len(read_entries(self.path)), 2)

    def test_measured_geometry_is_recorded_beside_the_tuning_values(self):
        """What the driver set and what the car does with it are different
        numbers: BeamNG applies tuning to the suspension's rest length, so the
        geometry only settles once the car is sitting on its springs."""
        car = _car(
            camber=[-3.48, -3.51, -2.10, -2.12],
            toe=[0.09, 0.08, 0.21, 0.20],
            caster=[7.1, 7.1, 0.0, 0.0],
            rideHeightFront=52.4,
            rideHeightRear=78.9,
            speed=0.0,
        )
        SetupJournal(self.path).observe(_setup(), car, "SR-01 GT3")
        entry = read_entries(self.path)[0]
        self.assertAlmostEqual(entry["alignment"]["FL"]["camber_deg"], -3.48)
        self.assertAlmostEqual(entry["alignment"]["RL"]["toe_deg"], 0.21)
        self.assertAlmostEqual(entry["alignment"]["RL"]["caster_deg"], 0.0)
        self.assertAlmostEqual(entry["ride_height_mm"]["rake"], 26.5)
        self.assertEqual(entry["speed_kph"], 0.0)

    def test_speed_is_recorded_so_a_reading_under_load_is_not_read_as_static(self):
        SetupJournal(self.path).observe(_setup(), _car(speed=50.0), "SR-01 GT3")
        self.assertEqual(read_entries(self.path)[0]["speed_kph"], 180.0)

    def test_a_setup_without_a_car_packet_is_still_recorded(self):
        """The tuning values are the setup; the geometry is corroboration."""
        SetupJournal(self.path).observe(_setup(), None, "SR-01 GT3")
        entry = read_entries(self.path)[0]
        self.assertIn("$camber_F", entry["variables"])
        self.assertNotIn("alignment", entry)

    def test_an_empty_variable_list_records_nothing(self):
        """A car whose data has not loaded publishes no variables, which is not
        the same as a car with a default setup."""
        SetupJournal(self.path).observe({"type": "setup", "veh": 1, "variables": []}, _car(), "x")
        self.assertEqual(read_entries(self.path), [])


class DiffTest(unittest.TestCase):
    def test_a_moved_slider_reports_direction_and_size(self):
        before = variables_by_name(_setup(camber_front=-3.5))
        after = variables_by_name(_setup(camber_front=-4.0))
        change = diff_variables(before, after)["$camber_F"]
        self.assertEqual(change["from"], -3.5)
        self.assertEqual(change["to"], -4.0)
        self.assertAlmostEqual(change["delta"], -0.5)

    def test_untouched_values_are_not_reported(self):
        before = variables_by_name(_setup(camber_front=-3.5, spring_front=10.0))
        after = variables_by_name(_setup(camber_front=-4.0, spring_front=10.0))
        self.assertEqual(list(diff_variables(before, after)), ["$camber_F"])

    def test_a_part_swap_reads_as_added_and_removed_not_as_a_value_change(self):
        before = variables_by_name(_setup())
        after = {k: v for k, v in before.items() if k != "$camber_F"}
        after["$arb_R"] = {"name": "$arb_R", "val": 5.0, "unit": "%", "title": "Rear ARB"}
        changes = diff_variables(before, after)
        self.assertEqual(changes["$camber_F"]["removed"], -3.5)
        self.assertEqual(changes["$arb_R"]["added"], 5.0)


if __name__ == "__main__":
    unittest.main()
