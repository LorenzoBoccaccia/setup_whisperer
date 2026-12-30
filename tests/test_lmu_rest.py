# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import threading
import unittest

from models.session import SessionType
from unittest.mock import patch

from game_monitor.connectors.lmu.lmu_rest import (
    CarsCollideProbe,
    ScheduledSessionLengthProbe,
    car_packages_by_livery,
    cars_collide,
    fetch_cars_collide,
    scheduled_session_length_s,
)


def _installed_car(livery, veh_file, tree="WEC 2026, GT3, Whatever"):
    return {
        "displayProperties": {"displayName": livery, "fullTreePath": tree},
        "fullPathTree": tree,
        "vehFile": veh_file,
    }


class TestInstalledCarContent(unittest.TestCase):
    """The package folder is the car; everything above it varies per machine
    and everything below it is one paint job."""

    def test_package_is_the_folder_under_vehicles(self):
        payload = [_installed_car(
            "Vista AF Corse 2026 #21:WEC",
            r"D:\SteamLibrary\steamapps\common\Le Mans Ultimate\Installed"
            r"\Vehicles\Ferrari_296GT3_2023\1.25\21_26_AFCO95641716.VEH",
        )]

        self.assertEqual(
            car_packages_by_livery(payload),
            {"Vista AF Corse 2026 #21:WEC": "Ferrari_296GT3_2023"},
        )

    def test_install_root_and_version_do_not_reach_the_answer(self):
        """Above Vehicles is wherever Steam put the game, below the package is
        the content version — neither says which car it is, and both change
        without the car changing."""
        payload = [
            _installed_car("a", r"C:\Games\LMU\Installed\Vehicles\Porsche_963_2023\1.19\a.VEH"),
            _installed_car("b", r"E:\lmu\Installed\Vehicles\Porsche_963_2023\1.60\b.VEH"),
        ]

        packages = car_packages_by_livery(payload)

        self.assertEqual(set(packages.values()), {"Porsche_963_2023"})

    def test_forward_slashes_resolve_the_same(self):
        payload = [_installed_car("a", "/lmu/Installed/Vehicles/Oreca_07_LM_2023/1.59/a.VEH")]

        self.assertEqual(car_packages_by_livery(payload)["a"], "Oreca_07_LM_2023")

    def test_a_path_with_no_package_raises(self):
        """Guessing past this is how a livery becomes an unknown car and its
        laps get discarded, so a moved schema has to stop the fetch."""
        payload = [_installed_car("a", r"C:\somewhere\else\a.VEH")]

        with self.assertRaises(ValueError):
            car_packages_by_livery(payload)

    def test_an_entry_with_no_name_raises(self):
        with self.assertRaises(ValueError):
            car_packages_by_livery([{"vehFile": r"x\Vehicles\Porsche_963_2023\1.19\a.VEH"}])

    def test_a_payload_that_is_not_the_list_raises(self):
        with self.assertRaises(ValueError):
            car_packages_by_livery({"cars": []})


class TestScheduledRaceLength(unittest.TestCase):
    """lengthTime is scheduled minutes; only a RACE entry carries race length."""

    def test_race_length_converted_from_minutes_to_seconds(self):
        payload = {"scheduledSessions": [
            {"airTemp": 20, "lengthTime": 10, "name": "QUALIFYING", "rainChance": 0},
            {"airTemp": 20, "lengthTime": 30, "name": "RACE", "rainChance": 0},
        ]}
        self.assertEqual(scheduled_session_length_s(payload, SessionType.RACE), 1800.0)

    def test_no_race_entry_means_unknown(self):
        payload = {"scheduledSessions": [
            {"airTemp": 23, "lengthTime": 360, "name": "PRACTICE", "rainChance": 0},
        ]}
        self.assertIsNone(scheduled_session_length_s(payload, SessionType.RACE))

    def test_null_schedule_means_unknown(self):
        self.assertIsNone(scheduled_session_length_s({"scheduledSessions": None}, SessionType.RACE))

    def test_race_entry_without_length_means_unknown(self):
        payload = {"scheduledSessions": [{"airTemp": 20, "name": "RACE", "rainChance": 0}]}
        self.assertIsNone(scheduled_session_length_s(payload, SessionType.RACE))

    def test_unexpected_payload_raises(self):
        with self.assertRaises(ValueError):
            scheduled_session_length_s({"somethingElse": 1}, SessionType.RACE)
        with self.assertRaises(ValueError):
            scheduled_session_length_s(None, SessionType.RACE)


def _setting(value, label, steps):
    return {"currentValue": value, "stringValue": label, "numStepsTotal": steps, "valueType": "LONG"}


# The two settings as /rest/sessions returns them during an online qualifying.
ONLINE_QUALIFYING_SETTINGS = {
    "SESSSET_private_prac": _setting(0, "Off", 1),
    "SESSSET_private_qual": _setting(1, "On", 2),
}


class TestCarsCollide(unittest.TestCase):
    """Private practice and private qualifying keep the other cars off the player's track."""

    def test_private_qualifying_as_observed_online_means_no_contact(self):
        self.assertFalse(cars_collide(ONLINE_QUALIFYING_SETTINGS, SessionType.QUALIFYING))

    def test_practice_stays_solid_while_only_qualifying_is_private(self):
        self.assertTrue(cars_collide(ONLINE_QUALIFYING_SETTINGS, SessionType.PRACTICE))

    def test_a_race_is_always_solid(self):
        self.assertTrue(cars_collide(ONLINE_QUALIFYING_SETTINGS, SessionType.RACE))
        self.assertTrue(cars_collide({}, SessionType.RACE))

    def test_public_qualifying_is_solid(self):
        payload = {"SESSSET_private_qual": _setting(0, "Off", 2)}
        self.assertTrue(cars_collide(payload, SessionType.QUALIFYING))

    def test_the_default_for_qualifying_is_private(self):
        payload = {"SESSSET_private_qual": _setting(2, "Default", 2)}
        self.assertFalse(cars_collide(payload, SessionType.QUALIFYING))

    def test_private_practice_means_no_contact(self):
        payload = {"SESSSET_private_prac": _setting(1, "On", 1)}
        self.assertFalse(cars_collide(payload, SessionType.PRACTICE))

    def test_a_value_the_setting_does_not_take_raises(self):
        with self.assertRaises(ValueError):
            cars_collide({"SESSSET_private_prac": _setting(2, "Default", 1)}, SessionType.PRACTICE)

    def test_a_payload_without_the_setting_raises(self):
        with self.assertRaises(ValueError):
            cars_collide({"SESSSET_race_timescale": _setting(1, "Normal", 61)}, SessionType.QUALIFYING)
        with self.assertRaises(ValueError):
            cars_collide(None, SessionType.PRACTICE)


class TestFetchCarsCollide(unittest.TestCase):
    def test_a_race_needs_no_request(self):
        with patch("game_monitor.connectors.lmu.lmu_rest._get_json") as get:
            self.assertTrue(fetch_cars_collide(SessionType.RACE))
        get.assert_not_called()

    def test_an_unreachable_server_is_an_absence(self):
        with patch("game_monitor.connectors.lmu.lmu_rest._get_json", return_value=None):
            self.assertIsNone(fetch_cars_collide(SessionType.QUALIFYING))

    def test_the_served_settings_are_read_for_the_discipline(self):
        with patch("game_monitor.connectors.lmu.lmu_rest._get_json", return_value=ONLINE_QUALIFYING_SETTINGS):
            self.assertFalse(fetch_cars_collide(SessionType.QUALIFYING))
            self.assertTrue(fetch_cars_collide(SessionType.PRACTICE))


class TestCarsCollideProbe(unittest.TestCase):
    def test_a_ghost_answer_is_an_answer_not_an_absence(self):
        probe = CarsCollideProbe(fetch=lambda session_type: False)
        self.assertIsNone(probe.poll(SessionType.QUALIFYING))
        probe._thread.join(timeout=5)
        self.assertIs(probe.poll(SessionType.QUALIFYING), False)


class TestScheduledSessionLengthProbe(unittest.TestCase):
    """The HTTP call must never run on the tracking thread: an unreachable
    REST server can block for the full timeout instead of refusing."""

    @staticmethod
    def _drain(probe: ScheduledSessionLengthProbe) -> None:
        if probe._thread is not None:
            probe._thread.join(timeout=5)

    def test_first_poll_starts_a_lookup_and_returns_none(self):
        probe = ScheduledSessionLengthProbe(fetch=lambda session_type: 1800.0)
        self.assertIsNone(probe.poll(SessionType.RACE))
        self._drain(probe)
        self.assertEqual(probe.poll(SessionType.RACE), 1800.0)

    def test_fetch_runs_off_the_calling_thread(self):
        seen = {}
        probe = ScheduledSessionLengthProbe(
            fetch=lambda session_type: seen.setdefault("thread", threading.current_thread().ident)
        )
        probe.poll(SessionType.RACE)
        self._drain(probe)
        self.assertNotEqual(seen["thread"], threading.current_thread().ident)

    def test_result_is_cached_without_refetching(self):
        calls = []

        def fetch(session_type):
            calls.append(1)
            return 1800.0

        probe = ScheduledSessionLengthProbe(fetch=fetch)
        probe.poll(SessionType.RACE)
        self._drain(probe)
        for _ in range(5):
            self.assertEqual(probe.poll(SessionType.RACE), 1800.0)
        self.assertEqual(len(calls), 1)

    def test_failed_lookup_is_throttled_before_retrying(self):
        calls = []

        def fetch(session_type):
            calls.append(1)
            return None

        probe = ScheduledSessionLengthProbe(fetch=fetch)
        with patch("game_monitor.connectors.lmu.lmu_rest.time.perf_counter") as clock:
            clock.return_value = 100.0
            probe.poll(SessionType.RACE)
            self._drain(probe)
            # Within the retry window: no new attempt.
            clock.return_value = 101.0
            probe.poll(SessionType.RACE)
            self._drain(probe)
            self.assertEqual(len(calls), 1)
            # Window elapsed: retried.
            clock.return_value = 106.0
            probe.poll(SessionType.RACE)
            self._drain(probe)
            self.assertEqual(len(calls), 2)

    def test_in_flight_answer_for_the_previous_discipline_is_discarded(self):
        """A qualifying length must never be cached as the race length.

        The lookup runs off-thread, so one started for the previous discipline
        can outlive its question; invalidating only the cache on a discipline
        change would let it write a stale answer into the new discipline's
        cache.
        """
        release = threading.Event()
        lengths = {SessionType.QUALIFYING: 600.0, SessionType.RACE: 3600.0}

        def fetch(session_type):
            if session_type is SessionType.QUALIFYING:
                release.wait(timeout=5)
            return lengths[session_type]

        probe = ScheduledSessionLengthProbe(fetch=fetch)
        self.assertIsNone(probe.poll(SessionType.QUALIFYING))
        # Handoff to the race while the qualifying lookup is still running.
        self.assertIsNone(probe.poll(SessionType.RACE))
        release.set()
        self._drain(probe)

        # The stale answer must not be served; this poll asks the race question.
        self.assertIsNone(probe.poll(SessionType.RACE))
        self._drain(probe)
        self.assertEqual(probe.poll(SessionType.RACE), 3600.0)

    def test_worker_failure_surfaces_on_the_polling_thread(self):
        def fetch(session_type):
            raise ValueError("contract changed")

        probe = ScheduledSessionLengthProbe(fetch=fetch)
        probe.poll(SessionType.RACE)
        self._drain(probe)
        with self.assertRaises(ValueError):
            probe.poll(SessionType.RACE)


if __name__ == "__main__":
    unittest.main()
