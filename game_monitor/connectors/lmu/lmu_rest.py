# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lookups against LMU's built-in REST server (localhost:6397): scheduled session
lengths, installed-car identity, and private-session contact settings that shared
memory does not publish.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Generic, Optional, TypeVar

from models.session import SessionType

logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:6397"
SCHEDULED_SESSIONS_PATH = "/rest/sessions/GetSessionsInfoForEvent"
INSTALLED_CARS_PATH = "/rest/race/car"
SESSION_SETTINGS_PATH = "/rest/sessions"
_TIMEOUT_S = 2.0
# The content list is half a megabyte and fetched once per connector.
_CONTENT_TIMEOUT_S = 10.0
RETRY_INTERVAL_S = 5.0

# LMU installs cars as <content root>/Vehicles/<package>/<version>/<livery>.VEH;
# the package folder is the car's physics identity.
_VEHICLE_ROOT = "vehicles"


# Scheduled-session entry names per discipline.
_ENTRY_NAMES: dict[SessionType, tuple[str, ...]] = {
    SessionType.PRACTICE: ("PRACTICE", "PRACTICE1", "PRACTICE2", "PRACTICE3", "TESTDAY", "WARMUP"),
    SessionType.QUALIFYING: ("QUALIFY", "QUALIFYING", "QUALIFY1", "QUALIFY2", "Q1", "Q2", "Q3"),
    SessionType.RACE: ("RACE", "RACE1", "RACE2"),
}

# Session setting that can make a discipline private, and value -> is-private.
# Qualifying's Default (2) is private; races always have cars on track.
_PRIVATE_SETTINGS: dict[SessionType, tuple[str, dict[int, bool]]] = {
    SessionType.PRACTICE: ("SESSSET_private_prac", {0: False, 1: True}),
    SessionType.QUALIFYING: ("SESSSET_private_qual", {0: False, 1: True, 2: True}),
}


def _get_json(path: str, base_url: str, timeout_s: float) -> Optional[Any]:
    """JSON from a GET, or None if the server is absent; an HTTP error raises."""
    url = f"{base_url}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"LMU REST {url} answered HTTP {exc.code}") from exc
    except OSError as exc:
        logger.warning("LMU REST unavailable (%s): %s", url, exc)
        return None


def fetch_scheduled_session_length_s(
    session_type: SessionType, base_url: str = BASE_URL
) -> Optional[float]:
    """Scheduled length for a discipline in seconds, or None if the source is absent."""
    payload = _get_json(SCHEDULED_SESSIONS_PATH, base_url, _TIMEOUT_S)
    if payload is None:
        return None
    return scheduled_session_length_s(payload, session_type)


def fetch_cars_collide(session_type: SessionType, base_url: str = BASE_URL) -> Optional[bool]:
    """Whether the discipline's cars are solid to each other, or None if the server is absent."""
    if session_type not in _PRIVATE_SETTINGS:
        return True
    payload = _get_json(SESSION_SETTINGS_PATH, base_url, _TIMEOUT_S)
    if payload is None:
        logger.warning(
            "LMU REST is off: private %s cannot be read, ghost sessions cannot be detected while REST is off",
            session_type.value.lower(),
        )
        return None
    return cars_collide(payload, session_type)


def fetch_installed_cars(base_url: str = BASE_URL) -> Optional[Any]:
    """The content list of every car installed, or None if the server is absent."""
    return _get_json(INSTALLED_CARS_PATH, base_url, _CONTENT_TIMEOUT_S)


def car_packages_by_livery(payload: Any) -> dict[str, str]:
    """Map each livery (displayName, matching mVehicleName) to its .VEH package folder.

    Raises if an entry lacks a name or readable package (schema change).
    """
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected {INSTALLED_CARS_PATH} payload: {payload!r}")

    packages: dict[str, str] = {}
    for entry in payload:
        livery = entry.get("displayProperties", {}).get("displayName")
        if not livery:
            raise ValueError(f"Installed car entry carries no display name: {entry!r}")
        packages[livery] = _vehicle_package(entry.get("vehFile"), livery)
    return packages


def _vehicle_package(veh_file: Any, livery: str) -> str:
    if not isinstance(veh_file, str) or not veh_file:
        raise ValueError(f"Installed car {livery!r} carries no vehicle file")
    parts = [part for part in veh_file.replace("/", "\\").split("\\") if part]
    for index, part in enumerate(parts):
        if part.lower() == _VEHICLE_ROOT and index + 1 < len(parts):
            return parts[index + 1]
    raise ValueError(f"Installed car {livery!r} has no package folder in {veh_file!r}")


def scheduled_session_length_s(payload: Any, session_type: SessionType) -> Optional[float]:
    """A discipline's length in seconds from a GetSessionsInfoForEvent payload.

    lengthTime is in scheduled minutes; absent lengthTime means unknown, not zero.
    """
    if not isinstance(payload, dict) or "scheduledSessions" not in payload:
        raise ValueError(f"Unexpected GetSessionsInfoForEvent payload: {payload!r}")
    scheduled = payload["scheduledSessions"]
    if scheduled is None:
        return None
    names = _ENTRY_NAMES[session_type]
    for entry in scheduled:
        name = entry.get("name")
        if not isinstance(name, str) or name.upper() not in names:
            continue
        length_minutes = entry.get("lengthTime")
        if length_minutes is None:
            return None
        return float(length_minutes) * 60.0
    return None


def cars_collide(payload: Any, session_type: SessionType) -> bool:
    """Whether a discipline's cars are solid, from a /rest/sessions payload.

    Private practice/qualifying keep other cars off the player's track. Unknown
    settings or values raise (schema change).
    """
    if session_type not in _PRIVATE_SETTINGS:
        return True
    setting, private_by_value = _PRIVATE_SETTINGS[session_type]
    if not isinstance(payload, dict) or setting not in payload:
        raise ValueError(f"Unexpected {SESSION_SETTINGS_PATH} payload, no {setting}: {payload!r}")
    value = payload[setting].get("currentValue")
    if value not in private_by_value:
        raise ValueError(f"Unknown {setting} value: {payload[setting]!r}")
    return not private_by_value[value]


T = TypeVar("T")


class SessionTypeProbe(Generic[T]):
    """Off-thread, throttled, cached lookup of one answer per session discipline.

    HTTP runs on a short-lived worker so a dropped port cannot stall telemetry
    polling. ``poll`` returns None on its first call by construction; callers
    must distinguish unknown (None) from falsy answers by identity.
    """

    def __init__(self, fetch: Callable[[SessionType], Optional[T]], subject: str):
        self._fetch = fetch
        self._subject = subject
        self._thread: Optional[threading.Thread] = None
        self._answer: Optional[T] = None
        self._error: Optional[BaseException] = None
        self._next_attempt_monotonic = 0.0
        # Discipline the cached answer belongs to.
        self._session_type: Optional[SessionType] = None
        # Serialise discipline switches in poll() against the worker storing an answer.
        self._lock = threading.Lock()

    def poll(self, session_type: SessionType) -> Optional[T]:
        """The answer once known, else None. Starts a lookup if due.

        Worker failures re-raise here on the caller's thread.
        """
        if self._error is not None:
            raise self._error
        with self._lock:
            if session_type is not self._session_type:
                self._session_type = session_type
                self._answer = None
                self._next_attempt_monotonic = 0.0
            answer = self._answer
        if answer is not None:
            return answer
        if self._thread is not None and self._thread.is_alive():
            return None
        now = time.perf_counter()
        if now < self._next_attempt_monotonic:
            return None
        self._next_attempt_monotonic = now + RETRY_INTERVAL_S
        self._thread = threading.Thread(
            target=self._run, args=(session_type,), name=f"lmu-{self._subject}-probe", daemon=True
        )
        self._thread.start()
        return None

    def _run(self, session_type: SessionType) -> None:
        try:
            answer = self._fetch(session_type)
        except BaseException as exc:  # re-raised by poll() on the tracking thread
            self._error = exc
            return
        if answer is None:
            return
        with self._lock:
            if session_type is not self._session_type:
                # Discipline changed while in flight; discard the stale answer.
                logger.info(
                    "LMU REST discarding stale %s of %s (now probing %s)",
                    self._subject,
                    session_type.value,
                    self._session_type.value if self._session_type else None,
                )
                return
            self._answer = answer
        logger.info("LMU REST %s of %s: %s", self._subject, session_type.value, answer)


class ScheduledSessionLengthProbe(SessionTypeProbe[float]):
    """The scheduled length of the discipline, in seconds."""

    def __init__(self, fetch: Callable[[SessionType], Optional[float]] = fetch_scheduled_session_length_s):
        super().__init__(fetch, "scheduled length")


class CarsCollideProbe(SessionTypeProbe[bool]):
    """Whether the discipline's cars are solid to each other."""

    def __init__(self, fetch: Callable[[SessionType], Optional[bool]] = fetch_cars_collide):
        super().__init__(fetch, "cars collide")
