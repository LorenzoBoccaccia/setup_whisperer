# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from enum import Enum


class GameState(Enum):
    """Session data-availability states.

    DISCONNECTED: game not running; IDLE: running with no data to create a
    TelemetrySession; LOADED: car and track data available; ACTIVE: driver and
    player telemetry available to RaceEngineer.
    """

    DISCONNECTED = "disconnected"
    IDLE = "idle"
    LOADED = "loaded"
    ACTIVE = "active"
