# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compatibility re-export of telemetry/session models.

Do not delete: stored lap pickles resolve classes by this module path.
"""

from models.session import (
    RaceType,
    SessionDriverEntry,
    SessionFlag,
    SessionStatus,
    SessionType,
    TelemetrySession,
)
from models.telemetry import (
    DriverTelemetry,
    PlayerTelemetry,
    PlayerTelemetryLap,
    TelemetryLap,
    TelemetrySegment,
    WheelCompoundData,
    WheelData,
)

__all__ = [
    "DriverTelemetry",
    "PlayerTelemetry",
    "PlayerTelemetryLap",
    "RaceType",
    "SessionDriverEntry",
    "SessionFlag",
    "SessionStatus",
    "SessionType",
    "TelemetryLap",
    "TelemetrySegment",
    "TelemetrySession",
    "WheelCompoundData",
    "WheelData",
]


