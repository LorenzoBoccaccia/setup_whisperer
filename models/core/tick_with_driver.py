# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TypeAlias

from models.session import TelemetrySession
from models.telemetry import DriverTelemetry

DriverInfo: TypeAlias = Mapping[str, DriverTelemetry]


class ITickWithDriver(ABC):
    @abstractmethod
    def tick_with_driver_info(self, driver_info: DriverInfo, current_session: TelemetrySession) -> None:
        pass
