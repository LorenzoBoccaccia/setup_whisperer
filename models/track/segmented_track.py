# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""SegmentedTrack class for managing track information and laps."""

import logging
from typing import Optional

from models.telemetry import PlayerTelemetryLap

from .segmented_lap import SegmentedLap

logger = logging.getLogger(__name__)


class SegmentedTrack:
    SEGMENT_LENGTH = 10

    def __init__(self, simulatorName, trackName, layoutLength):
        logger.info(f"TrackInfo Init: Sim='{simulatorName}' Track='{trackName}' Len={layoutLength}")
        self.simulatorName = simulatorName
        self.trackName = trackName
        self._reference_lap: Optional[SegmentedLap] = None
        self.last_player_lap: Optional[SegmentedLap] = None
        self.last_player_lap_telemetry: Optional[PlayerTelemetryLap] = None
        self.layoutLength = layoutLength

    @property
    def reference_lap(self) -> Optional[SegmentedLap]:
        return self._reference_lap

    @reference_lap.setter
    def reference_lap(self, value: Optional[SegmentedLap]):
        self._reference_lap = value
