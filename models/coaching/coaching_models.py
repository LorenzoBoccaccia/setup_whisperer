# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass
from typing import Optional

from models.track import SegmentedLap


@dataclass(frozen=True)
class CoachLapSnapshot:
    reference_lap: Optional[SegmentedLap]
    last_player_lap: Optional[SegmentedLap]
    live_player_lap: Optional[SegmentedLap]