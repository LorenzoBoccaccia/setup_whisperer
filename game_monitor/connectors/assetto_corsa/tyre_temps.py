# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reading the AC-family physics page's tyre temperatures.

AC and ACC publish `tyreCoreTemperature` plus `tyreTempI`/`M`/`O` bands. A build
may never write the bands (leaving zeroed shared memory), so presence is latched
from readings; when absent the core stands in for all three.
"""

from __future__ import annotations

from typing import List

from models.core.game_quirks import CapabilityLatch, values_look_populated
from models.telemetry import TyreTemps, resolve_tyre_temps

WHEEL_COUNT = 4


def read_tyre_temps(physics, surface_latch: CapabilityLatch) -> List[TyreTemps]:
    """Four wheels' temperatures, bands filled from the core if absent; updates `surface_latch`."""
    bands = [
        (
            float(physics.tyreTempI[i]),
            float(physics.tyreTempM[i]),
            float(physics.tyreTempO[i]),
        )
        for i in range(WHEEL_COUNT)
    ]
    # All twelve zero means an unwritten field; one zero wheel can be in the air.
    populated = values_look_populated([value for wheel in bands for value in wheel])
    surface_latch.observe(populated)

    temps = []
    for i in range(WHEEL_COUNT):
        inner, middle, outer = bands[i] if populated else (None, None, None)
        temps.append(
            resolve_tyre_temps(
                inner=inner,
                middle=middle,
                outer=outer,
                core=float(physics.tyreCoreTemperature[i]),
            )
        )
    return temps
