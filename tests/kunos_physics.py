# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Kunos physics pages as AC and ACC publish them while the car is running."""

from game_monitor.connectors.assetto_corsa.memory_layout import AcsVec3


def rolling_straight(physics):
    """The page of a car facing +z, heading 0, with every tyre in line with it."""
    for wheel in range(4):
        physics.tyreContactHeading[wheel] = AcsVec3(0.0, 0.0, 1.0)
    return physics
