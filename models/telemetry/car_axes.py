# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The connectors' shared world frame, seen from the car.

Right-handed, y up; turning from +x towards +z is turning right, so the car's
left is its forward direction (x, z) turned to (z, -x).
"""

import math
from typing import Tuple


def left_of(forward_x: float, forward_z: float) -> Tuple[float, float]:
    """The direction to the left of a forward direction, at the same length."""
    return forward_z, -forward_x


def to_car_axes(forward_x: float, forward_z: float, x: float, z: float) -> Tuple[float, float]:
    """A world XZ vector as (along the car's nose, towards the car's left)."""
    length = math.hypot(forward_x, forward_z)
    left_x, left_z = left_of(forward_x, forward_z)
    return (x * forward_x + z * forward_z) / length, (x * left_x + z * left_z) / length


def angle_off_nose(forward_x: float, forward_z: float, x: float, z: float) -> float:
    """Radians a world XZ direction points off the car's nose, + towards its left."""
    along, leftward = to_car_axes(forward_x, forward_z, x, z)
    return math.atan2(leftward, along)


def axis_angle_off_nose(forward_x: float, forward_z: float, x: float, z: float) -> float:
    """Radians a world XZ axis lies off the car's nose, + towards its left.

    An axis is a line, so the vector along it may point either way and the
    angle is within +-pi/2. A zero vector names no axis and raises.
    """
    along, leftward = to_car_axes(forward_x, forward_z, x, z)
    return math.atan(leftward / along)
