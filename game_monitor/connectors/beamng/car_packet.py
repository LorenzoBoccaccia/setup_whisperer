# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The mod's car struct, decoded.

Layout must stay in lockstep with getStructDefinition() in
lua/vehicle/protocols/setupwhisperer.lua (ffi.cdef'd, C-native standard alignment).
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict

from utils.constants import STANDARD_GRAVITY_MS2

# '=' keeps native sizes with no alignment padding; every field after magic[4]
# is 4 bytes wide, so C's natural alignment agrees.
#   magic[4] timeMs vehId | 17 floats (pos/vel/acc/dir/up, speed, rpm) |
#   gear | 10 floats (pedals, fuel, temps, ride heights) | 20 wheel arrays x 4 |
#   flags damage
CAR_FORMAT = "=4sIi" + "f" * 17 + "i" + "f" * 10 + "f" * 80 + "If"
CAR_FIELDS = (
    "magic timeMs vehId "
    "posX posY posZ velX velY velZ accX accY accZ dirX dirY dirZ upX upY upZ "
    "speed rpm gear throttle brake clutch steering "
    "fuel fuelCapacity engTemp oilTemp rideHeightFront rideHeightRear"
).split()
CAR_ARRAYS = (
    "wheelSpeed slip slipVelLat load brakeTemp brakeCoreTemp tyrePressure "
    "camber toe caster sai "
    "suspTravel "
    "tyreTemp tyreTempInner tyreTempMiddle tyreTempOuter tyreTempCore "
    "tyreWorkingTemp tyreCondition tyreGrip"
).split()
CAR_TAIL = "flags damage".split()

CAR_PACKET_BYTES = struct.calcsize(CAR_FORMAT)

SW_ABS_ACTIVE = 1 << 0
SW_TC_ACTIVE = 1 << 1
SW_ESC_ACTIVE = 1 << 2
SW_HANDBRAKE = 1 << 3
SW_ENGINE_ON = 1 << 4
SW_HAS_ABS = 1 << 5
SW_HAS_ESC = 1 << 6
SW_SHIFT_LIGHT = 1 << 7
# Tyre readings came from an installed tyre model rather than the mod's
# defaults, which a consumer would otherwise mistake for measurements.
SW_TYRE_MEASURED = 1 << 8

# Slot order is FL, FR, RL, RR, pinned in the mod by the jbeam's own wheel names.
WHEEL_SLOTS = 4

# Below this the contact patch is barely moving and a slip ratio built on it is
# division by noise, so both slip channels report zero instead.
_SLIP_GROUND_FLOOR_MS = 0.5


def decode_car(data: bytes) -> Dict[str, Any]:
    if len(data) != CAR_PACKET_BYTES:
        return {"_error": f"expected {CAR_PACKET_BYTES} bytes, got {len(data)}"}
    values = list(struct.unpack(CAR_FORMAT, data))
    out: Dict[str, Any] = {}
    for name in CAR_FIELDS:
        out[name] = values.pop(0)
    for name in CAR_ARRAYS:
        out[name] = [round(values.pop(0), 4) for _ in range(WHEEL_SLOTS)]
    for name in CAR_TAIL:
        out[name] = values.pop(0)
    out["magic"] = out["magic"].decode("ascii", "replace")
    return out


def slip_ratio_and_angle(car: Dict[str, Any], slot: int) -> tuple[float, float]:
    """Dimensionless slip ratio and slip angle (rad) from slip velocities (m/s).

    Sign follows LMU: negative is locking, positive is spinning.
    """
    ground = abs(car["wheelSpeed"][slot])
    if ground < _SLIP_GROUND_FLOOR_MS:
        return 0.0, 0.0
    longitudinal = car["slip"][slot]
    lateral = car["slipVelLat"][slot]
    return longitudinal / ground, math.atan2(lateral, ground)


def wheel_rps(car: Dict[str, Any], slot: int, radius_m: float = 0.33) -> float:
    """Revolutions per second at the contact patch, from linear speed and a nominal radius."""
    if radius_m <= 0:
        return 0.0
    return car["wheelSpeed"][slot] / (2.0 * math.pi * radius_m)


def wheel_steer_angle_rad(car: Dict[str, Any], slot: int) -> float:
    """Where the wheel points off the car's nose, + towards the car's left.

    Toe is + toe-in at every corner, so left wheels need the sign flipped.
    """
    toe_in = math.radians(car["toe"][slot])
    return -toe_in if slot % 2 == 0 else toe_in


def car_frame_g(car: Dict[str, Any]) -> tuple[float, float, float]:
    """(longitudinal, lateral, vertical) acceleration in g: + accelerating, + towards the car's left, + upward."""
    return car["accY"] / STANDARD_GRAVITY_MS2, -car["accX"] / STANDARD_GRAVITY_MS2, car["accZ"] / STANDARD_GRAVITY_MS2


def flag_set(car: Dict[str, Any], bit: int) -> bool:
    return bool(int(car["flags"]) & bit)
