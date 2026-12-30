# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where the Kunos shared-memory pages AC and ACC publish read differently from the model."""


def describes_a_car(physics) -> bool:
    """Whether a Kunos physics page is simulating the player's car yet.

    AC and ACC publish the page live with every car field zero before the car
    spawns; a simulated car's tyres always point somewhere.
    """
    return any(heading.x or heading.z for heading in physics.tyreContactHeading)


def gear_from_kunos(kunos_gear: int) -> int:
    """The model's gear for a Kunos page's: the page counts reverse as 0 and neutral as 1, the model -1 and 0."""
    return kunos_gear - 1


def clutch_from_kunos(kunos_clutch: float) -> float:
    """Clutch pedal travel for a Kunos page's clutch, which reads 1 with the pedal up and 0 with it down."""
    return 1.0 - kunos_clutch
