# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resolve which car a Le Mans Ultimate livery is.

Liveries are resolved against the sim's installed content list (see `lmu_rest`);
this module only names each vehicle package, the folder LMU installs a car into
and its physics identity.
"""

import logging

logger = logging.getLogger(__name__)


# Package folder -> the name laps are stored under; editing a name splits a car's history.
_CAR_NAME_BY_PACKAGE = {
    "911GT3R_2024": "Porsche 911 LMGT3 R (992)",
    "992S_PC_2023": "Porsche 992 S Pace Car",
    "ADESS_AD25_2026": "ADESS AD25 LMP3",
    "Alpine_A424_2024": "Alpine A424",
    "Aston_Martin_Valkyrie_2025": "Aston Martin Valkyrie AMR LMH",
    "Aston_Martin_Vantage_AMR_2023": "Aston Martin Vantage AMR",
    "BMW_M4_LMGT3_2023": "BMW M4 LMGT3",
    "BMW_M_Hybrid_V8_2023": "BMW M Hybrid V8",
    "Cadillac_V-lmdh_2023": "Cadillac V-Series.R",
    "Chevrolet_C8R_LM_2023": "Chevrolet Corvette C8.R",
    "Corvette_Z06GT3R_2023": "Chevrolet Corvette Z06 LMGT3.R",
    "Duqueine_D09LMP3_2026": "Duqueine D09 P3",
    "Ferrari_296GT3_2023": "Ferrari 296 LMGT3",
    "Ferrari_488GTE_LM_2023": "Ferrari 488 GTE Evo",
    "Ferrari_499P_2023": "Ferrari 499P",
    "Ford_Mustang_GT3_2024": "Ford Mustang LMGT3",
    "Genesis_GMR001_2026": "Genesis GMR-001",
    "Ginetta_G61Evo_2025": "Ginetta G61-LT-P3 Evo",
    "Isotta_Tipo6_2024": "Isotta Fraschini Tipo 6-C",
    "Lamborghini_Huracan_GT3_2024": "Lamborghini Huracán LMGT3 Evo 2",
    "Lamborghini_SC63_2024": "Lamborghini SC63",
    "LexusRCF_GT3_2024": "Lexus RC F LMGT3",
    "Ligier_JSP325_2025": "Ligier JS P325",
    # Two packages, one car: the Logitech G Challenge ships its own copy of the
    # 720S. Sharing a name pools their laps, which is right — it is one car.
    "McLaren_720sGChallenge_2026": "McLaren 720S LMGT3 Evo",
    "McLaren_720sGT3Evo_2023": "McLaren 720S LMGT3 Evo",
    "Mercedes_AMGGT3Evo_2025": "Mercedes-AMG LMGT3",
    "Oreca_07_ELMS_2023": "Oreca 07",
    "Oreca_07_LM_2023": "Oreca 07",
    "Peugeot_9x8_2023": "Peugeot 9X8",
    "Peugeot_9x8_2024": "Peugeot 9X8",
    "Porsche_911RSR-19_2023": "Porsche 911 RSR-19",
    "Porsche_963_2023": "Porsche 963",
    "SGC_007_2023": "Glickenhaus SCG 007 LMH",
    "Toyota_GR10_2023": "Toyota GR010 Hybrid",
    "Vandervell_680_2023": "Vanwall Vandervell 680",
    "Vantage_AMR_GT3Evo_2024": "Aston Martin Vantage AMR LMGT3 Evo",
}

UNKNOWN_CAR = "Unknown"


class CarCatalog:
    """Names the car behind every installed livery, built once from the content list."""

    def __init__(self, package_by_livery: dict[str, str]):
        self._package_by_livery = package_by_livery
        # Report each unnameable livery once per catalogue, not once per frame.
        self._reported: set[str] = set()

    @property
    def livery_count(self) -> int:
        return len(self._package_by_livery)

    def car_name(self, livery_name: str) -> str:
        """The car model for a livery, or UNKNOWN_CAR plus a one-time warning.

        Unknown is logged (the caller's laps are discarded) but never fatal.
        """
        package = self._package_by_livery.get(livery_name)
        if package is None:
            self._report(
                livery_name,
                f"LMU: livery {livery_name!r} is not in the sim's installed-car "
                f"list, so its laps cannot be attributed to a car",
            )
            return UNKNOWN_CAR

        car_name = _CAR_NAME_BY_PACKAGE.get(package)
        if car_name is None:
            self._report(
                package,
                f"LMU: no car name for vehicle package {package!r} (seen on "
                f"livery {livery_name!r}). Add it to _CAR_NAME_BY_PACKAGE in "
                f"game_monitor/connectors/lmu/car_mapping.py",
            )
            return UNKNOWN_CAR

        return car_name

    def _report(self, key: str, message: str) -> None:
        if key in self._reported:
            return
        self._reported.add(key)
        logger.warning("%s", message)
