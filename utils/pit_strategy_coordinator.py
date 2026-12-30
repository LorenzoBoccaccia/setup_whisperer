# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pit strategy coordination wrapper for managing pit planning operations."""

import logging
from typing import Optional

from coaching.pit_planner import PitPlanner, RaceStrategy
from models.telemetry import PlayerTelemetry
from models.session import TelemetrySession

logger = logging.getLogger(__name__)


class PitStrategyCoordinator:
    """
    Coordinates pit strategy operations including multipliers, session adjustments,
    and strategy recalculation. Acts as a facade over PitPlanner.
    """

    FUEL_MULTIPLIER_SETTING = "fuel_multiplier"
    TIRE_MULTIPLIER_SETTING = "tire_multiplier"

    def __init__(self, pit_planner: PitPlanner, db_manager):
        if pit_planner is None:
            raise ValueError("pit_planner is required")
        if db_manager is None:
            raise ValueError("db_manager is required")

        self._pit_planner = pit_planner
        self._db_manager = db_manager

        self._fuel_multiplier = self._load_multiplier(
            self.FUEL_MULTIPLIER_SETTING, default=1.0
        )
        self._tire_multiplier = self._load_multiplier(
            self.TIRE_MULTIPLIER_SETTING, default=1.0
        )

        self._pit_planner.set_multipliers(self._fuel_multiplier, self._tire_multiplier)

    def _load_multiplier(self, setting_name: str, default: float = 1.0) -> float:
        stored_value = self._db_manager.load_setting(setting_name)
        return float(stored_value) if stored_value else default

    @property
    def fuel_multiplier(self) -> float:
        return self._fuel_multiplier

    @property
    def tire_multiplier(self) -> float:
        return self._tire_multiplier

    @property
    def current_strategy(self) -> Optional[RaceStrategy]:
        return self._pit_planner.current_strategy

    def set_multipliers(self, fuel: Optional[float] = None, tire: Optional[float] = None) -> None:
        """
        Update fuel and/or tire multipliers.

        Args:
            fuel: New fuel multiplier (if None, keeps current)
            tire: New tire multiplier (if None, keeps current)
        """
        if fuel is not None:
            self._fuel_multiplier = max(0.0, fuel)
            self._db_manager.save_setting(
                self.FUEL_MULTIPLIER_SETTING, str(self._fuel_multiplier)
            )

        if tire is not None:
            self._tire_multiplier = max(0.0, tire)
            self._db_manager.save_setting(
                self.TIRE_MULTIPLIER_SETTING, str(self._tire_multiplier)
            )

        self._pit_planner.set_multipliers(self._fuel_multiplier, self._tire_multiplier)
        logger.info(
            f"PSC - Multipliers updated: fuel={self._fuel_multiplier}, tire={self._tire_multiplier}"
        )

    def set_fuel_multiplier(self, value: float) -> None:
        self.set_multipliers(fuel=value)

    def set_tire_multiplier(self, value: float) -> None:
        self.set_multipliers(tire=value)

    def set_session_info(self, session: TelemetrySession) -> None:
        self._pit_planner.session_info = session

    def request_initial_strategy(self, player: Optional[PlayerTelemetry]) -> Optional[RaceStrategy]:
        return self._pit_planner.request_initial_strategy(player)

    def recalculate_from_ui(self, session: TelemetrySession) -> Optional[RaceStrategy]:
        """
        Recalculate pit strategy after a UI-driven session total adjustment.

        Args:
            session: The updated session info

        Returns:
            The recalculated strategy or None
        """
        if session is None:
            raise ValueError("session is required to recalculate pit strategy from UI")

        self._pit_planner.session_info = session
        return self._pit_planner.request_initial_strategy(None)
