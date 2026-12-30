# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import logging
import threading
from typing import Callable, Dict, Iterable, Optional

from game_monitor.connectors.assetto_corsa import AssettoCorsa, AssettoCorsaConnector
from game_monitor.connectors.beamng.beamng_connector import BeamNGConnector
from game_monitor.connectors.assetto_corsa_competizione import AssettoCorsaCompetizioneConnector
from game_monitor.connectors.lmu import LMUConnector, LeMansUltimate
from game_monitor.connectors.tracking_connector import TrackingConnector
from storage.lap_recordings import LapRecordings

from voice.voice_client import VoiceClient

logger = logging.getLogger(__name__)


class ConnectorManager:
    """Chooses and runs a single connector for an active game on a background thread.
    
    Only one connector is active at a time. If multiple games are running,
    only the first detected game's connector will be started.
    """

    def __init__(
        self,
        voice_client: VoiceClient,
        connector_factories: Dict[str, Callable[[], TrackingConnector]] = None,
        running_games_resolver: Callable[[], Iterable[str]] = None,
        idle_poll_interval_seconds: float = 5.0,
        active_poll_interval_seconds: float = 60.0,
        lap_recordings: Optional[LapRecordings] = None,
    ) -> None:
        self._voice_client = voice_client
        self._lap_recordings = lap_recordings
        self._connector_factories = connector_factories or self._default_factories()
        self._running_games_resolver = running_games_resolver or self._default_game_resolver
        self._idle_poll_interval_seconds = idle_poll_interval_seconds
        self._active_poll_interval_seconds = active_poll_interval_seconds
        self._active_connectors: Dict[str, TrackingConnector] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def _default_factories(self) -> Dict[str, Callable[[], TrackingConnector]]:
        factories = {
            AssettoCorsa.PROCESS_NAME: self._factory(AssettoCorsaConnector),
            AssettoCorsaCompetizioneConnector.PROCESS_NAME: self._factory(AssettoCorsaCompetizioneConnector),
        }
        for process_name in BeamNGConnector.PROCESS_NAMES:
            factories[process_name] = self._factory(BeamNGConnector)
        for process_name in LeMansUltimate.PROCESS_NAMES:
            factories[process_name] = self._factory(LMUConnector)
        return factories

    def _factory(self, connector_type: type[TrackingConnector]) -> Callable[[], TrackingConnector]:
        return lambda: connector_type(voice_client=self._voice_client, lap_recordings=self._lap_recordings)


    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the manager and active connector, joining the manager thread first."""
        logger.info("ConnectorManager: Stopping all connectors...")
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                logger.warning("ConnectorManager: Manager thread did not terminate within timeout")
        for game_id, connector in list(self._active_connectors.items()):
            logger.info(f"ConnectorManager: Stopping connector for {game_id}")
            connector.stop()
        self._active_connectors.clear()
        logger.info("ConnectorManager: Stopped successfully")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            has_running_games = self._sync_connectors()
            wait_seconds = self._active_poll_interval_seconds if has_running_games else self._idle_poll_interval_seconds
            self._stop_event.wait(wait_seconds)

    def _sync_connectors(self) -> bool:
        running_games = set(self._running_games_resolver())
        logger.info(f"ConnectorManager: Running games detected: {running_games}")

        for game_id in list(self._active_connectors.keys()):
            if game_id not in running_games:
                logger.info(f"ConnectorManager: Stopping connector for {game_id}")
                self._active_connectors[game_id].stop()
                del self._active_connectors[game_id]

        if self._active_connectors:
            return True

        if running_games:
            game_id = next(iter(running_games))
            connector_factory = self._connector_factories.get(game_id, self._fallback_factory)
            logger.info(f"ConnectorManager: Starting connector for {game_id}")
            connector = connector_factory()
            connector.start()

            if not connector.is_running():
                logger.warning(f"ConnectorManager: Connector for {game_id} did not start; will retry on next poll")
                connector.stop()
                return True

            self._active_connectors[game_id] = connector
            logger.info(f"ConnectorManager: Connector started for {game_id}")

        return bool(running_games)



    def _default_game_resolver(self) -> Iterable[str]:
        """Which known games are running; names come from the factory registry."""
        import psutil
        known_games = set(self._connector_factories)
        running = [p.name() for p in psutil.process_iter(['name'])]
        return [g for g in running if g in known_games]

    @staticmethod
    def _fallback_factory() -> TrackingConnector:
        raise NotImplementedError("No fallback connector available")

    def active_connectors(self) -> Iterable[TrackingConnector]:
        return list(self._active_connectors.values())
