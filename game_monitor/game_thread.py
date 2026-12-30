# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dedicated thread owning PygameController and connector lifecycle."""

from __future__ import annotations

import logging
import threading
from typing import Optional

from controller import PygameController
from storage.database import DatabaseManager
from storage.lap_recordings import LapRecordings
from voice.voice_client import VoiceClient

logger = logging.getLogger(__name__)


class GameThread:
    """Manages PygameController lifecycle in a dedicated thread."""


    def __init__(
        self,
        voice_client: VoiceClient,
        db_manager: DatabaseManager,
        lap_recordings: Optional[LapRecordings] = None,
    ) -> None:
        self._voice_client = voice_client
        self._db_manager = db_manager
        self._lap_recordings = lap_recordings
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._controller: Optional[PygameController] = None
        self._lock = threading.Lock()
        
    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                logger.info("GameThread: Already running, ignoring start() call")
                return
            
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            logger.info("GameThread: Started game thread")
    
    def stop(self) -> None:
        thread_to_join = None
        with self._lock:
            logger.info("GameThread: Stopping...")
            self._stop_event.set()

            if self._controller is not None:
                try:
                    self._controller._shutdown()
                except Exception as exc:
                    logger.error(f"GameThread: Error during controller shutdown: {exc}", exc_info=True)
            
            thread_to_join = self._thread

        # Outside the lock to avoid deadlock.
        if thread_to_join is not None:
            thread_to_join.join(timeout=5.0)
            if thread_to_join.is_alive():
                logger.warning("GameThread: Thread did not terminate within timeout")
            
            with self._lock:
                self._thread = None
            
            logger.info("GameThread: Stopped")
    
    def _run(self) -> None:
        logger.info("GameThread: Initializing controller...")
        
        try:
            with self._lock:
                if self._stop_event.is_set():
                    logger.info("GameThread: Stop requested before controller creation")
                    return
                
                self._controller = PygameController(
                    voice_client=self._voice_client,
                    db_manager=self._db_manager,
                    lap_recordings=self._lap_recordings,
                )
            
            logger.info("GameThread: Controller created, starting main loop...")
            self._controller.start()
            
        finally:
            logger.info("GameThread: Controller loop exited")
            if self._controller:
                try:
                    self._controller._cleanup()
                except Exception:
                    logger.exception("GameThread: Error during controller cleanup")

            with self._lock:
                self._controller = None
    
    def is_alive(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()
