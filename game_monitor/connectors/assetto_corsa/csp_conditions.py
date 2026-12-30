# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Track wetness from Custom Shaders Patch, republished by Setup Whisperer's CSP app on a named page."""

import logging
import time
from typing import Callable, Optional

from game_monitor.connectors.shared_memory import PublishedPage
from models.core.game_quirks import CapabilityLatch

from .memory_layout import SetupWhispererConditions

logger = logging.getLogger(__name__)


class CspConditions:
    """Reads the Setup Whisperer app's page, trusting it only while `sequence` keeps advancing."""

    PAGE_NAME = "SetupWhisperer.Conditions.v1"
    PUBLISH_PERIOD_S = 10.0
    STALE_AFTER_S = 3 * PUBLISH_PERIOD_S

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._page = PublishedPage(self.PAGE_NAME, SetupWhispererConditions)
        self._clock = clock
        self._sequence: Optional[int] = None
        self._advanced_at: Optional[float] = None
        self._delivered = CapabilityLatch()

    def track_wetness(self) -> Optional[float]:
        """Track wetness 0 (dry) to 1 while the app is live, else None.

        Uses the wetter of surface film (`rainWetness`) and standing water (`rainWater`).
        """
        page = self._page.read()
        live = page is not None and self._is_live(page)
        self._delivered.observe(live)
        return max(page.rainWetness, page.rainWater) if live else None

    @property
    def known_absent(self) -> bool:
        """True once looked for, as long as the app has never been seen live."""
        return self._delivered.known_absent

    def close(self) -> None:
        self._page.close()

    def _is_live(self, page: SetupWhispererConditions) -> bool:
        now = self._clock()
        if page.sequence != self._sequence:
            if self._sequence is not None:
                self._advanced_at = now
                logger.info(
                    "CSP conditions #%d: wetness=%.2f water=%.2f rain=%.2f",
                    page.sequence,
                    page.rainWetness,
                    page.rainWater,
                    page.rainIntensity,
                )
            self._sequence = page.sequence
        return self._advanced_at is not None and now - self._advanced_at <= self.STALE_AFTER_S
