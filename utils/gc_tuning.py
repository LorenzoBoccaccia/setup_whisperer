# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Garbage-collector tuning that keeps full passes from stalling realtime loops.

Freezes the import-time heap and raises the gen-0 threshold so full collections
over long-lived telemetry frames become rare. Cycle collection stays enabled.
"""

import gc
import logging

logger = logging.getLogger(__name__)

# Smallest gen-0 threshold that kept every pause inside the overlay's 100 ms frame budget.
_GEN0_THRESHOLD = 100_000


def tune_gc_for_realtime() -> None:
    """Keep full GC passes from stalling the realtime loops.

    Call once, after startup has allocated its permanent heap (voice model,
    database, connectors) and before the game and overlay threads start.
    Only the objects alive at this point are frozen; everything allocated
    later -- telemetry frames above all -- is still collected as normal.
    """
    _, gen1_threshold, gen2_threshold = gc.get_threshold()
    gc.set_threshold(_GEN0_THRESHOLD, gen1_threshold, gen2_threshold)

    # Collect first so the permanent generation inherits live startup objects
    # rather than whatever garbage import time happened to leave behind.
    gc.collect()
    gc.freeze()

    logger.info(
        "GC tuned for realtime: gen0 threshold %d, %d startup objects frozen",
        _GEN0_THRESHOLD,
        gc.get_freeze_count(),
    )
