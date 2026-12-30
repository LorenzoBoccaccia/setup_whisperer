# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import gc
import unittest
import weakref

from utils.gc_tuning import _GEN0_THRESHOLD, tune_gc_for_realtime


class _Node:
    """Cycle bait: only the cycle collector can free a pair of these."""

    def __init__(self):
        self.peer = None


class TestTuneGcForRealtime(unittest.TestCase):
    def setUp(self):
        self._original_threshold = gc.get_threshold()
        self.addCleanup(lambda: gc.set_threshold(*self._original_threshold))
        # Undo the permanent generation so a tuned run cannot leak state into
        # the rest of the suite.
        self.addCleanup(gc.unfreeze)

    def test_raises_gen0_threshold_so_full_passes_are_rarer(self):
        gc.set_threshold(700, 10, 10)

        tune_gc_for_realtime()

        self.assertEqual(gc.get_threshold()[0], _GEN0_THRESHOLD)

    def test_leaves_gen1_and_gen2_pacing_untouched(self):
        gc.set_threshold(700, 11, 12)

        tune_gc_for_realtime()

        self.assertEqual(gc.get_threshold()[1:], (11, 12))

    def test_freezes_the_startup_heap_out_of_later_collections(self):
        gc.unfreeze()

        tune_gc_for_realtime()

        # The import-time heap is immortal, so it belongs in the permanent
        # generation where no later pass has to walk it.
        self.assertGreater(gc.get_freeze_count(), 0)

    def test_still_collects_cycles_allocated_after_tuning(self):
        tune_gc_for_realtime()

        left, right = _Node(), _Node()
        left.peer, right.peer = right, left
        witness = weakref.ref(left)
        del left, right

        gc.collect()

        # Tuning trades pause frequency for retained garbage -- never for a
        # leak. Anything allocated after the freeze is still collectable.
        self.assertIsNone(witness())


if __name__ == "__main__":
    unittest.main()
