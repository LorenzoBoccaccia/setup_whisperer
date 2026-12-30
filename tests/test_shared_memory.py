# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""PublishedPage: a page another program publishes is attached only once it
exists, so its absence is never mistaken for a zeroed page."""

import ctypes
import unittest
from unittest.mock import patch

from game_monitor.connectors.shared_memory import PublishedPage

TARGET_NAMED_MAPPING = "game_monitor.connectors.shared_memory.named_mapping_exists"
TARGET_MMAP = "game_monitor.connectors.shared_memory.mmap.mmap"


class _Page(ctypes.Structure):
    _fields_ = [("value", ctypes.c_int32)]


class TestPublishedPage(unittest.TestCase):
    def test_absent_page_yields_nothing_and_mints_no_phantom(self):
        page = PublishedPage("absent", _Page)
        with patch(TARGET_NAMED_MAPPING, return_value=False), patch(TARGET_MMAP) as mock_mmap:
            self.assertIsNone(page.read())
        mock_mmap.assert_not_called()

    def test_attaches_once_the_publisher_starts(self):
        page = PublishedPage("late", _Page)
        with patch(TARGET_NAMED_MAPPING, return_value=False):
            self.assertIsNone(page.read())

        with patch(TARGET_NAMED_MAPPING, return_value=True), \
             patch(TARGET_MMAP, return_value=bytes(_Page(value=7))):
            self.assertEqual(page.read().value, 7)

    def test_unprobeable_platform_falls_through_to_open(self):
        # Off-Windows the probe returns None; the open must still be attempted.
        page = PublishedPage("unprobeable", _Page)
        with patch(TARGET_NAMED_MAPPING, return_value=None), \
             patch(TARGET_MMAP, return_value=bytes(_Page())) as mock_mmap:
            page.read()
        mock_mmap.assert_called_once()


if __name__ == "__main__":
    unittest.main()
