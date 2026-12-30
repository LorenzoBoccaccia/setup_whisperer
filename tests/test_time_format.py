# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from utils.time_format import format_laptime

class TestTimeFormat(unittest.TestCase):
    def test_format_laptime(self):
        self.assertEqual(format_laptime(0), "0.000")
        self.assertEqual(format_laptime(-1), "0.000")

        self.assertEqual(format_laptime(45.678), "45.678")
        self.assertEqual(format_laptime(9.123), "9.123")

        self.assertEqual(format_laptime(65.123), "1:05.123")
        self.assertEqual(format_laptime(88.456), "1:28.456")

        # 59.9999 -> 60.000 -> 1:00.000
        self.assertEqual(format_laptime(59.9999), "1:00.000")

        # 1:59.9999 -> 2:00.000
        self.assertEqual(format_laptime(119.9999), "2:00.000")

if __name__ == '__main__':
    unittest.main()
