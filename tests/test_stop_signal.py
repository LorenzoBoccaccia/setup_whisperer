# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""A stop signal is recorded for the main loop, never acted on inside the handler."""

import signal
import unittest

from main import StopSignal


class StopSignalTest(unittest.TestCase):
    def setUp(self):
        self._handlers = {stop: signal.getsignal(stop) for stop in StopSignal.SIGNALS}

    def tearDown(self):
        for stop, handler in self._handlers.items():
            signal.signal(stop, handler)

    def test_nothing_is_received_before_a_stop_signal(self):
        self.assertIsNone(StopSignal().received)

    def test_each_stop_signal_is_recorded(self):
        for stop in StopSignal.SIGNALS:
            with self.subTest(signal=stop.name):
                stop_signal = StopSignal()
                signal.raise_signal(stop)
                self.assertEqual(stop_signal.received, stop)


if __name__ == "__main__":
    unittest.main()
