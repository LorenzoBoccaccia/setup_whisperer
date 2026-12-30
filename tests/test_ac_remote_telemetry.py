# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the AC UDP remote-telemetry client (live ABS/TC booleans)."""

import struct
import unittest
from unittest.mock import MagicMock

from game_monitor.connectors.assetto_corsa.remote_telemetry import (
    _HANDSHAKE,
    _HANDSHAKE_RESPONSE_SIZE,
    _IDX_ABS_IN_ACTION,
    _IDX_TC_IN_ACTION,
    _OP_HANDSHAKE,
    _OP_SUBSCRIBE_UPDATE,
    _RT_CAR_INFO,
    ACRemoteTelemetryClient,
)


def _rt_car_info_packet(*, abs_in_action: bool, tc_in_action: bool) -> bytes:
    fields = list(_RT_CAR_INFO.unpack(bytes(_RT_CAR_INFO.size)))
    fields[_IDX_ABS_IN_ACTION] = abs_in_action
    fields[_IDX_TC_IN_ACTION] = tc_in_action
    return _RT_CAR_INFO.pack(*fields)


def _make_client(recv_packets) -> ACRemoteTelemetryClient:
    """Client with a mocked socket that yields recv_packets, then EWOULDBLOCK."""
    client = ACRemoteTelemetryClient.__new__(ACRemoteTelemetryClient)
    client._addr = ("127.0.0.1", 9996)
    client._sock = MagicMock()
    client._sock.recvfrom.side_effect = [
        *((pkt, client._addr) for pkt in recv_packets),
        BlockingIOError(),
    ]
    client._subscribed = False
    client._last_handshake_sent = None
    client._last_packet_at = None
    client._abs_in_action = False
    client._tc_in_action = False
    return client


class TestWireFormat(unittest.TestCase):
    def test_rt_car_info_matches_documented_328_bytes(self):
        self.assertEqual(_RT_CAR_INFO.size, 328)

    def test_handshake_is_three_ints(self):
        self.assertEqual(_HANDSHAKE.size, 12)


class TestHandshakeFlow(unittest.TestCase):
    def test_handshake_response_triggers_subscribe(self):
        client = _make_client([bytes(_HANDSHAKE_RESPONSE_SIZE)])
        self.assertIsNone(client.poll_aid_flags(now=0.0))
        sent_ops = [
            struct.unpack("iii", call.args[0])[2]
            for call in client._sock.sendto.call_args_list
        ]
        self.assertEqual(sent_ops, [_OP_HANDSHAKE, _OP_SUBSCRIBE_UPDATE])
        self.assertTrue(client._subscribed)

    def test_handshake_retries_on_interval_not_every_poll(self):
        client = _make_client([])
        client._sock.recvfrom.side_effect = BlockingIOError()
        client.poll_aid_flags(now=0.0)
        client.poll_aid_flags(now=1.0)  # within retry window: no resend
        client.poll_aid_flags(now=2.5)  # past window: resend
        self.assertEqual(client._sock.sendto.call_count, 2)

    def test_port_unreachable_resets_to_unsubscribed(self):
        client = _make_client([])
        client._subscribed = True
        client._last_packet_at = 0.0
        client._sock.recvfrom.side_effect = ConnectionResetError()
        self.assertIsNone(client.poll_aid_flags(now=0.5))
        self.assertFalse(client._subscribed)

    def test_unexpected_packet_size_raises(self):
        client = _make_client([b"\x00" * 50])
        with self.assertRaises(ValueError):
            client.poll_aid_flags(now=0.0)


class TestAidFlags(unittest.TestCase):
    # Complementary states so swapped abs/tc wiring fails both tests.
    def test_abs_in_action_tc_idle(self):
        client = _make_client([
            bytes(_HANDSHAKE_RESPONSE_SIZE),
            _rt_car_info_packet(abs_in_action=True, tc_in_action=False),
        ])
        self.assertEqual(client.poll_aid_flags(now=0.0), (True, False))

    def test_tc_in_action_abs_idle(self):
        client = _make_client([
            bytes(_HANDSHAKE_RESPONSE_SIZE),
            _rt_car_info_packet(abs_in_action=False, tc_in_action=True),
        ])
        self.assertEqual(client.poll_aid_flags(now=0.0), (False, True))

    def test_newest_packet_wins(self):
        client = _make_client([
            bytes(_HANDSHAKE_RESPONSE_SIZE),
            _rt_car_info_packet(abs_in_action=True, tc_in_action=False),
            _rt_car_info_packet(abs_in_action=False, tc_in_action=False),
        ])
        self.assertEqual(client.poll_aid_flags(now=0.0), (False, False))

    def test_stale_stream_reports_none(self):
        client = _make_client([
            bytes(_HANDSHAKE_RESPONSE_SIZE),
            _rt_car_info_packet(abs_in_action=True, tc_in_action=True),
        ])
        self.assertEqual(client.poll_aid_flags(now=0.0), (True, True))
        client._sock.recvfrom.side_effect = BlockingIOError()
        self.assertIsNone(client.poll_aid_flags(now=2.0))

    def test_long_silence_forces_rehandshake(self):
        client = _make_client([
            bytes(_HANDSHAKE_RESPONSE_SIZE),
            _rt_car_info_packet(abs_in_action=False, tc_in_action=False),
        ])
        client.poll_aid_flags(now=0.0)
        client._sock.recvfrom.side_effect = BlockingIOError()
        self.assertIsNone(client.poll_aid_flags(now=20.0))
        self.assertFalse(client._subscribed)
        # Next poll past the retry window sends a fresh handshake.
        client._sock.recvfrom.side_effect = BlockingIOError()
        client.poll_aid_flags(now=25.0)
        last_op = struct.unpack("iii", client._sock.sendto.call_args.args[0])[2]
        self.assertEqual(last_op, _OP_HANDSHAKE)


if __name__ == "__main__":
    unittest.main()
