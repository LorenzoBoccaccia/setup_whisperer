# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Client for classic AC's UDP remote-telemetry interface (port 9996).

Shared memory only carries the ABS/TC setting; the live `isAbsInAction` /
`isTcInAction` booleans exist only here: handshake (op 0) -> 408-byte response ->
subscribe (op 1) -> continuous RTCarInfo stream. Non-blocking: absent or stale
stream returns None; malformed packets raise.
"""

import logging
import socket
import struct
from typing import Optional

logger = logging.getLogger(__name__)

_OP_HANDSHAKE = 0
_OP_SUBSCRIBE_UPDATE = 1
_OP_DISMISS = 3

_HANDSHAKE = struct.Struct("iii")  # (identifier, version, operationId)
_HANDSHAKE_RESPONSE_SIZE = 408  # car/driver/track names + identifier/version

# RTCarInfo wire layout, native alignment: identifier, size, speed kmh/mph/ms,
# abs/tc enabled+action, isInPit, limiter, accG*3, lap ints*4, pedals/rpm/steer/gear/cgHeight,
# 14 per-wheel float quads, spline position, slope, world coordinates.
_RT_CAR_INFO = struct.Struct("ci fff ?????? fff iiii fffff i f " + "4f " * 14 + "ff 3f")
_IDX_ABS_IN_ACTION = 6
_IDX_TC_IN_ACTION = 7


class ACRemoteTelemetryClient:
    """Non-blocking poller for the live ABS/TC intervention booleans."""

    HANDSHAKE_RETRY_S = 2.0
    # Older packets are a paused/ended stream; after 10 s redo the handshake.
    STALE_S = 1.0
    RESUBSCRIBE_AFTER_S = 10.0

    def __init__(self, host: str = "127.0.0.1", port: int = 9996):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._subscribed = False
        self._last_handshake_sent: Optional[float] = None
        self._last_packet_at: Optional[float] = None
        self._abs_in_action = False
        self._tc_in_action = False

    def poll_aid_flags(self, now: float) -> Optional[tuple[bool, bool]]:
        """Return the freshest (abs_in_action, tc_in_action), or None while
        the stream is down or stale. Also drives handshake/resubscribe."""
        self._drive_handshake(now)
        self._drain(now)
        if self._last_packet_at is None:
            return None
        age = now - self._last_packet_at
        if age > self.RESUBSCRIBE_AFTER_S:
            self._subscribed = False
            self._last_packet_at = None
            return None
        if age > self.STALE_S:
            return None
        return self._abs_in_action, self._tc_in_action

    def close(self) -> None:
        try:
            self._sock.sendto(_HANDSHAKE.pack(1, 1, _OP_DISMISS), self._addr)
        except OSError:
            pass  # AC already gone; nothing to unregister from.
        finally:
            self._sock.close()

    def _drive_handshake(self, now: float) -> None:
        if self._subscribed:
            return
        if (
            self._last_handshake_sent is not None
            and now - self._last_handshake_sent < self.HANDSHAKE_RETRY_S
        ):
            return
        self._last_handshake_sent = now
        self._sock.sendto(_HANDSHAKE.pack(1, 1, _OP_HANDSHAKE), self._addr)

    def _drain(self, now: float) -> None:
        while True:
            try:
                data, _ = self._sock.recvfrom(2048)
            except BlockingIOError:
                return
            except ConnectionResetError:
                # Windows surfaces "UDP port unreachable" (AC not listening) as a reset.
                self._subscribed = False
                self._last_packet_at = None
                return
            self._handle_packet(data, now)

    def _handle_packet(self, data: bytes, now: float) -> None:
        if len(data) == _HANDSHAKE_RESPONSE_SIZE:
            self._sock.sendto(_HANDSHAKE.pack(1, 1, _OP_SUBSCRIBE_UPDATE), self._addr)
            if not self._subscribed:
                logger.info("AC remote telemetry: handshake complete, subscribed for updates")
            self._subscribed = True
            return
        if len(data) == _RT_CAR_INFO.size:
            fields = _RT_CAR_INFO.unpack(data)
            self._abs_in_action = fields[_IDX_ABS_IN_ACTION]
            self._tc_in_action = fields[_IDX_TC_IN_ACTION]
            self._last_packet_at = now
            return
        raise ValueError(
            f"Unexpected AC remote telemetry packet size {len(data)} "
            f"(expected {_HANDSHAKE_RESPONSE_SIZE} or {_RT_CAR_INFO.size})"
        )
