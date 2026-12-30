# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import logging
import os
import select
import socket
import struct
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

INBOUND_MESSAGE_TYPES: dict[int, str] = {
    1: "REGISTRATION_RESULT",
    2: "REALTIME_UPDATE",
    3: "REALTIME_CAR_UPDATE",
    4: "ENTRY_LIST",
    5: "TRACK_DATA",
    6: "ENTRY_LIST_CAR",
    7: "BROADCASTING_EVENT",
}

DEFAULT_BROADCASTING_CONFIG = (
    Path.home() / "Documents" / "Assetto Corsa Competizione" / "Config" / "broadcasting.json"
)


class AccBroadcastingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    updListenerPort: int = Field(alias="updListenerPort", ge=1, le=65535)
    connectionPassword: str
    commandPassword: str = ""


class UDPLowLevelListener:
    _singleton_instance: "UDPLowLevelListener | None" = None

    BROADCAST_PROTOCOL_VERSION = 4
    REGISTER_COMMAND_APPLICATION = 1
    UNREGISTER_COMMAND_APPLICATION = 9
    REGISTER_BACKOFF_SECONDS = 30.0

    STATUS_CONNECTING = "connecting"
    STATUS_CONNECTED = "connected"
    STATUS_DISCONNECTED = "disconnected"

    def __init__(
        self,
        host: str,
        port: int,
        display_name: str,
        connection_password: str,
        command_password: str = "",
        update_interval_ms: int = 100,
    ) -> None:
        self._host = host
        self._port = port
        self._display_name_base = display_name
        self._display_name = ""
        self._connection_password = connection_password
        self._command_password = command_password
        self._update_interval_ms = update_interval_ms
        self._socket: socket.socket | None = None
        self._register_payload: bytes = b""
        self._status = self.STATUS_DISCONNECTED
        self._connection_id: int | None = None
        # Guards (status, connection_id, socket); RLock since failure paths re-enter it.
        self._conn_lock = threading.RLock()
        self._packet_listeners: list[Callable[[bytes], None]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_register_attempt_monotonic: float | None = None
        self._last_socket_error_monotonic: float | None = None
        self._refresh_register_payload()

    def __new__(cls, *args, **kwargs):
        if cls._singleton_instance is not None:
            cls._singleton_instance.stop()
        instance = super().__new__(cls)
        cls._singleton_instance = instance
        return instance

    @classmethod
    def get_instance(
        cls,
        host: str,
        port: int,
        display_name: str,
        connection_password: str,
        command_password: str = "",
        update_interval_ms: int = 100,
    ) -> "UDPLowLevelListener":
        return cls(
            host=host,
            port=port,
            display_name=display_name,
            connection_password=connection_password,
            command_password=command_password,
            update_interval_ms=update_interval_ms,
        )

    def start(self) -> None:
        if self._socket is not None:
            raise RuntimeError("Listener already started")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket = sock
        self._begin_registration()

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._listen_loop, name="ACC-UDP-LowLevel", daemon=True)
        self._thread.start()

    def reconnect(self) -> None:
        if self._socket is None:
            self.start()
            return

        if self._thread is None or not self._thread.is_alive():
            with self._conn_lock:
                try:
                    self._socket.close()
                except OSError:
                    logger.info("Socket close raised while restarting listener", exc_info=True)
                self._socket = None
            self.start()
            return

        if self._last_register_attempt_monotonic is not None:
            elapsed = time.perf_counter() - self._last_register_attempt_monotonic
            if elapsed < self.REGISTER_BACKOFF_SECONDS:
                logger.info(
                    "Skipping register attempt; last attempt %.2fs ago (backoff %.2fs)",
                    elapsed,
                    self.REGISTER_BACKOFF_SECONDS,
                )
                return

        try:
            self._send_immediately(self.UNREGISTER_COMMAND_APPLICATION)
        except OSError:
            logger.info("Unregister send failed before reconnect", exc_info=True)

        self._begin_registration()

    def _begin_registration(self) -> None:
        self._refresh_register_payload()
        self._set_status(self.STATUS_CONNECTING)
        with self._conn_lock:
            self._connection_id = None
        self.send_register_command()
        self._last_register_attempt_monotonic = time.perf_counter()

    def send_register_command(self) -> None:
        if self._socket is None:
            raise RuntimeError("Listener not started")
        logger.info("Register payload hex: %s", self._register_payload.hex(" "))
        # We use sendto instead of connect to be more robust regarding where the reply comes from
        self._socket.sendto(self._register_payload, (self._host, self._port))
        logger.info(
            "Sent register command (%s bytes) to %s:%s with display name '%s' (local port %s)",
            len(self._register_payload),
            self._host,
            self._port,
            self._display_name,
            self._socket.getsockname()[1],
        )

    def request_entry_list(self) -> bool:
        return self._send_immediately(10)  # REQUEST_ENTRY_LIST

    def request_track_data(self) -> bool:
        return self._send_immediately(11)  # REQUEST_TRACK_DATA

    def unregister(self) -> None:
        self._send_immediately(self.UNREGISTER_COMMAND_APPLICATION)

    def _send_immediately(self, request_type: int) -> bool:
        """Send a request if connected; returns True when sent, False when skipped. OSError propagates."""
        with self._conn_lock:
            if (
                self._socket is None
                or self._status != self.STATUS_CONNECTED
                or self._connection_id is None
            ):
                logger.info(
                    "Skipping request type %s while listener is %s (connection_id=%s)",
                    request_type,
                    self._status,
                    self._connection_id,
                )
                return False
            payload = struct.pack("<Bi", request_type, self._connection_id)
            connection_id = self._connection_id
            try:
                self._socket.sendto(payload, (self._host, self._port))
            except OSError:
                self._set_status(self.STATUS_DISCONNECTED)
                logger.exception("Socket send failed; marking listener as disconnected")
                raise
        logger.info(
            "Sent request type %s with connection_id %s to %s:%s",
            request_type,
            connection_id,
            self._host,
            self._port,
        )
        return True

    def stop(self) -> None:
        if self._socket is None:
            self._set_status(self.STATUS_DISCONNECTED)
            self._stop_event.set()
            return

        self._stop_event.set()
        try:
            self.unregister()
        except OSError:
            logger.info("Unregister send failed during stop", exc_info=True)

        with self._conn_lock:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                logger.info("Socket shutdown raised but ignoring during stop", exc_info=True)

            self._socket.close()
            self._socket = None
        self._set_status(self.STATUS_DISCONNECTED)
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("UDP listener stopped")

    def add_packet_listener(self, callback: Callable[[bytes], None]) -> None:
        self._packet_listeners.append(callback)

    def remove_packet_listener(self, callback: Callable[[bytes], None]) -> None:
        try:
            self._packet_listeners.remove(callback)
        except ValueError:
            logger.info("Attempted to remove unknown packet listener", exc_info=True)

    def _listen_loop(self) -> None:
        logger.info("Starting UDP listen loop")
        while not self._stop_event.is_set():
            if self._socket is None:
                self._set_status(self.STATUS_DISCONNECTED)
                break

            try:
                readable, _, _ = select.select([self._socket], [], [], 1.0)
                if not readable:
                    continue
                packet, _ = self._socket.recvfrom(65535)
            except OSError:
                if self._stop_event.is_set():
                    logger.info("Socket closed during shutdown; exiting listen loop")
                else:
                    self._set_status(self.STATUS_DISCONNECTED)
                    self._last_socket_error_monotonic = time.perf_counter()
                    logger.exception("Socket error while listening; stopping loop")
                break

            self._handle_incoming_packet(packet)
            for listener in list(self._packet_listeners):
                listener(packet)


    def _build_register_payload(self) -> bytes:
        name_bytes = self._display_name.encode("utf-8")
        connection_bytes = self._connection_password.encode("utf-8")
        command_bytes = self._command_password.encode("utf-8")
        
        # Wire: op, version, DisplayName, ConnectionPassword, UpdateInterval, CommandPassword.
        
        return b"".join(
            [
                struct.pack("B", self.REGISTER_COMMAND_APPLICATION),
                struct.pack("B", self.BROADCAST_PROTOCOL_VERSION),
                struct.pack("<H", len(name_bytes)),
                name_bytes,
                struct.pack("<H", len(connection_bytes)),
                connection_bytes,
                struct.pack("<I", self._update_interval_ms),
                struct.pack("<H", len(command_bytes)),
                command_bytes,
            ]
        )

    def _refresh_register_payload(self) -> None:
        self._display_name = self._build_display_name()
        self._register_payload = self._build_register_payload()

    def _build_display_name(self) -> str:
        return f"{self._display_name_base}-{uuid.uuid4().hex}"

    def _handle_incoming_packet(self, packet: bytes) -> None:
        if not packet:
            return
        if packet[0] != 1:  # Not a registration result
            return
        if len(packet) < 7:  # type + connection_id(4) + success byte + readonly byte
            logger.warning("Registration result packet too short: %sB", len(packet))
            return
        connection_id = struct.unpack("<i", packet[1:5])[0]
        success_flag = packet[5] != 0
        if not success_flag:
            logger.error("ACC registration failed for connection_id %s", connection_id)
            self._set_status(self.STATUS_DISCONNECTED)
            return
        read_only_flag = packet[6] != 0
        logger.info(
            "ACC registration success connection_id=%s read_only=%s",
            connection_id,
            read_only_flag,
        )
        with self._conn_lock:
            self._connection_id = connection_id
        self._set_status(self.STATUS_CONNECTED)
        self.request_session_update()

    def request_session_update(self) -> None:
        if self._status != self.STATUS_CONNECTED or self._connection_id is None:
            logger.warning(
                "Skipping auto-request while listener is %s (connection_id=%s)",
                self._status,
                self._connection_id,
            )
            return
        self.request_track_data()
        self.request_entry_list()
        logger.info("Auto-requested entry list and track data on connection_id %s", self._connection_id)

    def _set_status(self, status: str) -> None:
        if status not in (self.STATUS_CONNECTED, self.STATUS_CONNECTING, self.STATUS_DISCONNECTED):
            raise ValueError(f"Unknown status '{status}'")
        with self._conn_lock:
            if status == self.STATUS_DISCONNECTED:
                self._connection_id = None
            self._status = status
        logger.info("Listener status set to %s", self._status)

    @property
    def status(self) -> str:
        return self._status

    @property
    def last_socket_error_monotonic(self) -> float | None:
        return self._last_socket_error_monotonic


def load_broadcasting_config(path: Path | None = None) -> AccBroadcastingConfig:
    config_path = path or DEFAULT_BROADCASTING_CONFIG
    if not config_path.exists():
        raise FileNotFoundError(f"Cannot find ACC broadcasting config at {config_path}")

    raw = config_path.read_bytes().decode("utf-16-le")
    return AccBroadcastingConfig.model_validate(json.loads(raw))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    config = load_broadcasting_config()
    host = os.getenv("ACC_BROADCAST_HOST", "127.0.0.1")
    port = int(os.getenv("ACC_BROADCAST_PORT", config.updListenerPort))
    display_name = os.getenv("ACC_BROADCAST_NAME", "setup_whisperer_listener")
    interval_ms = int(os.getenv("ACC_BROADCAST_INTERVAL_MS", "30"))
    command_password = os.getenv(
        "ACC_BROADCAST_COMMAND_PASSWORD",
        config.commandPassword or config.connectionPassword,
    )
    logger.info(
        "Using ACC broadcasting config from %s (port=%s, connectionPassword=%r, commandPassword=%r)",
        DEFAULT_BROADCASTING_CONFIG,
        config.updListenerPort,
        config.connectionPassword,
        config.commandPassword,
    )
    listener = UDPLowLevelListener.get_instance(
        host=host,
        port=port,
        display_name=display_name,
        connection_password=config.connectionPassword,
        command_password=command_password,
        update_interval_ms=interval_ms,
    )

    packets: list[bytes] = []

    def on_packet(packet: bytes) -> None:
        packets.append(packet)

    try:
        listener.add_packet_listener(on_packet)
        listener.start()
        timeout = float(os.getenv("ACC_BROADCAST_TIMEOUT", "60.0"))
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            time.sleep(0.5)

        counts = Counter(packet[0] for packet in packets if packet)
        for p_type, count in counts.items():
            name = INBOUND_MESSAGE_TYPES.get(p_type, "UNKNOWN")
            logger.info("Packet type %s (%s): %s", p_type, name, count)

    finally:
        listener.remove_packet_listener(on_packet)
        listener.stop()


if __name__ == "__main__":
    main()
