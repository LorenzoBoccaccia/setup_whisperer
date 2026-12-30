# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Probe for the BeamNG Setup Whisperer mod's two UDP streams.

The car struct layout must stay in lockstep with getStructDefinition() in
lua/vehicle/protocols/setupwhisperer.lua.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import argparse
import json
import socket
import sys
import time
from typing import Any, Dict

SESSION_PORT = 4570
HELLO_PORT = 4571
CAR_PORT = 4572

# Decoder and struct layout live in car_packet so the probe cannot drift from the connector.
from game_monitor.connectors.beamng.car_packet import (  # noqa: E402
    SW_TYRE_MEASURED,
    decode_car,
)


class Summary:
    """Rolling view of what the session stream is claiming."""

    def __init__(self) -> None:
        self.session: Dict[str, Any] = {}
        self.geom_points = 0
        self.geom_expected = 0
        self.laps: list = []
        self.max_s = 0.0
        self.frames = 0
        self.car_packets = 0
        self.last_car: Dict[str, Any] = {}

    def note_session(self, pkt: Dict[str, Any]) -> None:
        self.session = pkt

    def note_geom(self, pkt: Dict[str, Any]) -> None:
        if pkt.get("chunk") == 1:
            self.geom_points = 0
        self.geom_points += len(pkt.get("pts") or [])
        self.geom_expected = pkt.get("chunks", 0)

    def note_frame(self, pkt: Dict[str, Any]) -> None:
        self.frames += 1
        for f in pkt.get("frames") or []:
            if f.get("player"):
                self.max_s = max(self.max_s, float(f.get("s") or 0.0))

    def render(self) -> str:
        s = self.session
        length = s.get("trackLengthM")
        lines = [
            f"sim        : {s.get('sim')} {s.get('gameVersion')}",
            f"level      : {s.get('level')}   mode={s.get('mode')}"
            f"   mission={s.get('missionId')}",
            f"racing     : {s.get('racing')}   laps={s.get('lapCount')}"
            f"   closed={s.get('closed')}",
            f"track      : {s.get('trackName')}",
            f"length     : {length if length is None else f'{length:.1f} m'}"
            f"   source={s.get('lengthSource')}"
            f"   checkpoints={s.get('checkpointCount')}",
            f"geometry   : {self.geom_points} points"
            f" ({self.geom_expected} chunks)",
            f"frames     : {self.frames}   furthest player s={self.max_s:.1f} m",
            f"car packets: {self.car_packets}",
        ]
        if length:
            lines.append(f"coverage   : {100.0 * self.max_s / length:.1f}% of lap seen")
        if self.last_car:
            c = self.last_car
            lines.append(
                f"car        : {c.get('speed', 0) * 3.6:.0f} km/h"
                f"  {c.get('rpm', 0):.0f} rpm  gear {c.get('gear')}"
                f"  brakes {c.get('brakeTemp')}"
            )
            measured = bool(c.get("flags", 0) & SW_TYRE_MEASURED)
            lines.append(
                f"tyres      : {[round(t, 1) for t in c.get('tyreTemp', [])]} C"
                f"  wear={[round(w, 2) for w in c.get('tyreCondition', [])]}"
                f"  {'measured' if measured else 'defaults (no tyre model installed)'}"
            )
            front, rear = c.get("rideHeightFront", 0.0), c.get("rideHeightRear", 0.0)
            lines.append(
                f"ride       : front {front:.0f} mm  rear {rear:.0f} mm"
                f"  rake {rear - front:+.0f} mm  susp {c.get('suspTravel', [])} mm"
            )
        for lap in self.laps[-5:]:
            lines.append(
                f"lap {lap.get('lap')}: {lap.get('lapTime', 0):.3f}s"
                f"  splits={[round(x, 2) for x in (lap.get('splits') or [])]}"
                f"  invalid={lap.get('invalid')}"
            )
        return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--session-port", type=int, default=SESSION_PORT)
    ap.add_argument("--car-port", type=int, default=CAR_PORT)
    ap.add_argument("--raw", action="store_true", help="print every packet")
    ap.add_argument("--hello", action="store_true", help="request an immediate resend")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds")
    args = ap.parse_args()

    session_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    session_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    session_sock.bind(("", args.session_port))
    session_sock.setblocking(False)

    car_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    car_sock.bind(("", args.car_port))
    car_sock.setblocking(False)

    if args.hello:
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(
            b"hello", (args.host, HELLO_PORT)
        )

    print(
        f"listening: session/geom/frame/lap on {args.session_port}, "
        f"car on {args.car_port}   (ctrl-c to stop)"
    )
    summary = Summary()
    started = time.perf_counter()
    last_render = 0.0

    try:
        while True:
            if args.seconds and time.perf_counter() - started > args.seconds:
                break
            idle = True

            while True:
                try:
                    data, _ = session_sock.recvfrom(65535)
                except BlockingIOError:
                    break
                idle = False
                try:
                    pkt = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    print(f"! undecodable session packet ({exc}): {data[:80]!r}")
                    continue
                kind = pkt.get("type")
                if args.raw:
                    print(json.dumps(pkt)[:400])
                if kind == "session":
                    summary.note_session(pkt)
                elif kind == "geom":
                    summary.note_geom(pkt)
                elif kind == "frame":
                    summary.note_frame(pkt)
                elif kind == "lap":
                    summary.laps.append(pkt)
                    print(
                        f"LAP {pkt.get('lap')} "
                        f"{pkt.get('lapTime', 0):.3f}s invalid={pkt.get('invalid')}"
                    )
                elif kind == "event":
                    print(f"EVENT {pkt.get('event')} {json.dumps(pkt)[:200]}")

            while True:
                try:
                    data, _ = car_sock.recvfrom(65535)
                except BlockingIOError:
                    break
                idle = False
                decoded = decode_car(data)
                summary.car_packets += 1
                if decoded and "_error" in decoded:
                    if summary.car_packets == 1:
                        print(f"! car packet: {decoded['_error']}")
                elif decoded:
                    summary.last_car = decoded
                    if args.raw:
                        print(decoded)

            if not args.raw and time.perf_counter() - last_render > 1.0:
                last_render = time.perf_counter()
                print("\n" + "=" * 72)
                print(summary.render())

            if idle:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass

    print("\n" + "=" * 72)
    print(summary.render())
    return 0


if __name__ == "__main__":
    sys.exit(main())
