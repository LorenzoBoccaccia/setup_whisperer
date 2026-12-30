# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Logs ACC's physics and graphics pages to per-second CSV chunks for calibration against AC logs.

Run beside ACC from the repository root: ``.venv\\Scripts\\python.exe tools\\acc_logger\\acc_logger.py``.
Reads the pages through ``PublishedPage`` and never touches ACC's UDP port.
"""

import csv
import io
import os
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from game_monitor.connectors.assetto_corsa.memory_layout import ACStatic  # noqa: E402
from game_monitor.connectors.assetto_corsa_competizione.memory_layout import ACCGraphics, ACCPhysics  # noqa: E402
from game_monitor.connectors.shared_memory import PublishedPage  # noqa: E402
from models.telemetry.kunos import describes_a_car  # noqa: E402
from utils.background_worker import BackgroundWorker  # noqa: E402

LIVE = 2
CHUNK_PERIOD_S = 1.0
POLL_S = 0.001
OUTPUT = REPOSITORY / "recordings" / "acc_logger"

COLUMNS = [
    "wall_time_s", "physics_packet", "graphics_packet", "status",
    "lap_count", "lap_time_ms", "spline_position", "in_pitlane", "in_pit",
    "speed_ms", "vel_x", "vel_y", "vel_z", "local_vel_x", "local_vel_y", "local_vel_z",
    "accG_0", "accG_1", "accG_2", "local_ang_vel_0", "local_ang_vel_1", "local_ang_vel_2",
    "heading", "pitch", "roll", "pos_x", "pos_y", "pos_z",
    "gas", "brake", "steer", "gear", "rpm", "fuel_l",
] + [
    f"wheel{i}_{field}"
    for i in range(4)
    for field in (
        "susp_travel_m", "contact_x", "contact_y", "contact_z", "normal_x", "normal_y", "normal_z",
        "heading_x", "heading_y", "heading_z", "pressure_psi", "core_temp_c", "angular_speed", "slip_ratio", "slip_angle",
    )
]


def row(physics: ACCPhysics, graphics: ACCGraphics, wall_time_s: float) -> List[float]:
    """One CSV row, in COLUMNS order, from one read of each page."""
    values = [
        wall_time_s, physics.packetId, graphics.packetId, graphics.status,
        graphics.completedLaps, graphics.iCurrentTime, graphics.normalizedCarPosition, graphics.isInPitLane, graphics.isInPit,
        physics.speedKmh / 3.6, *physics.velocity,
        physics.localVelocity.x, physics.localVelocity.y, physics.localVelocity.z,
        *physics.accG, *physics.localAngularVel,
        physics.heading, physics.pitch, physics.roll, *graphics.player_coordinates(),
        physics.gas, physics.brake, physics.steerAngle, physics.gear, physics.rpms, physics.fuel,
    ]
    for i in range(4):
        contact, normal, heading = physics.tyreContactPoint[i], physics.tyreContactNormal[i], physics.tyreContactHeading[i]
        values += [
            physics.suspensionTravel[i], contact.x, contact.y, contact.z, normal.x, normal.y, normal.z,
            heading.x, heading.y, heading.z, physics.wheelsPressure[i], physics.tyreCoreTemperature[i],
            physics.wheelAngularSpeed[i], physics.slipRatio[i], physics.slipAngle[i],
        ]
    return values


class ChunkWriter:
    """Writes each second's rows to its own CSV, on a worker so the poll never waits on the disk."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=False)
        self._folder = folder
        self._rows: List[List[float]] = []
        self._chunks = 0
        self._started = time.perf_counter()
        self._worker: BackgroundWorker[tuple[Path, str], None] = BackgroundWorker(self._write, name="acc-logger-chunks")
        self._worker.start()

    def add(self, values: List[float]) -> None:
        if time.perf_counter() - self._started >= CHUNK_PERIOD_S * (self._chunks + 1):
            self.flush()
        self._rows.append(values)

    def flush(self) -> None:
        if not self._rows:
            return
        self._chunks += 1
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(self._rows)
        self._rows = []
        self._worker.submit((self._folder / f"chunk_{self._chunks:06d}.csv", text.getvalue()))

    def close(self) -> None:
        self.flush()
        self._worker.stop(timeout=10.0)

    @staticmethod
    def _write(job: tuple[Path, str]) -> None:
        path, text = job
        partial = path.with_suffix(".part")
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)


def _folder_name(static: ACStatic) -> str:
    safe = lambda text: "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text).strip()) or "unknown"
    return f"{time.strftime('%Y%m%d-%H%M%S')}_{safe(static.carModel)}_{safe(static.track)}"


def main() -> None:
    signal.signal(signal.SIGBREAK, signal.default_int_handler)
    physics_page = PublishedPage(r"Local\acpmf_physics", ACCPhysics)
    graphics_page = PublishedPage(r"Local\acpmf_graphics", ACCGraphics)
    static_page = PublishedPage(r"Local\acpmf_static", ACStatic)
    writer: Optional[ChunkWriter] = None
    last_packet = None
    rows = 0
    print("waiting for ACC to put a car on the track...", flush=True)
    try:
        while True:
            physics = physics_page.read()
            if physics is None or physics.packetId == last_packet or not describes_a_car(physics):
                time.sleep(POLL_S)
                continue
            last_packet = physics.packetId
            graphics = graphics_page.read()
            if graphics is None or graphics.status != LIVE:
                continue
            if writer is None:
                static = static_page.read()
                folder = OUTPUT / _folder_name(static)
                writer = ChunkWriter(folder)
                print(f"logging to {folder} (activeCars {graphics.activeCars}, playerCarID {graphics.playerCarID}, "
                      f"position {graphics.player_coordinates()})", flush=True)
            writer.add(row(physics, graphics, time.perf_counter()))
            rows += 1
            if rows % 5000 == 0:
                print(f"{rows} rows", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.close()
        print(f"stopped after {rows} rows", flush=True)


if __name__ == "__main__":
    main()
