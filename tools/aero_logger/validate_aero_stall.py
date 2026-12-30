# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scores the aero stall map against AC's own aero loads from AeroLogger logs.

Truth is the car's whole-wing lift at each frame's dynamic pressure, compared
per lap against the map's downforce loss and stall seconds.

    .venv\\Scripts\\python.exe tools\\aero_logger\\validate_aero_stall.py <AeroLogger session folder> [...]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coaching import aero_stall  # noqa: E402
from coaching.aero_stall import STALL_LOAD_SHARE, LapMotion  # noqa: E402
from models.core.aero_stall_source import AeroStallFromLoads  # noqa: E402

MIN_LAP_ROWS = 3000
WINGS = 8
TYRE_LOADS = AeroStallFromLoads(load_name="tyre load", whole_contact_force=True)


def laps(folder: Path):
    rows = [r for f in sorted(folder.glob("chunk_*.csv")) for r in csv.DictReader(open(f, newline=""))]
    c = {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}
    t = c["timestamp_ms"] / 1000
    for lap in np.unique(c["lap_count"]):
        keep = (c["lap_count"] == lap) & (c["in_pitlane"] == 0) & np.concatenate([[True], np.diff(t) > 0])
        if keep.sum() >= MIN_LAP_ROWS:
            yield int(lap), {k: v[keep] for k, v in c.items()}


def motion_of(c) -> LapMotion:
    t = c["timestamp_ms"] / 1000
    speed = c["speed_ms"]
    return LapMotion(
        time_s=t,
        speed_ms=speed,
        longitudinal_g=c["accel_g_z"],
        lateral_g=c["accel_g_x"],
        vertical_g=c["accel_g_y"],
        climb=aero_stall.path_climb(np.column_stack([c["vel_x"], c["vel_y"], c["vel_z"]])),
        pitch_rad=np.arcsin(np.clip(c["look_y"], -1.0, 1.0)),
        distance_m=np.concatenate([[0.0], np.cumsum(speed[1:] * np.diff(t))]),
        travel_m=np.column_stack([c[f"wheel{i}_susp_travel_m"] for i in range(4)]),
        load_n=np.column_stack([c[f"wheel{i}_load_n"] for i in range(4)]),
        ride_height_mm=np.column_stack([c["ride_height_front_m"], c["ride_height_rear_m"]]) * 1000.0,
        frame_moment=np.arange(t.size),
    )


def car_aero_n(c) -> np.ndarray:
    """The car's true aero load per frame, in N, + down."""
    pressure = 0.5 * c["air_density"] * c["speed_ms"] ** 2
    return sum(np.nan_to_num(c[f"wing{wing}_cl"]) * pressure for wing in range(WINGS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", nargs="+", type=Path)
    args = parser.parse_args()

    for folder in args.sessions:
        for lap, c in laps(folder):
            motion = motion_of(c)
            aero = aero_stall.lap_aero(motion, TYRE_LOADS)
            if aero is None:
                print(f"{folder.name} lap {lap}: no map, too few calm frames")
                continue
            stalls = aero_stall.stalls_on_map(motion, aero, TYRE_LOADS.load_name)
            mapped = motion.calm & motion.at_speed & aero.grounded
            readable = motion.at_speed & aero.grounded
            speed_squared = aero.speed_ms**2
            coefficient = motion.smoothed(car_aero_n(c)) / speed_squared
            normal = np.median(coefficient[mapped])
            downforce_lost = (normal - coefficient) / abs(normal)
            load_lost = (normal - coefficient) * speed_squared / (aero.map.weight_n + normal * speed_squared)
            compared = mapped & np.isfinite(stalls.downforce_lost)
            miss = np.abs(stalls.downforce_lost - downforce_lost)[compared]
            truth_stalled = readable & (load_lost > STALL_LOAD_SHARE)
            seconds = lambda frames: stalls.seconds[frames].sum()  # noqa: E731
            stalled = stalls.stalled
            worst = np.flatnonzero(stalled)[np.argmax(stalls.downforce_lost[stalled])] if stalled.any() else None
            print(
                f"{folder.name} lap {lap}: weight {aero.map.weight_n:5.0f} N, normal downforce at 200 km/h "
                f"{aero.map.normal * (200 / 3.6) ** 2:5.0f} N; downforce lost, miss median {np.median(miss):5.1%} p90 "
                f"{np.percentile(miss, 90):5.1%}; stalled {seconds(stalled):5.1f} s, truth {seconds(truth_stalled):5.1f} s, "
                f"both {seconds(stalled & truth_stalled):5.1f} s, where the truth lost under half of it "
                f"{seconds(stalled & (load_lost < STALL_LOAD_SHARE / 2)):4.1f} s"
                + (f"; most lost {stalls.downforce_lost[worst]:.0%} of its downforce (truth {downforce_lost[worst]:.0%})"
                   if worst is not None else "")
            )


if __name__ == "__main__":
    main()
