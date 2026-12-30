# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import base64
import io
import json
import logging
import math
import os
import pickle
import secrets
import sys
from uuid import uuid4
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, redirect, render_template, request, url_for
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

from storage.database import DatabaseManager
from game_monitor.events.buckets import TEMP_BUCKETS, WETNESS_BUCKETS
from models.session import SessionFlag, SessionStatus, TelemetrySession
from models.telemetry import TelemetryLap
from coaching.pit_planner import (
    average_fuel_consumption_by_compound,
    build_lap_time_curves_by_compound_age,
    build_tyre_performance_envelopes,
    derive_fuel_capacity_liters,
    evaluate_lap_time_curve,
    find_all_strategy_candidates,
    LapTimeCurve,
)
from coaching.telemetry_report import build_telemetry_report
from coaching.strategy_config import DEFAULT_STRATEGY_PARAMETERS, calculate_pit_stop_time_with_mode
from models.track.segmented_lap import (
    SegmentedLap,
    build_input_curve_model,
    evaluate_brake_power_curve,
    evaluate_coast_curve,
    evaluate_max_accel_curve,
)
from models.track import (
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_ENTRY,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    PHASE_END,
    SegmentedTrack,
)

app = Flask(
    __name__,
    template_folder="visualization/templates",
    static_folder="visualization/static",
    static_url_path="/static",
)

db = DatabaseManager.get_instance()
logger = logging.getLogger(__name__)

DEBUG_TRUE_VALUES = {"true", "1", "t"}

def is_debug_mode() -> bool:
    """Whether FLASK_DEBUG enables debug mode; False when unset or invalid."""
    value = os.environ.get("FLASK_DEBUG", "False").lower()
    return value in DEBUG_TRUE_VALUES

if os.environ.get("SECRET_KEY"):
    app.secret_key = os.environ.get("SECRET_KEY")
    logger.info("Using SECRET_KEY from environment")
elif os.environ.get("FLASK_SECRET_KEY"):
    app.secret_key = os.environ.get("FLASK_SECRET_KEY")
    logger.info("Using FLASK_SECRET_KEY from environment")
else:
    app.secret_key = secrets.token_hex(32)
    logger.warning("Using auto-generated SECRET_KEY - sessions will not persist across restarts")

def _db_uncached(method, *args):
    return method.__wrapped__(method.__self__, *args)

def configure_logging():
    """Routes INFO and above from every module to stdout."""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)
    
    logger_root = logging.getLogger()
    logger_root.setLevel(logging.INFO)
    logger_root.addHandler(stream_handler)

# Initialize logging when app.py is run directly
configure_logging()


@app.after_request
def add_header(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self';"
    return response


def _format_lap_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    rem_seconds = seconds % 60
    return f"{minutes}:{rem_seconds:06.3f}"


def _format_wetness_bucket_label(bucket: int) -> str:
    names = ["Dry", "Damp", "Wet", "Heavy"]
    if len(WETNESS_BUCKETS) != len(names):
        raise ValueError("Wetness bucket labels are out of sync with bucket ranges")
    if bucket not in range(len(WETNESS_BUCKETS)):
        raise ValueError(f"Unknown wetness bucket: {bucket}")
    lo, hi = WETNESS_BUCKETS[bucket]
    return f"{names[bucket]} ({lo}-{hi}%)"


def _format_temperature_bucket_label(bucket: int) -> str:
    names = ["Cold", "Temperate", "Hot"]
    if len(TEMP_BUCKETS) != 2:
        raise ValueError("Temperature bucket ranges are misconfigured")
    if len(names) != len(TEMP_BUCKETS) + 1:
        raise ValueError("Temperature bucket labels are out of sync with bucket ranges")
    if bucket == 0:
        return f"{names[0]} (<= {TEMP_BUCKETS[0]}C)"
    if bucket == 1:
        lower = TEMP_BUCKETS[0] + 1
        upper = TEMP_BUCKETS[1]
        return f"{names[1]} ({lower}-{upper}C)"
    if bucket == 2:
        return f"{names[2]} (> {TEMP_BUCKETS[1]}C)"
    raise ValueError(f"Unknown temperature bucket: {bucket}")


def _format_compound(compound_json: str) -> str:
    compound_map = json.loads(compound_json)
    if not isinstance(compound_map, dict):
        raise ValueError("tyre_compound must be a JSON object")
    for key in ("fl", "fr", "rl", "rr"):
        if key not in compound_map:
            raise ValueError(f"tyre_compound missing {key} entry")
    return "FL {fl} | FR {fr} | RL {rl} | RR {rr}".format(**compound_map)


def _fig_to_base64(fig: plt.Figure, *, dpi: int) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _plot_accel_envelope(model) -> str:
    points = model.max_accel_points
    coast_points = model.coast_points
    speeds = np.linspace(points[:, 0].min(), points[:, 0].max(), 120)
    max_curve = [evaluate_max_accel_curve(model, v) for v in speeds]
    coast_curve = [evaluate_coast_curve(model, v) for v in speeds]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    if model.raw_accel_samples.size:
        ax.scatter(
            model.raw_accel_samples[:, 0],
            model.raw_accel_samples[:, 1],
            color="#8d99ae",
            alpha=0.3,
            s=18,
            label="Raw accel samples",
        )
    if model.raw_brake_samples.size:
        ax.scatter(
            model.raw_brake_samples[:, 0],
            -model.raw_brake_samples[:, 1],
            color="#adb5bd",
            alpha=0.25,
            s=16,
            label="Raw decel samples",
        )
    ax.scatter(
        points[:, 0],
        points[:, 1],
        color="#2d6a4f",
        alpha=0.85,
        s=40,
        label="Bucketed max accel",
    )
    if coast_points.size:
        ax.scatter(
            coast_points[:, 0],
            coast_points[:, 1],
            color="#457b9d",
            alpha=0.75,
            s=32,
            label="Bucketed coast drag",
        )
    ax.plot(speeds, max_curve, color="#d62828", linewidth=2.0, label="Max accel fit")
    ax.plot(speeds, coast_curve, color="#4361ee", linewidth=2.0, label="Coast drag fit")
    ax.set_title("Acceleration Envelope")
    ax.set_xlabel("Speed (kph)")
    ax.set_ylabel("Acceleration (m/s^2)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    return _fig_to_base64(fig, dpi=160)


def _plot_brake_envelope(model) -> str:
    points = model.braking_power_points
    speeds = np.linspace(points[:, 0].min(), points[:, 0].max(), 120)
    brake_curve = [evaluate_brake_power_curve(model, v) for v in speeds]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    if model.raw_brake_samples.size:
        ax.scatter(
            model.raw_brake_samples[:, 0],
            model.raw_brake_samples[:, 1],
            color="#8d99ae",
            alpha=0.3,
            s=18,
            label="Raw brake samples",
        )
    ax.scatter(
        points[:, 0],
        points[:, 1],
        color="#023047",
        alpha=0.85,
        s=40,
        label="Bucketed brake points",
    )
    ax.plot(speeds, brake_curve, color="#ff7b00", linewidth=2.0, label="Brake fit")
    ax.set_title("Braking Envelope")
    ax.set_xlabel("Speed (kph)")
    ax.set_ylabel("Brake power (m/s^2)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    return _fig_to_base64(fig, dpi=160)


def _plot_fuel_consumption(avg_fuel: Dict[str, float]) -> str:
    labels = list(avg_fuel.keys())
    values = [avg_fuel[label] for label in labels]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(labels, values, color="#b56576")
    ax.set_title("Average Fuel Consumption by Compound")
    ax.set_xlabel("Tyre compound")
    ax.set_ylabel("Fuel per lap (L)")
    ax.grid(axis="y", alpha=0.25)
    return _fig_to_base64(fig, dpi=160)


def _plot_lap_time_by_age(curves: Dict[str, LapTimeCurve]) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.8))

    raw_points = [point for curve in curves.values() for point in curve.raw_points]
    if raw_points:
        ax.scatter(
            [point[0] for point in raw_points],
            [point[1] for point in raw_points],
            color="#adb5bd",
            alpha=0.3,
            s=18,
            label="Raw lap samples",
        )

    palette = plt.cm.Blues(np.linspace(0.5, 0.85, max(len(curves), 1)))
    for (compound, curve), color in zip(sorted(curves.items()), palette):
        points_sorted = sorted(curve.percentile_points, key=lambda x: x[0])
        ages = [point[0] for point in points_sorted]
        times = [point[1] for point in points_sorted]
        ax.scatter(
            ages,
            times,
            color=color,
            alpha=0.9,
            s=36,
            label=f"{compound} fastest by age",
        )
        curve_ages = np.linspace(min(ages), max(ages), 160)
        curve_times = [evaluate_lap_time_curve(curve, age) for age in curve_ages]
        ax.plot(
            curve_ages,
            curve_times,
            color=color,
            linewidth=2.2,
            label=f"{compound} fit",
        )

    ax.set_title("Lap Time by Tyre Age")
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Lap time (s)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    return _fig_to_base64(fig, dpi=160)


def _plot_track_diagram(segmented: SegmentedLap) -> str:
    phase_colors = {
        PHASE_ACCELERATION: "#6c757d",
        PHASE_BRAKING: "#e63946",
        PHASE_ENTRY: "#f4a261",
        PHASE_EXIT: "#2a9d8f",
        PHASE_MAX_ROT: "#3a86ff",
        PHASE_TRANSITION: "#9d4edd",
        PHASE_END: "#264653",
    }
    segments = segmented.segments
    if not segments:
        raise ValueError("No segments available for track diagram")

    lines: List[List[Tuple[float, float]]] = []
    colors: List[str] = []
    boundary_lines: List[List[Tuple[float, float]]] = []
    for seg in segments:
        if seg.position is None:
            continue
        next_seg = seg.next_segment or seg
        if next_seg.position is None:
            continue
        if seg.samples == 0 and next_seg.samples == 0:
            continue
        lines.append(
            [
                (-seg.position.x, seg.position.z),
                (-next_seg.position.x, next_seg.position.z),
            ]
        )
        colors.append(phase_colors.get(seg.phase, "#457b9d"))
        if seg.phase not in (PHASE_END, PHASE_TRANSITION):
            continue
        nx = seg.normal_dx
        nz = seg.normal_dz
        if nx == 0 and nz == 0:
            dx = next_seg.position.x - seg.position.x
            dz = next_seg.position.z - seg.position.z
            length = math.hypot(dx, dz)
            if length == 0:
                continue
            nx = -dz / length
            nz = dx / length
        half_len = 10.0
        start_x = seg.position.x - nx * half_len
        start_z = seg.position.z - nz * half_len
        end_x = seg.position.x + nx * half_len
        end_z = seg.position.z + nz * half_len
        boundary_lines.append([(-start_x, start_z), (-end_x, end_z)])

    if not lines:
        raise ValueError("Track diagram missing position data")

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    collection = LineCollection(lines, colors=colors, linewidths=2.2)
    ax.add_collection(collection)
    if boundary_lines:
        boundary_collection = LineCollection(
            boundary_lines,
            colors="#111827",
            linewidths=2.0,
            zorder=3,
        )
        ax.add_collection(boundary_collection)
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")

    _draw_start_finish_marker(ax, segments)
    return _fig_to_base64(fig, dpi=260)


def _draw_start_finish_marker(ax, segments) -> None:
    start = segments[0].position
    next_pos = None
    for seg in segments[1:]:
        if seg.position is None:
            continue
        next_pos = seg.position
        break
    if start is not None and next_pos is not None:
        dx = next_pos.x - start.x
        dz = next_pos.z - start.z
        length = math.hypot(dx, dz)
        if length:
            tx = dx / length
            tz = dz / length
            nx = -tz
            nz = tx
            band_width = 32.0
            band_thickness = 16.0
            square_size = band_width / 4
            square_count = 4
            padding = 2
            
            band_corners = [
                (
                    start.x + tx * (band_thickness / 2 + padding) + nx * (band_width / 2 + padding),
                    start.z + tz * (band_thickness / 2 + padding) + nz * (band_width / 2 + padding),
                ),
                (
                    start.x + tx * (band_thickness / 2 + padding) - nx * (band_width / 2 + padding),
                    start.z + tz * (band_thickness / 2 + padding) - nz * (band_width / 2 + padding),
                ),
                (
                    start.x - tx * (band_thickness / 2 + padding) - nx * (band_width / 2 + padding),
                    start.z - tz * (band_thickness / 2 + padding) - nz * (band_width / 2 + padding),
                ),
                (
                    start.x - tx * (band_thickness / 2 + padding) + nx * (band_width / 2 + padding),
                    start.z - tz * (band_thickness / 2 + padding) + nz * (band_width / 2 + padding),
                ),
            ]
            band = Polygon([(-x, z) for x, z in band_corners], closed=True)
            band.set_facecolor("#111827")
            band.set_edgecolor("none")
            band.set_zorder(3)
            ax.add_patch(band)

            for i in range(square_count):
                for j in range(2):
                    center_offset = -band_width / 2 + (i + 0.5) * square_size
                    front_back = (j - 0.5) * band_thickness / 2
                    cx = start.x + tx * front_back + nx * center_offset
                    cz = start.z + tz * front_back + nz * center_offset
                    half = square_size / 2
                    square_corners = [
                        (cx + tx * (band_thickness / 4) + nx * half, cz + tz * (band_thickness / 4) + nz * half),
                        (cx + tx * (band_thickness / 4) - nx * half, cz + tz * (band_thickness / 4) - nz * half),
                        (cx - tx * (band_thickness / 4) - nx * half, cz - tz * (band_thickness / 4) - nz * half),
                        (cx - tx * (band_thickness / 4) + nx * half, cz - tz * (band_thickness / 4) + nz * half),
                    ]
                    square = Polygon([(-x, z) for x, z in square_corners], closed=True)
                    color = "#f8f9fa" if (i + j) % 2 == 0 else "#111827"
                    square.set_facecolor(color)
                    square.set_edgecolor("none")
                    square.set_zorder(4)
                    ax.add_patch(square)

            arrow_offset = band_thickness / 2 + 8.0
            arrow_len = 16.0
            arrow_width = 12.0
            base_center_x = start.x + tx * arrow_offset
            base_center_z = start.z + tz * arrow_offset
            tip_x = start.x + tx * (arrow_offset + arrow_len)
            tip_z = start.z + tz * (arrow_offset + arrow_len)
            base_left = (base_center_x + nx * (arrow_width / 2), base_center_z + nz * (arrow_width / 2))
            base_right = (base_center_x - nx * (arrow_width / 2), base_center_z - nz * (arrow_width / 2))
            arrow = Polygon(
                [(-tip_x, tip_z), (-base_left[0], base_left[1]), (-base_right[0], base_right[1])],
                closed=True,
            )
            arrow.set_facecolor("#f8f9fa")
            arrow.set_edgecolor("none")
            arrow.set_zorder(5)
            ax.add_patch(arrow)
        else:
            ax.scatter([-start.x], [start.z], color="#111827", s=28, zorder=3)
    elif start is not None:
        ax.scatter([-start.x], [start.z], color="#111827", s=28, zorder=3)


def _build_best_lap_summary(records: List[dict]) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    for record in records:
        if record["start_in_pit"] or record["end_in_pit"]:
            continue
        lap_time = record.get("lap_time_seconds")
        if lap_time is None or lap_time <= 0:
            raise ValueError("Lap boundary record missing lap_time_seconds")
        compound = record.get("tyre_compound")
        if not compound:
            raise ValueError("Lap boundary record missing tyre_compound")
        tyre_age = record.get("tyre_age_laps")
        if tyre_age is None or tyre_age < 0:
            raise ValueError("Lap boundary record missing tyre_age_laps")
        fuel_used = record.get("fuel_used_liters")
        if fuel_used is None:
            raise ValueError("Lap boundary record missing fuel_used_liters")
        if fuel_used <= 0:
            raise ValueError(
                "Invalid fuel_used_liters in lap boundary: "
                f"{fuel_used} (compound={compound}, tyre_age={tyre_age})"
            )
        boundary_id = record.get("id")
        if boundary_id is None:
            raise ValueError("Lap boundary record missing id")
        summary.append(
            {
                "id": boundary_id,
                "compound": compound,
                "tyre_age": float(tyre_age),
                "tyre_age_label": f"{tyre_age:.1f}",
                "lap_time": _format_lap_time(lap_time),
                "valid": "Valid" if record.get("is_valid") else "Invalid",
                "fuel_used": f"{fuel_used:.2f}",
                "fuel_per_lap": f"{fuel_used:.2f}",
            }
        )

    summary.sort(key=lambda item: (item["compound"], item["tyre_age"]))
    return summary


def _build_segmented_lap(snapshot, layout_length: float, tyre_compound: str) -> SegmentedLap:
    if not snapshot.top_laps:
        raise ValueError("lap bucket snapshot missing top_laps")
    lap = snapshot.top_laps[0]
    segmented = SegmentedLap(layout_length, tyre_compound=tyre_compound)
    segmented.put_data(lap)
    return segmented


def _build_session_info(
    *,
    simulator: str,
    track: str,
    layout_length: float,
    wetness_bucket: int,
    temperature_bucket: int,
    car_name: str,
    player_name: str,
    tyre_compound: str,
    session_id,
) -> TelemetrySession:
    if not player_name:
        raise ValueError("player_name is required for session info")
    session = TelemetrySession(
        session_id=session_id,
        simulator_name=simulator,
        track_name=track,
        track_length_meters=layout_length,
        status=SessionStatus.PRACTICE,
        flag=SessionFlag.GREEN,
        session_time_seconds=0.0,
        track_wetness_bucket=wetness_bucket,
        track_temp_bucket=temperature_bucket,
        player_car_name=car_name,
        player_car_class=car_name,
        player_name=player_name,
    )
    session.player_compound = tyre_compound
    return session


def _build_player_telemetry_text(
    *,
    simulator: str,
    track: str,
    car: str,
    wetness: int,
    temperature: int,
    layout_length: float,
    tyre_compound: str,
) -> Optional[str]:
    player_snapshot = db.load_lap_bucket(
        simulator=simulator,
        track=track,
        layout_length=layout_length,
        car=car,
        wetness=wetness,
        temperature=temperature,
        tyre_compound=tyre_compound,
        is_player_lap=True,
    )
    reference_snapshot = db.load_lap_bucket(
        simulator=simulator,
        track=track,
        layout_length=layout_length,
        car=car,
        wetness=wetness,
        temperature=temperature,
        tyre_compound=tyre_compound,
        is_player_lap=False,
    )
    if not player_snapshot or not reference_snapshot:
        return None
    if not player_snapshot.top_laps or not reference_snapshot.top_laps:
        return None

    player_lap = player_snapshot.top_laps[0]
    if not getattr(player_lap, "is_player", False):
        return None

    try:
        reference_segmented = _build_segmented_lap(
            reference_snapshot,
            layout_length=layout_length,
            tyre_compound=tyre_compound,
        )
    except ValueError:
        logger.exception(
            "Unable to build reference segmented lap for %s/%s/%s",
            simulator,
            track,
            car,
        )
        return None

    session_id = getattr(player_lap, "session_id", None) or uuid4()


    session_info = _build_session_info(
        simulator=simulator,
        track=track,
        layout_length=layout_length,
        wetness_bucket=wetness,
        temperature_bucket=temperature,
        car_name=car,
        player_name= "Fuel Test", 
        tyre_compound=tyre_compound,
        session_id=session_id,
    )
    track_info = SegmentedTrack(simulator, track, layout_length)

    try:
        report_lines = build_telemetry_report(
            segmented_lap=reference_segmented,
            telemetry_lap=player_lap,
            track_info=track_info,
            session_info=session_info,
            wetness_bucket=wetness,
            temp_bucket=temperature,
        )
    except Exception:
        logger.exception(
            "Unable to build telemetry report for %s/%s/%s",
            simulator,
            track,
            car,
        )
        return None

    if not report_lines:
        return None
    return "\n\n".join(report_lines)


def _max_lap_speed_kph(lap: TelemetryLap) -> Optional[float]:
    """The lap's top speed, from frames without jitter unless every frame has it."""
    speeds = lap.frame_column("speed_kph")
    measured = np.isfinite(speeds)
    steady = measured & (lap.frame_column("is_jitter") == 0.0)
    trusted = speeds[steady] if steady.any() else speeds[measured]
    return float(trusted.max()) if trusted.size else None


def _build_car_options(
    simulator: str,
    track: str,
    wetness: int,
    temperature: int,
) -> List[Dict[str, Any]]:
    with db._db_context() as conn:
        c = conn.cursor()
        c.execute(
            '''
            SELECT car, is_player_lap, payload
            FROM lap_buckets
            WHERE simulator = ? AND track = ? AND wetness = ? AND temperature = ?
            ''',
            (simulator, track, wetness, temperature),
        )
        rows = c.fetchall()

    best_by_car: Dict[str, Dict[str, Any]] = {}
    for car_name, is_player_lap, payload in rows:
        snapshot = pickle.loads(payload)
        if not getattr(snapshot, "top_laps", None):
            raise ValueError(f"Lap bucket payload missing top_laps for car={car_name}")
        best_lap = snapshot.top_laps[0]
        best_time = best_lap.lap_time_seconds
        if best_time is None or best_time <= 0:
            raise ValueError(f"Invalid lap time in lap bucket for car={car_name}: {best_time}")
        max_speed_kph = _max_lap_speed_kph(best_lap)
        if max_speed_kph is None:
            logger.warning("Lap bucket missing speed samples for car=%s", car_name)
            max_speed_kph = 0.0

        current = best_by_car.get(car_name)
        is_player = bool(is_player_lap)
        entry = {
            "name": car_name,
            "best_time": best_time,
            "best_time_label": _format_lap_time(best_time),
            "max_speed_kph": max_speed_kph,
            "is_player_lap": is_player,
        }
        if current is None:
            best_by_car[car_name] = entry
            continue

        current_time = current["best_time"]
        current_is_player = current["is_player_lap"]
        should_replace = False
        if best_time < current_time:
            should_replace = True
        elif best_time == current_time:
            if is_player and not current_is_player:
                should_replace = True
            elif is_player == current_is_player and max_speed_kph > current["max_speed_kph"]:
                should_replace = True

        if should_replace:
            best_by_car[car_name] = entry

    return [
        {k: v for k, v in item.items() if k != "is_player_lap"}
        for item in sorted(best_by_car.values(), key=lambda item: item["best_time"])
    ]


def _resolve_race_length(
    race_length_value: Optional[float],
    race_length_unit: Optional[str],
    lap_time_seconds: Optional[float],
) -> Tuple[Optional[int], Optional[float]]:
    if race_length_value is None:
        return None, None
    if race_length_unit is None:
        raise ValueError("race_length_unit is required when race_length_value is set")
    if race_length_value <= 0:
        raise ValueError(f"Invalid race_length_value: {race_length_value}")
    if race_length_unit == "laps":
        if race_length_value % 1 != 0:
            raise ValueError("race_length_value must be a whole number of laps")
        total_laps = int(race_length_value)
        if total_laps <= 0:
            raise ValueError(f"Invalid race_length_value: {race_length_value}")
        return total_laps, None
    if race_length_unit == "minutes":
        if lap_time_seconds is None or lap_time_seconds <= 0:
            raise ValueError("lap_time_seconds is required for time-based race length")
        total_seconds = race_length_value * 60.0
        total_laps = int(math.ceil(total_seconds / lap_time_seconds))
        if total_laps <= 0:
            raise ValueError("Time-based race length resulted in zero laps")
        return total_laps, total_seconds
    raise ValueError(f"Unknown race_length_unit: {race_length_unit}")


@app.route("/", methods=["GET"])
def index():
    selected_simulator = request.args.get("simulator") or None
    selected_track = request.args.get("track") or None
    selected_car = request.args.get("car") or None
    selected_wetness_raw = request.args.get("wetness")
    selected_temperature_raw = request.args.get("temperature")
    selected_wetness = int(selected_wetness_raw) if selected_wetness_raw else None
    selected_temperature = int(selected_temperature_raw) if selected_temperature_raw else None
    selected_bucket = request.args.get("bucket_id", type=int)
    race_length_value = request.args.get("race_length_value", type=float)
    race_length_unit = request.args.get("race_length_unit") or None
    fuel_multiplier = request.args.get("fuel_multiplier", type=float, default=1.0)
    tire_multiplier = request.args.get("tire_multiplier", type=float, default=1.0)

    combos = _db_uncached(db.get_available_lap_bucket_combinations)
    simulators = sorted({sim for sim, _, _ in combos})
    tracks = (
        sorted({track for sim, track, _ in combos if sim == selected_simulator})
        if selected_simulator
        else []
    )
    conditions = (
        _db_uncached(db.get_lap_bucket_conditions, selected_simulator, selected_track)
        if selected_simulator and selected_track
        else []
    )
    wetness_options = [
        {"value": value, "label": _format_wetness_bucket_label(value)}
        for value in sorted({item["wetness"] for item in conditions})
    ] if conditions else []
    temperature_options = [
        {"value": value, "label": _format_temperature_bucket_label(value)}
        for value in sorted({item["temperature"] for item in conditions})
    ] if conditions else []
    car_options: List[Dict[str, Any]] = []
    if (
        selected_simulator
        and selected_track
        and selected_wetness is not None
        and selected_temperature is not None
    ):
        car_options = _build_car_options(
            selected_simulator,
            selected_track,
            selected_wetness,
            selected_temperature,
        )

    bucket_choices: List[Dict[str, Any]] = []
    if (
        selected_simulator
        and selected_track
        and selected_car
        and selected_wetness is not None
        and selected_temperature is not None
    ):
        raw_choices = _db_uncached(
            db.get_lap_bucket_choices,
            selected_simulator,
            selected_track,
            selected_car,
            selected_wetness,
            selected_temperature,
        )
        for item in raw_choices:
            compound_label = _format_compound(item["tyre_compound"])
            bucket_choices.append(
                {
                    **item,
                    "compound_label": compound_label,
                    "label": (
                        f"{item['layout_length']:.1f}m | {compound_label}"
                    ),
                }
            )

    plots: Dict[str, Optional[str]] = {
        "accel": None,
        "brake": None,
        "fuel": None,
        "lap_time": None,
        "track": None,
    }
    stats: Dict[str, Optional[str]] = {}
    notes: Dict[str, Optional[str]] = {"fuel": None, "lap_time": None, "strategy": None}
    player_telemetry_text: Optional[str] = None
    records: List[dict] = []
    best_lap_summary: List[Dict[str, Any]] = []
    tyre_envelopes: List[Dict[str, Any]] = []
    race_weather_label: Optional[str] = None
    race_config: Optional[Dict[str, Any]] = None
    strategies_view: List[Dict[str, Any]] = []
    lap_time_curves: Dict[str, LapTimeCurve] = {}
    avg_fuel: Dict[str, float] = {}
    lap_time_curves_error: Optional[ValueError] = None
    fast_percentile = 0.9

    if (
        selected_simulator
        and selected_track
        and selected_car
        and selected_wetness is not None
        and selected_temperature is not None
    ):
        records = _db_uncached(
            db.get_lap_boundaries,
            selected_simulator,
            selected_track,
            selected_car,
            selected_wetness,
            selected_temperature,
        )
        best_lap_summary = _build_best_lap_summary(records)
        avg_fuel = average_fuel_consumption_by_compound(records)
        wetness_label = _format_wetness_bucket_label(selected_wetness)
        temperature_label = _format_temperature_bucket_label(selected_temperature)
        race_weather_label = f"{wetness_label} | {temperature_label}"
        try:
            lap_time_curves = build_lap_time_curves_by_compound_age(
                records,
                fast_percentile=fast_percentile,
            )
        except ValueError as exc:
            logger.exception(
                "Unable to build lap time curves for %s/%s/%s",
                selected_simulator,
                selected_track,
                selected_car,
            )
            lap_time_curves_error = exc
        if lap_time_curves:
            envelopes = build_tyre_performance_envelopes(lap_time_curves)
            tyre_envelopes = [
                {
                    "compound": envelope.compound,
                    "good_age": f"{envelope.age_at_good_performance:.1f}",
                    "risk_age": f"{envelope.age_at_risk_performance:.1f}",
                }
                for envelope in sorted(envelopes.values(), key=lambda item: item.compound)
            ]

    if selected_bucket is not None:
        if selected_wetness is None or selected_temperature is None:
            raise ValueError("Selected lap bucket requires wetness and temperature filters")
        bucket_meta = next(
            (bucket for bucket in bucket_choices if bucket["rowid"] == selected_bucket),
            None,
        )
        if bucket_meta is None:
            raise ValueError("Selected lap bucket was not found")
        if (
            bucket_meta["wetness"] != selected_wetness
            or bucket_meta["temperature"] != selected_temperature
        ):
            raise ValueError("Selected lap bucket does not match wetness/temperature filters")

        snapshot = db.load_lap_bucket_by_rowid(selected_bucket)
        if snapshot is None:
            raise ValueError("Lap bucket payload missing for selected bucket")

        segmented = _build_segmented_lap(
            snapshot,
            layout_length=float(bucket_meta["layout_length"]),
            tyre_compound=bucket_meta["tyre_compound"],
        )
        if (
            selected_simulator
            and selected_track
            and selected_car
            and selected_wetness is not None
            and selected_temperature is not None
        ):
            player_telemetry_text = _build_player_telemetry_text(
                simulator=selected_simulator,
                track=selected_track,
                car=selected_car,
                wetness=selected_wetness,
                temperature=selected_temperature,
                layout_length=float(bucket_meta["layout_length"]),
                tyre_compound=bucket_meta["tyre_compound"],
            )

        model = build_input_curve_model(segmented.segments)
        plots["accel"] = _plot_accel_envelope(model)
        plots["brake"] = _plot_brake_envelope(model)
        plots["track"] = _plot_track_diagram(segmented)

        lap = snapshot.top_laps[0]
        stats = {
            "lap_time": _format_lap_time(lap.lap_time_seconds),
            "segments": str(len(segmented.segments)),
            "frames": str(len(lap.frames)),
        }

        if avg_fuel:
            plots["fuel"] = _plot_fuel_consumption(avg_fuel)
        else:
            notes["fuel"] = "No lap boundary fuel data for this combination."
        if lap_time_curves:
            plots["lap_time"] = _plot_lap_time_by_age(lap_time_curves)
        else:
            if lap_time_curves_error is not None:
                notes["lap_time"] = f"Lap time curves unavailable: {lap_time_curves_error}"
            else:
                notes["lap_time"] = "No lap boundary lap-time data for this combination."

        try:
            total_laps, total_seconds = _resolve_race_length(
                race_length_value,
                race_length_unit,
                lap.lap_time_seconds,
            )
        except ValueError as exc:
            logger.exception(
                "Invalid race length inputs for %s/%s/%s",
                selected_simulator,
                selected_track,
                selected_car,
            )
            total_laps = None
            total_seconds = None
            notes["strategy"] = f"Strategy unavailable: {exc}"
        if total_laps is not None:
            race_config = {
                "length_value": race_length_value,
                "length_unit": race_length_unit,
                "length_label": (
                    f"{total_laps} laps"
                    if race_length_unit == "laps"
                    else f"{race_length_value:.1f} min"
                ),
                "total_laps": total_laps,
                "weather_label": race_weather_label,
                "lap_time_basis": _format_lap_time(lap.lap_time_seconds),
            }
            if total_seconds is not None:
                race_config["total_seconds"] = total_seconds
                race_config["total_time_formatted"] = _format_lap_time(total_seconds)
            if not lap_time_curves:
                notes["strategy"] = "Strategy unavailable: lap time curves are missing."
            elif not avg_fuel:
                notes["strategy"] = "Strategy unavailable: fuel consumption data is missing."
            else:
                try:
                    fuel_capacity = derive_fuel_capacity_liters(records)
                    race_config["fuel_capacity"] = f"{fuel_capacity:.1f}"
                    fuel_capacity_liters = fuel_capacity
                except ValueError as exc:
                    logger.exception(
                        "Unable to derive fuel capacity for %s/%s/%s",
                        selected_simulator,
                        selected_track,
                        selected_car,
                    )
                    notes["strategy"] = f"Strategy unavailable: {exc}"
                else:
                    from coaching.strategy_config import TyreChangeMode
                    
                    candidates = find_all_strategy_candidates(
                        records=records,
                        total_laps=total_laps,
                        fuel_capacity_liters=fuel_capacity_liters,
                        fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                        fast_percentile=0.9,
                        total_time_seconds=total_seconds,
                        fuel_multiplier=fuel_multiplier,
                        tire_multiplier=tire_multiplier,
                    )
                    
                    if candidates is None:
                        notes["strategy"] = "Strategy unavailable: no feasible strategies found with current data."
                    else:
                        fuel_profile_names = {
                            "balanced": "Balanced",
                            "mild": "Mild",
                            "medium": "Medium",
                        }
                        fuel_saving_labels = {
                            "balanced": "0%",
                            "mild": "4.5%",
                            "medium": "7.5%",
                        }
                        pace_labels = {
                            "balanced": "0%",
                            "mild": "0.3%",
                            "medium": "0.5%",
                        }
                        tyre_mode_names = {
                            TyreChangeMode.FULL_CHANGE: "Full Change",
                            TyreChangeMode.EVERY_OTHER_STOP: "Every Other",
                        }
                        
                        envelopes = build_tyre_performance_envelopes(
                            build_lap_time_curves_by_compound_age(records, fast_percentile=0.9)
                        )
                        
                        strategies_view: List[Dict[str, Any]] = []
                        for candidate in candidates:
                            strategy = candidate["strategy"]
                            fuel_profile = candidate["fuel_profile"]
                            tyre_mode = candidate["tyre_mode"]
                            
                            stint_pit_times = []
                            for i in range(len(strategy.stints) - 1):
                                next_stint = strategy.stints[i + 1]
                                pit_time = calculate_pit_stop_time_with_mode(
                                    fuel_liters=next_stint.start_fuel_liters,
                                    tyre_change_mode=tyre_mode,
                                    is_change_stop=next_stint.is_tyre_change_stop,
                                    params=DEFAULT_STRATEGY_PARAMETERS
                                )
                                stint_pit_times.append(_format_lap_time(pit_time))
                            # Last stint has no pit stop after it
                            stint_pit_times.append("")
                            
                            # For time-based races, projected finish is race duration plus a fraction
                            # of the final lap: a strategy may run one lap beyond the race time.
                            projected_finish_time = candidate["total_time"]
                            overrun_seconds = None
                            if total_seconds is not None:
                                overrun_seconds = candidate["total_time"] - total_seconds
                                # Cap projected finish time at race duration + one lap (max overrun)
                                max_overrun = strategy.stints[-1].avg_lap_time_seconds if strategy.stints else 0
                                if overrun_seconds > max_overrun:
                                    projected_finish_time = total_seconds + max_overrun
                                    overrun_seconds = max_overrun
                            
                            strategies_view.append({
                                "name": f"{fuel_profile_names[fuel_profile]} - {tyre_mode_names[tyre_mode]}",
                                "fuel_saving_label": fuel_saving_labels[fuel_profile],
                                "pace_label": pace_labels[fuel_profile],
                                "tyre_mode_label": tyre_mode_names[tyre_mode],
                                "total_time": _format_lap_time(projected_finish_time),
                                "total_time_seconds": projected_finish_time,
                                "total_time_seconds_uncapped": candidate["total_time"],
                                "total_laps": candidate["total_laps"],
                                "pit_stops": strategy.pit_stops,
                                "stints": [
                                    {
                                        "index": i + 1,
                                        "compound": stint.compound,
                                        "laps": stint.laps,
                                        "start_fuel": f"{stint.start_fuel_liters:.1f}",
                                        "fuel_per_lap": f"{stint.fuel_per_lap:.2f}",
                                        "avg_lap_time": _format_lap_time(stint.avg_lap_time_seconds),
                                        "stint_time": _format_lap_time(stint.total_time_seconds),
                                        "tyre_change_mode": stint.tyre_change_mode.value,
                                        "is_tyre_change_stop": stint.is_tyre_change_stop,
                                        "tyre_age_offset": f"{stint.tyre_age_start_offset:.1f}",
                                        "tyre_cliff": f"{envelopes[stint.compound].age_at_good_performance / tire_multiplier:.1f}" if stint.compound in envelopes else "N/A",
                                        "fuel_max_laps": f"{int(fuel_capacity_liters / stint.fuel_per_lap)}",
                                        "max_stint_laps": f"{envelopes[stint.compound].age_at_good_performance / tire_multiplier:.0f}" if stint.compound in envelopes else "N/A",
                                        "pit_time": stint_pit_times[i],
                                    }
                                    for i, stint in enumerate(strategy.stints)
                                ],
                                "mid_age_note": "Tyre performance approximated at mid-age between good and risk thresholds."
                            })
                        
                        if total_seconds is not None:
                            strategies_view.sort(key=lambda s: (-s["total_laps"], s["total_time_seconds_uncapped"]))
                        else:
                            strategies_view.sort(key=lambda s: s["total_time_seconds"])

    return render_template(
        "index.html",
        simulators=simulators,
        tracks=tracks,
        wetness_options=wetness_options,
        temperature_options=temperature_options,
        car_options=car_options,
        bucket_choices=bucket_choices,
        selected_simulator=selected_simulator,
        selected_track=selected_track,
        selected_car=selected_car,
        selected_wetness=selected_wetness,
        selected_temperature=selected_temperature,
        selected_bucket=selected_bucket,
        race_length_value=race_length_value,
        race_length_unit=race_length_unit,
        fuel_multiplier=fuel_multiplier,
        tire_multiplier=tire_multiplier,
        plots=plots,
        stats=stats,
        notes=notes,
        player_telemetry_text=player_telemetry_text,
        best_laps=best_lap_summary,
        tyre_envelopes=tyre_envelopes,
        race_weather_label=race_weather_label,
        race_config=race_config,
        strategies=strategies_view,
    )


def _build_filter_params(form_data) -> Dict[str, str]:
    params: Dict[str, str] = {}
    for key in ("simulator", "track", "car", "wetness", "temperature"):
        value = form_data.get(key)
        if value:
            params[key] = value
    return params


@app.route("/lap-bucket/delete", methods=["POST"])
def delete_lap_bucket():
    bucket_id_raw = request.form.get("bucket_id")
    if not bucket_id_raw:
        raise ValueError("bucket_id is required to delete lap bucket")
    try:
        bucket_id = int(bucket_id_raw)
    except ValueError as exc:
        raise ValueError("bucket_id must be an integer") from exc
    db.delete_lap_bucket_by_rowid(bucket_id)
    return redirect(url_for("index", **_build_filter_params(request.form)))


@app.route("/lap-boundary/delete", methods=["POST"])
def delete_lap_boundary():
    boundary_id_raw = request.form.get("boundary_id")
    if not boundary_id_raw:
        raise ValueError("boundary_id is required to delete lap boundary")
    try:
        boundary_id = int(boundary_id_raw)
    except ValueError as exc:
        raise ValueError("boundary_id must be an integer") from exc
    db.delete_lap_boundary_by_id(boundary_id)
    return redirect(url_for("index", **_build_filter_params(request.form)))


if __name__ == "__main__":
    debug_mode = is_debug_mode()
    if debug_mode:
        logger.info("Starting Flask app in DEBUG mode")
    else:
        logger.info("Starting Flask app in PRODUCTION mode")
    app.run(debug=debug_mode)
