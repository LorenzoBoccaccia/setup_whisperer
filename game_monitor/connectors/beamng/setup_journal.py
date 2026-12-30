# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Append-only JSONL journal of the car setup, written when it changes.

An entry holds `variables` (tuning values on the menu's scale), `alignment`
(measured from the nodes) and `ride_height_mm`. Entries are written only when
the setup differs from the last recorded one.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_JOURNAL = Path("beamng_setups.jsonl")

# Slot order matches the car struct: pinned in the mod by the jbeam's own names.
CORNERS = ("FL", "FR", "RL", "RR")

# Per-corner geometry channels; ride height is per axle and recorded separately.
ALIGNMENT_CHANNELS = {
    "camber_deg": "camber",
    "toe_deg": "toe",
    "caster_deg": "caster",
    "sai_deg": "sai",
    "pressure_kpa": "tyrePressure",
    "suspension_travel_mm": "suspTravel",
}


def _signature(variables: Dict[str, Any]) -> str:
    """Identity of a set of tuning values, rounded to a thousandth of a display unit."""
    return json.dumps({k: round(v["val"], 3) for k, v in sorted(variables.items())})


def variables_by_name(setup: Dict[str, Any]) -> Dict[str, Any]:
    """The `setup` packet's variable list, keyed by name."""
    return {entry["name"]: entry for entry in setup.get("variables") or []}


class SetupJournal:
    """Writes a setup snapshot only when the setup changes.

    Holds the last signature written so a restart does not duplicate the entry
    the mod force-sends on every handshake.
    """

    def __init__(self, path: Path = DEFAULT_JOURNAL) -> None:
        self._path = Path(path)
        self._last_signature: Optional[str] = self._signature_of_last_entry()

    def _signature_of_last_entry(self) -> Optional[str]:
        entries = read_entries(self._path)
        return entries[-1]["signature"] if entries else None

    def observe(self, setup: Dict[str, Any], car: Optional[Dict[str, Any]], car_name: str) -> None:
        """Record this setup if it is not the one already recorded."""
        variables = variables_by_name(setup)
        if not variables:
            return
        signature = _signature(variables)
        if signature == self._last_signature:
            return
        self._last_signature = signature
        entry = _build_entry(variables, signature, car, car_name)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        logger.info(
            "BeamNG: setup change recorded for %s (%d tuning values) -> %s",
            car_name, len(variables), self._path,
        )


def _build_entry(
    variables: Dict[str, Any], signature: str, car: Optional[Dict[str, Any]], car_name: str
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "car": car_name,
        "signature": signature,
        "variables": {
            name: {
                key: entry_value
                for key, entry_value in var.items()
                if key != "name" and entry_value is not None
            }
            for name, var in variables.items()
        },
    }
    if car is None:
        return entry

    # Recorded alongside geometry because speed affects the measurement: aero
    # load, roll and steering are not static alignment.
    entry["speed_kph"] = round(float(car["speed"]) * 3.6, 1)
    entry["alignment"] = {
        corner: {
            field: round(float(car[channel][slot]), 3)
            for field, channel in ALIGNMENT_CHANNELS.items()
        }
        for slot, corner in enumerate(CORNERS)
    }
    front, rear = float(car["rideHeightFront"]), float(car["rideHeightRear"])
    entry["ride_height_mm"] = {
        "front": round(front, 1),
        "rear": round(rear, 1),
        "rake": round(rear - front, 1),
    }
    return entry


def read_entries(path: Path = DEFAULT_JOURNAL) -> List[Dict[str, Any]]:
    """Every recorded setup, oldest first."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def diff_variables(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """What changed between two entries' `variables`, keyed by variable name.

    Added and removed names mean a part swap altered which sliders exist.
    """
    changes: Dict[str, Any] = {}
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        if old is None:
            changes[name] = {"added": new["val"], "unit": new.get("unit"), "title": new.get("title")}
        elif new is None:
            changes[name] = {"removed": old["val"], "unit": old.get("unit"), "title": old.get("title")}
        elif round(old["val"], 3) != round(new["val"], 3):
            changes[name] = {
                "from": old["val"],
                "to": new["val"],
                "delta": new["val"] - old["val"],
                "unit": new.get("unit"),
                "title": new.get("title"),
                "category": new.get("category"),
                "subCategory": new.get("subCategory"),
            }
    return changes
