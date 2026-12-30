# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read back the setup journal: what the car is set to, and what changed."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from game_monitor.connectors.beamng.setup_journal import (
    DEFAULT_JOURNAL,
    diff_variables,
    read_entries,
)


def _heading(var: Dict[str, Any]) -> str:
    category = var.get("category") or "Other"
    sub = var.get("subCategory")
    return f"{category} / {sub}" if sub else category


def _value(var: Dict[str, Any], key: str = "val") -> str:
    unit = var.get("unit") or ""
    return f"{var[key]:+.3g}{unit}".rstrip()


def format_setup(entry: Dict[str, Any]) -> str:
    lines = [f"{entry['car']}   recorded {entry['recorded_at']}"]
    speed = entry.get("speed_kph")
    if speed is not None:
        lines.append(
            f"  measured at {speed:.1f} kph"
            + ("  (parked -- static geometry)" if speed < 1.0 else "  (moving -- geometry is under load)")
        )

    alignment = entry.get("alignment")
    if alignment:
        lines.append("")
        lines.append(f"  {'':6}{'camber':>9}{'toe':>9}{'caster':>9}{'SAI':>9}{'press':>9}")
        for corner, values in alignment.items():
            lines.append(
                f"  {corner:6}{values['camber_deg']:9.2f}{values['toe_deg']:9.2f}"
                f"{values['caster_deg']:9.2f}{values['sai_deg']:9.2f}"
                f"{values['pressure_kpa']:9.1f}"
            )
    height = entry.get("ride_height_mm")
    if height:
        lines.append(
            f"  ride height  front {height['front']:.1f} mm   rear {height['rear']:.1f} mm"
            f"   rake {height['rake']:+.1f} mm"
        )

    grouped: Dict[str, List[str]] = {}
    for name, var in entry["variables"].items():
        label = var.get("title") or name
        grouped.setdefault(_heading(var), []).append(f"    {label:<38} {_value(var):>12}")
    lines.append("")
    for heading in sorted(grouped):
        lines.append(f"  {heading}")
        lines.extend(sorted(grouped[heading]))
    return "\n".join(lines)


def format_diff(before: Dict[str, Any], after: Dict[str, Any]) -> str:
    changes = diff_variables(before["variables"], after["variables"])
    header = f"changes  {before['recorded_at']}  ->  {after['recorded_at']}"
    if not changes:
        return f"{header}\n  no tuning values changed"
    lines = [header]
    for name, change in changes.items():
        label = change.get("title") or name
        unit = change.get("unit") or ""
        if "added" in change:
            lines.append(f"  + {label:<38} {change['added']:+.3g}{unit}")
        elif "removed" in change:
            lines.append(f"  - {label:<38} {change['removed']:+.3g}{unit}")
        else:
            lines.append(
                f"    {label:<38} {change['from']:+.3g} -> {change['to']:+.3g}{unit}"
                f"   ({change['delta']:+.3g})"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    parser.add_argument("--list", action="store_true", help="one line per recorded setup")
    parser.add_argument("--diff", nargs=2, type=int, metavar=("FROM", "TO"),
                        help="compare two entries by the index --list prints")
    args = parser.parse_args()

    entries = read_entries(args.journal)
    if not entries:
        print(f"no setups recorded in {args.journal} yet")
        return 1

    if args.list:
        for index, entry in enumerate(entries):
            height = entry.get("ride_height_mm") or {}
            rake = f"rake {height['rake']:+.1f} mm" if height else ""
            print(f"{index:3d}  {entry['recorded_at']}  {entry['car']:<28} {rake}")
        return 0

    if args.diff:
        print(format_diff(entries[args.diff[0]], entries[args.diff[1]]))
        return 0

    print(format_setup(entries[-1]))
    if len(entries) > 1:
        print()
        print(format_diff(entries[-2], entries[-1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
