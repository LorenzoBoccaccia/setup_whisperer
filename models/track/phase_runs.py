# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Grouping of consecutive segments that share a classification key.

Collapses per-segment keys into maximal runs once for both the live overlay and
the post-lap telemetry report.
"""

from typing import List, Sequence, Tuple, TypeVar

K = TypeVar("K")


def consecutive_runs(keys: Sequence[K]) -> List[Tuple[K, int, int]]:
    """Maximal runs of equal keys as ``(key, first_position, last_position)``.

    Positions index into ``keys``; the runs tile the input exactly.
    """
    runs: List[List] = []
    for position, key in enumerate(keys):
        if runs and runs[-1][0] == key:
            runs[-1][2] = position
        else:
            runs.append([key, position, position])
    return [(key, first, last) for key, first, last in runs]
