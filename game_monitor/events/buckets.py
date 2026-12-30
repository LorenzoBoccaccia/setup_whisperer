# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bucket constants for weather/track conditions."""

from models.track.constants import WETNESS_BUCKETS, TEMP_BUCKETS

__all__ = ["WETNESS_BUCKETS", "TEMP_BUCKETS"]


def bucket_wetness(track_wetness: int) -> int:
    for bucket, (_lo, hi) in enumerate(WETNESS_BUCKETS[:-1]):
        if track_wetness <= hi:
            return bucket
    return len(WETNESS_BUCKETS) - 1


def bucket_temperature(temp_c: float) -> int:
    for bucket, threshold in enumerate(TEMP_BUCKETS):
        if temp_c <= threshold:
            return bucket
    return len(TEMP_BUCKETS)
