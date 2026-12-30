# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Track-related constants."""


SEGMENT_LENGTH = 10  # meters per segment

# Wetness buckets: [(min%, max%), ...]
WETNESS_BUCKETS = [(0, 33), (34, 50), (51, 66), (67, 100)]

# Temperature buckets in Celsius: thresholds for Cold/Temperate/Hot
TEMP_BUCKETS = [15, 30]  # <=15, 16-30, >30
