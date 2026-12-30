# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

SEGMENT_LENGTH_M = 10.0

# Every lateral measurement that treats the car as occupying space rather than
# being a point shares this figure — side-by-side clearance, racing-line width,
# and whether all four wheels are actually past a track edge.
CAR_WIDTH_METERS = 2.0
HALF_CAR_WIDTH_METERS = CAR_WIDTH_METERS / 2.0

# The length every longitudinal measurement shares: the window in which a car
# alongside is a side-by-side call.
CAR_LENGTH_METERS = 5.0

# m/s^2 in one g, for sims that publish acceleration in m/s^2.
STANDARD_GRAVITY_MS2 = 9.80665

# Built-in Apache-2.0 synthetic voice (VoxRT Linnet 35M) used when no other is chosen.
DEFAULT_VOICE_KEY = "linnet-en-m1"

# Logged only when the user asked to stop, so a watcher can tell a deliberate close from a crash.
USER_TERMINATED_LOG_MARKER = "USER TERMINATED DO NOT RESTART"
