# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

def format_laptime(seconds: float) -> str:
    """Formats a lap time in seconds into a readable format.
    e.g., 88.456 -> "1:28.456", 65.123 -> "1:05.123", 45.678 -> "45.678"
    """
    if seconds <= 0:
        return "0.000"
    
    rounded_seconds = round(seconds, 3)

    minutes = int(rounded_seconds // 60)
    remaining_seconds = rounded_seconds % 60
    
    if minutes > 0:
        return f"{minutes}:{remaining_seconds:06.3f}"
    else:
        return f"{remaining_seconds:.3f}"
