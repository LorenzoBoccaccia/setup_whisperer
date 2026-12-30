# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import sys
import pytest
from unittest.mock import patch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

def test_app_run_debug_is_not_hardcoded_true():
    """app.run(debug=True) is not hardcoded in app.py."""
    app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "app.run(debug=True)" not in content, "Found hardcoded debug=True in app.py"

    assert "def is_debug_mode()" in content
    assert "DEBUG_TRUE_VALUES" in content
    assert "app.run(debug=debug_mode)" in content

def test_is_debug_mode_logic():
    """is_debug_mode parses FLASK_DEBUG values as expected."""
    try:
        from app import is_debug_mode
    except ImportError:
        pytest.skip("Could not import app.py for unit testing")

    cases = [
        ("true", True),
        ("True", True),
        ("1", True),
        ("t", True),
        ("T", True),
        ("false", False),
        ("0", False),
        ("no", False),
        ("random", False),
        (None, False),
    ]

    for env_val, expected in cases:
        if env_val is None:
            with patch.dict(os.environ, {}, clear=True):
                 assert is_debug_mode() == expected, f"Failed for env=None (unset)"
        else:
            with patch.dict(os.environ, {"FLASK_DEBUG": env_val}):
                assert is_debug_mode() == expected, f"Failed for FLASK_DEBUG={env_val}"
