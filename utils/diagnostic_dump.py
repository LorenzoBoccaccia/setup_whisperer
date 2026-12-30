# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Post-mortem dumps of inputs that cannot be reconstructed after a failure."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

logger = logging.getLogger(__name__)

DUMP_DIR = Path("diagnostics")


def _as_json(value: Any) -> Any:
    """Render what json does not know, so callers can hand over raw arrays."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not serialisable in a diagnostic dump")


def write_failure_dump(name: str, data: Mapping[str, Any]) -> Path:
    """Write ``data`` as JSON under ``diagnostics/`` and return the file written.

    The path is logged at ERROR so it can be found from the log alone, and is
    also meant to be quoted in the exception that follows: whoever reads either
    one lands on the same file.
    """
    DUMP_DIR.mkdir(parents=True, exist_ok=True)
    path = DUMP_DIR / f"{name}_{datetime.now():%Y-%m-%d_%H-%M-%S-%f}.json"
    path.write_text(json.dumps(data, indent=2, default=_as_json), encoding="utf-8")
    logger.error("%s failed; input dumped to %s", name, path)
    return path
