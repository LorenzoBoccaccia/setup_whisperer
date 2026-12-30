# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Default value of a dataclass field, including factory defaults."""

from dataclasses import MISSING, Field
from typing import Any


def declared_default(field: Field) -> Any:
    """The field's default, a fresh one from its factory, or MISSING when it is required."""
    if field.default is not MISSING:
        return field.default
    if field.default_factory is not MISSING:
        return field.default_factory()
    return MISSING
