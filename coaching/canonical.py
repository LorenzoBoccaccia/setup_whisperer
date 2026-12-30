# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Canonical identity mapping (track, car, compound) for the pooled degradation model.

Pure string-to-key mapping; connector tables are imported lazily on first lookup to
avoid a circular import. No function raises: lookup misses fall back to generic
normalization (or None for compounds).
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Collapse all non-alphanumeric runs to a single space; idempotent normalizer.
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# AC mod/DLC track folder author prefixes (folder-id-shaped only, so display names
# pass through untouched). Unknown prefixes merely yield a uglier but stable key.
_MOD_TRACK_PREFIXES: Tuple[str, ...] = (
    "aa_",
    "acf_",
    "acu_",
    "jt_",
    "ks_",
    "lilski_",
    "rmi_",
    "rt_",
    "sx_",
    "vhe_",
)


def _normalize_name(raw: str) -> str:
    """Lowercase and collapse all punctuation/underscore runs to single spaces."""
    return _NON_ALNUM.sub(" ", raw.lower()).strip()


def _strip_mod_prefix(name: str) -> str:
    """Drop at most one known mod-author prefix from a lowercased folder id."""
    for prefix in _MOD_TRACK_PREFIXES:
        # Never strip down to nothing: a track literally named 'ks_' keeps identity.
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):]
    return name


# Curated aliases keyed by normalized circuit string; value is (canonical circuit,
# layout hint). Layout hints combine with, never replace, any parsed layout suffix.
_TRACK_ALIASES: Dict[str, Tuple[str, str]] = {
    # Paul Ricard: the mod folder ('jt_paul_ricard') and the LMU display name
    # already meet at 'paul ricard' through generic normalization; this entry
    # catches the longer official display form.
    "circuit paul ricard": ("paul ricard", ""),
    # Spa: 'ks_spa' normalizes to 'spa', the LMU name to the full mouthful.
    "spa": ("spa francorchamps", ""),
    "circuit de spa francorchamps": ("spa francorchamps", ""),
    # Imola: the official venue name shares no words with 'ks_imola'.
    "autodromo enzo e dino ferrari": ("imola", ""),
    "autodromo internazionale enzo e dino ferrari": ("imola", ""),
    # Bahrain: one venue, two display names that ARE the layout choice.
    "bahrain international circuit": ("bahrain", "grand prix"),
    "bahrain outer circuit": ("bahrain", "outer"),
    # Silverstone: the modern GP circuit. 'ks_silverstone1967' is kept as a
    # SEPARATE circuit below — the 1967 layout is a physically different
    # track (old perimeter road course), not a config of the modern one, so
    # its degradation data must not pool with modern Silverstone.
    "silverstone grand prix circuit": ("silverstone", "grand prix"),
    "silverstone1967": ("silverstone 1967", ""),
    # Laguna Seca: generic normalization unifies 'ks_laguna_seca' and
    # 'Laguna Seca'; this catches the sponsored display name.
    "weathertech raceway laguna seca": ("laguna seca", ""),
    # Fuji.
    "fuji speedway": ("fuji", ""),
    "fuji international speedway": ("fuji", ""),
    # Sebring: like Bahrain, the display name is the layout choice.
    "sebring international raceway": ("sebring", "full"),
    "sebring school circuit": ("sebring", "school"),
}


@dataclass(frozen=True)
class TrackKey:
    """Canonical track identity: same circuit pools k_track, layouts stay
    distinct for the tyre-km axis (different layout = different length and
    corner set). layout is '' when the source name carries no layout."""
    circuit: str
    layout: str


def canonical_track(simulator_name: str, track_name: str) -> TrackKey:
    """Map any sim/DB track string to a canonical (circuit, layout) key.

    Splits ``'<circuit> - <layout>'``; mod prefixes only match folder-id heads, so
    no per-simulator branching is needed.
    """
    if not isinstance(track_name, str) or not track_name.strip():
        # Broken data still needs a stable, poolable-with-itself key.
        return TrackKey(circuit="unknown", layout="")

    raw = track_name.strip()
    if " - " in raw:
        # First separator wins; a multi-dash tail collapses into one layout.
        raw_circuit, raw_layout = raw.split(" - ", 1)
    else:
        raw_circuit, raw_layout = raw, ""

    # Prefix-strip before punctuation collapse: the prefix includes the underscore.
    circuit = _normalize_name(_strip_mod_prefix(raw_circuit.strip().lower()))
    layout = _normalize_name(raw_layout)

    alias = _TRACK_ALIASES.get(circuit)
    if alias is not None:
        circuit, layout_hint = alias
        if layout_hint:
            layout = f"{layout_hint} {layout}".strip()

    if not circuit:
        circuit = "unknown"
    return TrackKey(circuit=circuit, layout=layout)


# Lazily built lookups over the AC car table; None means not yet built.
_ac_car_indexes: Optional[Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]] = None


def _get_ac_car_indexes() -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    """Build (once) bidirectional AC car lookups: folder -> display, display -> (display, class).

    The display index is authoritative (first table entry wins for duplicate display
    names). Lazy and failure-guarded so a missing connector stack degrades gracefully.
    """
    global _ac_car_indexes
    if _ac_car_indexes is not None:
        return _ac_car_indexes
    folder_to_display: Dict[str, str] = {}
    display_index: Dict[str, Tuple[str, str]] = {}
    try:
        from game_monitor.connectors.assetto_corsa.car_class_mapping import (
            CAR_CLASS_MAPPING,
        )
    except Exception:
        logger.warning(
            "canonical: AC car table unavailable, car keys fall back to "
            "generic normalization",
            exc_info=True,
        )
    else:
        for folder_id, (display, car_class) in CAR_CLASS_MAPPING.items():
            folder_to_display.setdefault(folder_id.lower(), display)
            folder_to_display.setdefault(_normalize_name(folder_id), display)
            display_index.setdefault(_normalize_name(display), (display, car_class))
    _ac_car_indexes = (folder_to_display, display_index)
    return _ac_car_indexes


@dataclass(frozen=True)
class CarKey:
    """Canonical car identity: car_id is the normalized display/model name,
    car_class the pooling class ('GT3', 'LMH', ..., or 'unknown')."""
    car_id: str
    car_class: str


# Collapse synonymous class labels onto the AC table's canonical labels (lowercased keys).
_CAR_CLASS_ALIASES: Dict[str, str] = {
    "hypercar": "LMH",
    "lmdh": "LMH",
    # LMGT3 cars are homologated GT3 chassis; pool them with GT3.
    "lmgt3": "GT3",
}


def _normalize_car_class(label: Optional[str]) -> Optional[str]:
    """Collapse synonymous class labels onto one canonical pooling key."""
    if not isinstance(label, str) or not label.strip():
        return label
    text = label.strip()
    return _CAR_CLASS_ALIASES.get(text.lower(), text)


# Class words carried literally in some model names, matched as whole normalized tokens.
_MODEL_CLASS_TOKENS: Tuple[str, ...] = ("lmgt3", "lmdh", "lmh", "lmp2", "lmp3", "gte")

# Curated classes for models whose names do not state their class (keyed by
# normalized model name). Unrecognized models stay 'unknown'.
_MODEL_CLASSES: Dict[str, str] = {
    # Hypercar (LMH + LMDh): one class on track, one pooling key.
    "alpine a424": "LMH",
    "bmw m hybrid v8": "LMH",
    "cadillac v series r": "LMH",
    "ferrari 499p": "LMH",
    "isotta fraschini tipo 6 c": "LMH",
    "lamborghini sc63": "LMH",
    "peugeot 9x8": "LMH",
    "porsche 963": "LMH",
    "toyota gr010 hybrid": "LMH",
    "vanwall vandervell 680": "LMH",
    # LMP2 - the spec Oreca. Its degradation has nothing to do with the GT3
    # field it currently shares an 'unknown' pool with.
    "oreca 07": "LMP2",
    # LMP3.
    "ginetta g61 lt p3 evo": "LMP3",
    "ligier js p325": "LMP3",
    # GTE: kept distinct from GT3 (different aero/tyre regulation, not a
    # BoP'd GT3 like LMGT3 is).
    "aston martin vantage amr": "GTE",
    "chevrolet corvette c8 r": "GTE",
    "ferrari 488 gte evo": "GTE",
    "porsche 911 rsr 19": "GTE",
}


def _model_car_class(normalized_name: str) -> Optional[str]:
    """Derive a class from a canonical model name alone, or None.

    Curated table first, then the class token carried in the name."""
    entry = _MODEL_CLASSES.get(normalized_name)
    if entry is not None:
        return entry
    tokens = set(normalized_name.split())
    for token in _MODEL_CLASS_TOKENS:
        if token in tokens:
            return token.upper()
    return None


def canonical_car(
    simulator_name: str,
    car_name: str,
    car_class_hint: Optional[str] = None,
) -> CarKey:
    """Map any sim/DB car string to a canonical (car_id, car_class) key.

    Class precedence: AC table class, then model-name class, then caller hint, then
    'unknown'; all labels are normalized through ``_normalize_car_class``.
    """
    hint = (
        car_class_hint.strip()
        if isinstance(car_class_hint, str) and car_class_hint.strip()
        else None
    )
    hint = _normalize_car_class(hint)
    if not isinstance(car_name, str) or not car_name.strip():
        return CarKey(car_id="unknown", car_class=hint or "unknown")
    name = car_name.strip()

    folder_to_display, display_index = _get_ac_car_indexes()
    display = (
        folder_to_display.get(name.lower())
        or folder_to_display.get(_normalize_name(name))
    )

    candidate = _normalize_name(display if display is not None else name)
    entry = display_index.get(candidate)
    if entry is not None:
        known_display, table_class = entry
        return CarKey(
            car_id=_normalize_name(known_display),
            car_class=_normalize_car_class(table_class) or hint or "unknown",
        )

    # Unmapped car: the normalized name is still a stable key; try the name's class.
    return CarKey(
        car_id=candidate or "unknown",
        car_class=_normalize_car_class(_model_car_class(candidate))
        or hint
        or "unknown",
    )


# LMU suffix markers ('Slick (S)'); checked after explicit words so words win.
_COMPOUND_SUFFIX = re.compile(r"\(\s*([smhiw])\s*\)")
_SUFFIX_CLASSES = {"s": "soft", "m": "medium", "h": "hard", "i": "inter", "w": "wet"}


def _classify_compound_string(raw: object) -> Optional[str]:
    """Classify one raw compound string; None when unclassifiable.

    Order: inter before wet, explicit words before the LMU suffix, suffix before the
    dry/slick catch-all.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip().lower()
    if not text:
        return None
    if "inter" in text:
        return "inter"
    if "wet" in text or "rain" in text:
        return "wet"
    if "soft" in text:
        return "soft"
    if "medium" in text:
        return "medium"
    if "hard" in text:
        return "hard"
    suffix = _COMPOUND_SUFFIX.search(text)
    if suffix is not None:
        return _SUFFIX_CLASSES[suffix.group(1)]
    if "dry" in text or "slick" in text:
        return "dry"
    return None


def _classify_wheel_map(wheel_map: Dict[object, object]) -> Optional[str]:
    """Majority vote over the fl/fr/rl/rr wheel-compound map; fronts win ties."""
    votes: List[Optional[str]] = [
        _classify_compound_string(wheel_map.get(position))
        for position in ("fl", "fr", "rl", "rr")
    ]
    present = [vote for vote in votes if vote is not None]
    if not present:
        return None
    counts = Counter(present)
    top = max(counts.values())
    tied = {compound for compound, count in counts.items() if count == top}
    if len(tied) == 1:
        return next(iter(tied))
    # votes is fl, fr, rl, rr in order, so the first tied vote is a front.
    for vote in votes:
        if vote in tied:
            return vote
    return None  # unreachable: tied is drawn from votes


def compound_class(
    simulator_name: str, compound_name: Optional[str]
) -> Optional[str]:
    """Map a compound string to 'soft'|'medium'|'hard'|'inter'|'wet'|'dry'|None.

    Accepts raw per-sim strings and the JSON-of-4-wheels map. None means the pooled
    model must not file this stint under any compound curve.
    """
    if compound_name is None:
        return None
    if isinstance(compound_name, dict):
        # Defensive courtesy: a caller holding the already-parsed wheel map.
        return _classify_wheel_map(compound_name)
    if not isinstance(compound_name, str):
        return None
    text = compound_name.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return _classify_wheel_map(parsed)
        # Malformed/truncated JSON falls through to substring salvage.
    return _classify_compound_string(text)
