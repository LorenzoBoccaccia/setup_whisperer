# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pooled tyre-degradation estimator: per-stint intercepts, global wear shape, track severity.

    lap_time(stint s, tyre age a) = B_s + k_track * g(a * L_km) + eps

``B_s`` is absorbed by per-stint demeaning, ``g`` is a monotone shape over
tyre-km, and ``k_track`` is a scalar severity. Both ``g`` and ``k`` are shrunk
toward priors by inverse-variance (empirical-Bayes) weights. Estimator-only and
database-free.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from coaching.frontier_fit import DEFAULT_SLOW_TRIM_MADS, MIN_LAPS_FOR_FIT
from coaching.strategy_config import DEFAULT_STRATEGY_PARAMETERS

logger = logging.getLogger(__name__)

# 95% two-sided normal quantile for the blended posterior interval.
_Z_95 = 1.959963984540054

# Numeric floor for effectively-zero denominators.
_EPS = 1e-12

# Floor on local severity variance before precision weighting.
_VARIANCE_FLOOR = 1e-12

# Floor on the cross-track prior variance so k_hat cannot freeze at the prior.
_MIN_PRIOR_VARIANCE = 1e-4

# A severity fit needs stint-to-stint contrast (one stint's intercept absorbs all).
MIN_STINTS_FOR_SEVERITY = 2

# The shape needs the same stint-to-stint contrast for its variance estimate.
MIN_STINTS_FOR_SHAPE_EVIDENCE = MIN_STINTS_FOR_SEVERITY

DEFAULT_SEVERITY_BOOTSTRAP = 200
DEFAULT_MIN_LAPS_PER_BIN = 6
# Cap on shape knots; more bins add wiggle, not information.
MAX_SHAPE_BINS = 12
# Below this many binned means the curve is just a noisier line.
MIN_SHAPE_BINS = 3

# Prior severity is 1.0 by construction (g is fitted over all tracks).
PRIOR_SEVERITY_MEAN = 1.0

# Cross-track prior variance fallback before >=3 tracks have local fits (~+/-50%).
DEFAULT_CROSS_TRACK_VARIANCE = 0.25

# Cold-start default shape rates: seconds of lap time per km of tyre distance.
DEFAULT_SHAPE_RATES_PER_KM: Dict[str, float] = {
    "soft": 0.020,
    "medium": 0.012,
    "hard": 0.008,
    "dry": 0.012,   # unknown/unsplit dry compound: assume medium-like
    "inter": 0.012,
    "wet": 0.015,
}

# Prior coefficient of variation around DEFAULT_SHAPE_RATES_PER_KM.
SHAPE_PRIOR_RATE_CV = 1.0

# Floor on the tail extrapolation rate, as a fraction of the class prior rate.
EXTRAPOLATION_MIN_RATE_FRACTION = 0.10


@dataclass(frozen=True)
class PooledLaps:
    """Fuel-corrected clean laps for one compound class, ordered oldest first.

    ``stint_ids`` are dense codes 0..stints-1 in order of first appearance.
    """
    compound_class: str
    tyre_km: np.ndarray          # tyre distance at lap start: age * L_km * wear multiplier
    corrected_times: np.ndarray  # lap time with the fuel-weight effect removed
    stint_ids: np.ndarray        # int codes, one per lap, 0..stints-1
    stints: int                  # number of distinct stints present

    @property
    def n_laps(self) -> int:
        return int(self.tyre_km.size)


@dataclass(frozen=True)
class GlobalShape:
    """Monotone piecewise-linear degradation shape ``g`` over tyre-km.

    ``knots_km`` strictly increasing, ``knots_delta`` nondecreasing; only
    differences and slopes are identified. Extrapolates with edge slopes; above
    the last knot the slope is floored at ``tail_rate_per_km`` so wear stays
    strictly rising (below the first knot is not floored).
    """
    knots_km: np.ndarray
    knots_delta: np.ndarray
    n_laps: int      # laps behind the fit (0 for defaults)
    n_stints: int    # stints behind the fit (0 for defaults)
    is_default: bool  # True for the hardcoded cold-start priors
    # Floor on the wear rate above the last knot; None = plain edge slope.
    tail_rate_per_km: Optional[float] = None
    # Share of the fitted shape from data vs class prior, in [0, 1].
    data_weight: float = 1.0

    def _tail_slope(self, slopes: np.ndarray) -> float:
        """Wear rate above the last knot: terminal slope floored so it never goes flat."""
        if self.tail_rate_per_km is None:
            return float(slopes[-1])
        return max(float(slopes[-1]), float(self.tail_rate_per_km))

    def g(self, km: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
        """Evaluate the shape. Scalar in -> float out, array in -> array out."""
        km_arr = np.atleast_1d(np.asarray(km, dtype=float))
        out = np.interp(km_arr, self.knots_km, self.knots_delta)
        # np.interp clamps to the edge VALUES; replace with edge-slope
        # extrapolation on both sides.
        slopes = np.diff(self.knots_delta) / np.diff(self.knots_km)
        below = km_arr < self.knots_km[0]
        above = km_arr > self.knots_km[-1]
        if below.any():
            out = np.where(
                below,
                self.knots_delta[0] + slopes[0] * (km_arr - self.knots_km[0]),
                out,
            )
        if above.any():
            out = np.where(
                above,
                self.knots_delta[-1]
                + self._tail_slope(slopes) * (km_arr - self.knots_km[-1]),
                out,
            )
        if np.ndim(km) == 0:
            return float(out[0])
        return out

    def slope_per_km_at(self, km: float) -> float:
        """Slope (s per tyre-km) of the segment containing ``km``, matching ``g``'s extrapolation."""
        slopes = np.diff(self.knots_delta) / np.diff(self.knots_km)
        if float(km) > self.knots_km[-1]:
            return self._tail_slope(slopes)
        idx = int(np.searchsorted(self.knots_km, float(km), side="right")) - 1
        idx = min(max(idx, 0), slopes.size - 1)
        return float(slopes[idx])


@dataclass(frozen=True)
class SeverityFit:
    """Local track-severity estimate: lap times move as ``k * g(tyre_km)``."""
    k: float          # severity multiplier point estimate
    variance: float   # cluster-bootstrap variance of k (v_t in the design)
    n_stints: int     # informative stints used (post-trim; zero-spread stints excluded)
    n_laps: int       # laps used (after outlier trim)


@dataclass(frozen=True)
class BlendedSeverity:
    """Posterior severity after inverse-variance blending with the prior."""
    k_hat: float
    variance: float
    ci_low: float        # normal-approximation 95% interval
    ci_high: float
    local_weight: float  # share of k_hat coming from local data, in [0, 1];
    # 0.0 = pure prior (no data), ->1.0 = local data dominates. The UX layer
    # voices this ("I'm still guessing" vs "I've seen enough here").


@dataclass(frozen=True)
class LinearizedSlope:
    """Effective linear seconds-per-lap degradation over one tyre-age window.

    Secant slope of the pooled curve over the stint's age window, for the linear
    LapTimeCurve machinery.
    """
    slope: float       # k_hat-based point slope, s/lap
    slope_low: float   # from ci_low — optimistic wear
    slope_high: float  # from ci_high — conservative wear (feeds coeff_a_high)
    from_default_shape: bool  # True when riding a cold-start prior shape
    local_weight: float       # carried through from BlendedSeverity
    # From GlobalShape.data_weight: a fitted shape can still shrink fully to prior.
    shape_data_weight: float = 1.0


def clean_pooled_laps(
    samples: Sequence[dict],
    *,
    compound_class: str,
    fuel_penalty_per_liter: float = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
    exclude_seeded: bool = False,
) -> PooledLaps:
    """Clean, fuel-corrected laps for one compound class from lap samples.

    Drops pit and invalid laps; corrects fuel as ``lap_time / (1 + w * mean_fuel)``;
    converts age to tyre-km (age * track_length_km * wear multiplier). Seeded rows
    (``exclude_seeded``) are censored best-per-age subsets with synthetic stints.
    """
    if fuel_penalty_per_liter < 0:
        raise ValueError(f"fuel_penalty_per_liter must be >= 0, got {fuel_penalty_per_liter}")

    rows: List[Tuple[Tuple[float, int], Tuple[object, object], float, float]] = []
    skipped_no_fuel = 0
    for fallback_order, sample in enumerate(samples):
        if sample.get("compound_class") != compound_class:
            continue
        if exclude_seeded and sample.get("provenance") == "seeded":
            continue
        if sample.get("start_in_pit") or sample.get("end_in_pit"):
            continue
        if not sample.get("is_valid", True):
            continue
        age = sample.get("tyre_age_laps")
        lap_time = sample.get("lap_time_seconds")
        length_m = sample.get("track_length_m")
        if age is None or age < 0:
            continue
        if lap_time is None or lap_time <= 0:
            continue
        if length_m is None or length_m <= 0:
            # Without a track length the tyre-km axis is undefined; the lap
            # cannot participate in pooling at all.
            continue
        fuel_start = sample.get("fuel_start_liters")
        fuel_end = sample.get("fuel_end_liters")
        if fuel_start is None or fuel_end is None or fuel_start < 0 or fuel_end < 0:
            skipped_no_fuel += 1
            continue
        mean_fuel = 0.5 * (float(fuel_start) + float(fuel_end))
        corrected = float(lap_time) / (1.0 + fuel_penalty_per_liter * mean_fuel)

        multiplier = sample.get("tire_multiplier")
        if multiplier is None:
            multiplier = 1.0
        tyre_km = float(age) * (float(length_m) / 1000.0) * float(multiplier)

        recorded_at = sample.get("recorded_at")
        order_key = (float(recorded_at) if recorded_at is not None else 0.0, fallback_order)
        stint_key = (sample.get("session_id"), sample.get("stint_index"))
        rows.append((order_key, stint_key, tyre_km, corrected))

    if skipped_no_fuel:
        logger.debug(
            "clean_pooled_laps skipped %d %s laps lacking fuel data",
            skipped_no_fuel, compound_class,
        )

    rows.sort(key=lambda row: row[0])
    stint_codes: Dict[Tuple[object, object], int] = {}
    ids = []
    for _, stint_key, _, _ in rows:
        if stint_key not in stint_codes:
            stint_codes[stint_key] = len(stint_codes)
        ids.append(stint_codes[stint_key])

    return PooledLaps(
        compound_class=compound_class,
        tyre_km=np.array([row[2] for row in rows], dtype=float),
        corrected_times=np.array([row[3] for row in rows], dtype=float),
        stint_ids=np.array(ids, dtype=int),
        stints=len(stint_codes),
    )


def _stint_demean(values: np.ndarray, stint_ids: np.ndarray) -> np.ndarray:
    """Subtract each stint's mean from its laps (closed-form per-stint intercept B_s)."""
    minlength = int(stint_ids.max()) + 1
    sums = np.bincount(stint_ids, weights=values, minlength=minlength)
    counts = np.bincount(stint_ids, minlength=minlength)
    means = sums / np.maximum(counts, 1)
    return values - means[stint_ids]


def _severity_slope(
    times: np.ndarray, gk: np.ndarray, stint_ids: np.ndarray
) -> Optional[float]:
    """Through-origin slope of demeaned times on demeaned g(tyre_km); None if no spread."""
    dt = _stint_demean(times, stint_ids)
    dg = _stint_demean(gk, stint_ids)
    denom = float((dg * dg).sum())
    if denom < _EPS:
        return None
    return float((dt * dg).sum() / denom)


def _slow_outlier_keep_mask(residuals: np.ndarray, slow_trim_mads: Optional[float]) -> np.ndarray:
    """One-sided MAD keep-mask over already-demeaned residuals; drops only slow outliers."""
    if slow_trim_mads is None:
        return np.ones(residuals.size, dtype=bool)
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median)))
    if mad <= 0.0:
        return np.ones(residuals.size, dtype=bool)
    threshold = median + slow_trim_mads * 1.4826 * mad
    return residuals <= threshold


_BACKFIT_MAX_SWEEPS = 100
_BACKFIT_TOL = 1e-10


def _backfit_bin_effects(
    times: np.ndarray, stint_ids: np.ndarray, bin_idx: np.ndarray, n_bins: int
) -> np.ndarray:
    """Bin effects of time = B_stint + gamma_bin by alternating projections.

    Joint two-way fit (avoids bias of bin means on demeaned times under uneven
    stint lengths). Returned level is arbitrary.
    """
    n_stints = int(stint_ids.max()) + 1
    stint_counts = np.maximum(np.bincount(stint_ids, minlength=n_stints), 1)
    bin_counts = np.maximum(np.bincount(bin_idx, minlength=n_bins), 1)
    b_s = np.bincount(stint_ids, weights=times, minlength=n_stints) / stint_counts
    gamma = np.zeros(n_bins, dtype=float)
    for _ in range(_BACKFIT_MAX_SWEEPS):
        resid = times - b_s[stint_ids]
        new_gamma = np.bincount(bin_idx, weights=resid, minlength=n_bins) / bin_counts
        b_s = (
            np.bincount(stint_ids, weights=times - new_gamma[bin_idx], minlength=n_stints)
            / stint_counts
        )
        delta = float(np.max(np.abs(new_gamma - gamma)))
        gamma = new_gamma
        if delta < _BACKFIT_TOL:
            break
    return gamma


def _pool_adjacent_violators(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted nondecreasing isotonic regression via pool-adjacent-violators (O(n))."""
    # Each block: [pooled value, total weight, number of source bins pooled].
    blocks: List[List[float]] = []
    for v, w in zip(values, weights):
        blocks.append([float(v), float(w), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            wt = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / wt, wt, c1 + c2])
    out: List[float] = []
    for v, _, count in blocks:
        out.extend([v] * int(count))
    return np.array(out, dtype=float)


def _linear_shape(rate_per_km: float, *, n_laps: int = 0, n_stints: int = 0,
                  is_default: bool = False, max_km: float = 1.0,
                  data_weight: float = 1.0,
                  tail_rate_per_km: Optional[float] = None) -> GlobalShape:
    """Straight-line shape with the given slope (edge-slope extrapolation)."""
    return GlobalShape(
        knots_km=np.array([0.0, max_km], dtype=float),
        knots_delta=np.array([0.0, rate_per_km * max_km], dtype=float),
        n_laps=n_laps,
        n_stints=n_stints,
        is_default=is_default,
        data_weight=data_weight,
        tail_rate_per_km=tail_rate_per_km,
    )


def _prior_rate_per_km(compound_class: str) -> float:
    """Cold-start wear rate for a compound class; unknown classes fall back to "dry"."""
    return DEFAULT_SHAPE_RATES_PER_KM.get(
        compound_class, DEFAULT_SHAPE_RATES_PER_KM["dry"]
    )


def _within_slope_variance(
    d_time: np.ndarray, d_km: np.ndarray, stint_ids: np.ndarray, *, beta: float
) -> Optional[float]:
    """Cluster-by-stint sampling variance of the within-stint wear slope (analytic).

    Uses a small-cluster correction, floors at the i.i.d. variance, and returns
    None when not estimable (no spread, too few clusters, no residual df).
    """
    denom = float((d_km * d_km).sum())
    if denom < _EPS:
        return None
    resid = d_time - beta * d_km
    minlength = int(stint_ids.max()) + 1
    present = np.unique(stint_ids)
    per_stint_den = np.bincount(
        stint_ids, weights=d_km * d_km, minlength=minlength
    )[present]
    # Only stints with within-stint tyre-km spread carry slope information;
    # a single-clean-lap stint contributes an exactly-zero score and would
    # otherwise inflate the cluster count without inflating the variance.
    informative = per_stint_den > _EPS
    clusters = int(informative.sum())
    if clusters < MIN_STINTS_FOR_SHAPE_EVIDENCE:
        return None
    df = int(d_km.size) - int(present.size) - 1  # n laps - one intercept per stint - the slope
    if df <= 0:
        return None
    score = np.bincount(
        stint_ids, weights=d_km * resid, minlength=minlength
    )[present][informative]
    cluster_var = (
        float((score * score).sum()) / (denom * denom) * clusters / (clusters - 1)
    )
    iid_var = float((resid * resid).sum()) / df / denom
    variance = max(cluster_var, iid_var)
    if not math.isfinite(variance):
        return None
    return variance


def _shape_data_weight(
    d_time: np.ndarray, d_km: np.ndarray, stint_ids: np.ndarray,
    *, beta: float, prior_rate: float,
) -> float:
    """Inverse-variance weight on the fitted shape vs the class prior line.

    Threshold-free: precision-weighted share of the fitted rate against a prior of
    width SHAPE_PRIOR_RATE_CV; returns 0.0 with no identifying variation.
    """
    variance = _within_slope_variance(d_time, d_km, stint_ids, beta=beta)
    if variance is None:
        return 0.0
    prior_variance = (SHAPE_PRIOR_RATE_CV * prior_rate) ** 2
    if prior_variance <= _EPS:
        return 1.0
    # Precision-weighted share, written to stay defined at variance == 0
    # (noiseless data -> the fit is taken whole).
    return float(prior_variance / (prior_variance + variance))


def _tail_rate_per_km(knot_km: np.ndarray, knot_delta: np.ndarray,
                      prior_rate: float) -> float:
    """Floor on the wear rate above the last knot: max of terminal slope, mean
    support rate, and a fraction of the class prior rate. Does not alter fitted knots."""
    span = float(knot_km[-1] - knot_km[0])
    mean_rate = float(knot_delta[-1] - knot_delta[0]) / span if span > _EPS else 0.0
    edge_rate = float(
        (knot_delta[-1] - knot_delta[-2]) / (knot_km[-1] - knot_km[-2])
    )
    return max(edge_rate, mean_rate, EXTRAPOLATION_MIN_RATE_FRACTION * prior_rate)


def _shrink_shape_to_prior(
    knot_km: np.ndarray, knot_delta: np.ndarray,
    *, prior_rate: float, data_weight: float,
) -> np.ndarray:
    """Blend fitted knot deltas toward the class prior line (levelled at first knot).

    Convex combination preserves monotonicity.
    """
    prior_delta = prior_rate * (knot_km - knot_km[0])
    return data_weight * (knot_delta - knot_delta[0]) + (1.0 - data_weight) * prior_delta


# Cold-start prior shapes: always available, superseded as the pool fills.
DEFAULT_SHAPES: Dict[str, GlobalShape] = {
    compound: _linear_shape(rate, is_default=True, data_weight=0.0)
    for compound, rate in DEFAULT_SHAPE_RATES_PER_KM.items()
}


def fit_global_shape(
    pooled: PooledLaps,
    *,
    min_laps_per_bin: int = DEFAULT_MIN_LAPS_PER_BIN,
) -> Optional[GlobalShape]:
    """Fit the global degradation shape g over tyre-km from pooled laps.

    Per-stint demean, MAD slow-lap trim on demeaned residuals, re-demean, two-way
    backfit with PAV monotonicity (linear fallback if too few bins), then shrink
    toward the class prior and floor the tail rate. Returns None without within-stint
    tyre-km spread; level is arbitrary (first knot normalised to 0).
    """
    n = pooled.n_laps
    if n < MIN_LAPS_FOR_FIT:
        return None
    km = pooled.tyre_km
    times = pooled.corrected_times
    stint_ids = pooled.stint_ids

    # Provisional within-stint line for trim residuals only.
    d_time = _stint_demean(times, stint_ids)
    d_km = _stint_demean(km, stint_ids)
    denom = float((d_km * d_km).sum())
    if denom < _EPS:
        return None  # no within-stint age spread anywhere: shape unidentifiable
    beta = float((d_time * d_km).sum() / denom)

    residuals = d_time - beta * d_km
    keep = _slow_outlier_keep_mask(residuals, DEFAULT_SLOW_TRIM_MADS)
    if not keep.all():
        if int(keep.sum()) >= MIN_LAPS_FOR_FIT:
            km = km[keep]
            times = times[keep]
            stint_ids = stint_ids[keep]
        # else: honouring the trim would thin below a fittable sample — skip it.

    # Re-demean after trimming: dropping laps shifts stint means.
    d_time = _stint_demean(times, stint_ids)
    d_km = _stint_demean(km, stint_ids)
    denom = float((d_km * d_km).sum())
    if denom < _EPS:
        return None
    beta = float((d_time * d_km).sum() / denom)
    n_kept = int(km.size)
    n_stints_kept = int(np.unique(stint_ids).size)

    # Evidence weight, measured before the shape exists.
    prior_rate = _prior_rate_per_km(pooled.compound_class)
    data_weight = _shape_data_weight(
        d_time, d_km, stint_ids, beta=beta, prior_rate=prior_rate
    )

    knots = None
    max_bins = min(MAX_SHAPE_BINS, n_kept // max(min_laps_per_bin, 1))
    for n_bins in range(max_bins, MIN_SHAPE_BINS - 1, -1):
        edges = np.unique(np.quantile(km, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size - 1 < MIN_SHAPE_BINS:
            continue  # heavy km ties collapsed the quantile edges
        idx = np.clip(np.searchsorted(edges, km, side="right") - 1, 0, edges.size - 2)
        counts = np.bincount(idx, minlength=edges.size - 1)
        if (counts < min_laps_per_bin).any():
            continue  # ties made a bin too thin; try coarser bins
        knot_km = np.bincount(idx, weights=km, minlength=counts.size) / counts
        # Joint two-way bin effects (not biased bin means of demeaned times).
        knot_val = _backfit_bin_effects(times, stint_ids, idx, counts.size)
        knot_val = _pool_adjacent_violators(knot_val, counts.astype(float))
        knots = (knot_km, knot_val)
        break

    if knots is None:
        # Linear fallback for thin data: clamp slope nonnegative, shrink to prior.
        max_km = float(km.max())
        if max_km <= _EPS:
            return None
        rate = data_weight * max(beta, 0.0) + (1.0 - data_weight) * prior_rate
        shape = _linear_shape(
            rate,
            n_laps=n_kept, n_stints=n_stints_kept, is_default=False,
            max_km=max_km, data_weight=data_weight,
            # A fully-evidenced but genuinely flat line (rate 0) would still
            # extrapolate flat; the same physics floor applies here.
            tail_rate_per_km=max(rate, EXTRAPOLATION_MIN_RATE_FRACTION * prior_rate),
        )
        logger.info(
            "Global shape (linear fallback) compound=%s slope=%.4f s/km "
            "(raw=%.4f data_weight=%.2f) n_laps=%d n_stints=%d",
            pooled.compound_class, rate, max(beta, 0.0), data_weight,
            n_kept, n_stints_kept,
        )
        return shape

    knot_km, knot_val = knots
    # Level the curve at the first knot, then shrink toward the class prior line.
    knot_val = _shrink_shape_to_prior(
        knot_km, knot_val, prior_rate=prior_rate, data_weight=data_weight
    )
    shape = GlobalShape(
        knots_km=knot_km,
        knots_delta=knot_val,
        n_laps=n_kept,
        n_stints=n_stints_kept,
        is_default=False,
        tail_rate_per_km=_tail_rate_per_km(knot_km, knot_val, prior_rate),
        data_weight=data_weight,
    )
    logger.info(
        "Global shape fit compound=%s knots=%d km=[%.2f..%.2f] delta_max=%.3fs "
        "tail=%.4f s/km data_weight=%.2f n_laps=%d n_stints=%d",
        pooled.compound_class, knot_km.size, knot_km[0], knot_km[-1],
        float(knot_val[-1]), shape.tail_rate_per_km, data_weight,
        n_kept, n_stints_kept,
    )
    return shape


def fit_track_severity(
    track_pooled: PooledLaps,
    shape: GlobalShape,
    *,
    n_bootstrap: int = DEFAULT_SEVERITY_BOOTSTRAP,
    seed: int = 0,
) -> Optional[SeverityFit]:
    """Fit this track's scalar severity k against a global shape.

    Demeaned times regressed on demeaned g(tyre_km) through the origin; variance
    from a cluster bootstrap over stints (resampling per-stint sufficient stats).
    Returns None when unidentifiable; never raises.
    """
    n = track_pooled.n_laps
    if n < MIN_LAPS_FOR_FIT or track_pooled.stints < MIN_STINTS_FOR_SEVERITY:
        return None
    times = track_pooled.corrected_times
    stint_ids = track_pooled.stint_ids
    gk = np.asarray(shape.g(track_pooled.tyre_km), dtype=float)

    # Provisional fit for trim residuals (demeaned — see _slow_outlier_keep_mask).
    k0 = _severity_slope(times, gk, stint_ids)
    if k0 is None:
        return None
    residuals = _stint_demean(times, stint_ids) - k0 * _stint_demean(gk, stint_ids)
    keep = _slow_outlier_keep_mask(residuals, DEFAULT_SLOW_TRIM_MADS)
    if not keep.all():
        kept_stints = int(np.unique(stint_ids[keep]).size)
        if int(keep.sum()) >= MIN_LAPS_FOR_FIT and kept_stints >= MIN_STINTS_FOR_SEVERITY:
            times = times[keep]
            gk = gk[keep]
            stint_ids = stint_ids[keep]
        # else: the trim would break identifiability — keep everything.

    k = _severity_slope(times, gk, stint_ids)
    if k is None:
        return None

    # Per-stint sufficient statistics on the post-trim, re-demeaned data.
    dt = _stint_demean(times, stint_ids)
    dg = _stint_demean(gk, stint_ids)
    minlength = int(stint_ids.max()) + 1
    per_stint_num = np.bincount(stint_ids, weights=dt * dg, minlength=minlength)
    per_stint_den = np.bincount(stint_ids, weights=dg * dg, minlength=minlength)
    present = np.unique(stint_ids)
    per_stint_num = per_stint_num[present]
    per_stint_den = per_stint_den[present]
    # Only stints with within-stint g spread carry slope information.
    informative = per_stint_den > _EPS
    per_stint_num = per_stint_num[informative]
    per_stint_den = per_stint_den[informative]
    n_stints = int(per_stint_den.size)
    if n_stints < MIN_STINTS_FOR_SEVERITY:
        return None

    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_bootstrap):
        draw = rng.integers(0, n_stints, size=n_stints)
        den = float(per_stint_den[draw].sum())
        if den < _EPS:
            continue  # resample happened to draw only zero-spread stints
        ks.append(float(per_stint_num[draw].sum()) / den)

    # Same validity bar as frontier_fit's bootstrap; None instead of raise.
    min_valid = max(20, n_bootstrap // 10)
    if len(ks) < min_valid:
        return None
    variance = float(np.var(np.array(ks, dtype=float), ddof=1))
    if not math.isfinite(variance):
        return None

    fit = SeverityFit(k=float(k), variance=variance, n_stints=n_stints, n_laps=int(stint_ids.size))
    logger.info(
        "Track severity fit compound=%s k=%.3f var=%.4f n_stints=%d n_laps=%d",
        track_pooled.compound_class, fit.k, fit.variance, fit.n_stints, fit.n_laps,
    )
    return fit


def blend_severity(
    local: Optional[SeverityFit],
    *,
    prior_mean: float = PRIOR_SEVERITY_MEAN,
    prior_variance: float,
) -> BlendedSeverity:
    """Inverse-variance (empirical-Bayes) blend of local severity with the cross-track prior.

    ``k_hat = (k_local/v_local + k_prior/v_prior) / (1/v_local + 1/v_prior)``; no
    local fit gives the prior (local_weight 0). CI is a normal approximation.
    """
    if prior_variance <= 0:
        raise ValueError(f"prior_variance must be > 0, got {prior_variance}")

    if local is None:
        k_hat = float(prior_mean)
        variance = float(prior_variance)
        local_weight = 0.0
    else:
        v_local = max(float(local.variance), _VARIANCE_FLOOR)
        precision_local = 1.0 / v_local
        precision_prior = 1.0 / float(prior_variance)
        variance = 1.0 / (precision_local + precision_prior)
        k_hat = (local.k * precision_local + prior_mean * precision_prior) * variance
        local_weight = precision_local / (precision_local + precision_prior)

    sd = math.sqrt(variance)
    return BlendedSeverity(
        k_hat=k_hat,
        variance=variance,
        ci_low=k_hat - _Z_95 * sd,
        ci_high=k_hat + _Z_95 * sd,
        local_weight=float(local_weight),
    )


def cross_track_prior_variance(
    severity_fits: Sequence[SeverityFit],
    *,
    default: float = DEFAULT_CROSS_TRACK_VARIANCE,
) -> float:
    """Prior variance for the blend: spread of fitted severities around PRIOR_SEVERITY_MEAN.

    ``var(k) + (mean(k) - 1)^2``; falls back to ``default`` with fewer than 3
    fitted tracks and is floored at ``_MIN_PRIOR_VARIANCE``.
    """
    if len(severity_fits) < 3:
        return float(default)
    ks = np.array([fit.k for fit in severity_fits], dtype=float)
    offset = float(np.mean(ks)) - PRIOR_SEVERITY_MEAN
    return max(float(np.var(ks, ddof=1)) + offset * offset, _MIN_PRIOR_VARIANCE)


def linearized_slope(
    shape: GlobalShape,
    blended: BlendedSeverity,
    *,
    track_length_m: float,
    age_window: Tuple[float, float],
) -> LinearizedSlope:
    """Collapse the pooled model to an effective linear seconds-per-lap slope over an age window.

    Uses the secant over the window (tangent if degenerate); slope_low/high scale
    by the posterior CI bounds. No clamping here.
    """
    if track_length_m <= 0:
        raise ValueError(f"track_length_m must be > 0, got {track_length_m}")
    l_km = float(track_length_m) / 1000.0
    age_lo, age_hi = float(age_window[0]), float(age_window[1])

    if age_hi <= age_lo:
        g_delta_per_lap = shape.slope_per_km_at(age_lo * l_km) * l_km
    else:
        g_delta_per_lap = (
            float(shape.g(age_hi * l_km)) - float(shape.g(age_lo * l_km))
        ) / (age_hi - age_lo)

    return LinearizedSlope(
        slope=blended.k_hat * g_delta_per_lap,
        slope_low=blended.ci_low * g_delta_per_lap,
        slope_high=blended.ci_high * g_delta_per_lap,
        from_default_shape=shape.is_default,
        local_weight=blended.local_weight,
        shape_data_weight=shape.data_weight,
    )
