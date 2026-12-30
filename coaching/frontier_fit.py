# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stochastic-frontier pace model for tyre-degradation estimation.

``lap_time(age) = [tau0 + k * age] + v + u`` where ``u >= 0`` is one-sided driver
loss (half-normal) and ``v`` is symmetric noise. Estimated by corrected OLS with
nonparametric bootstrap confidence intervals.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from coaching.strategy_config import DEFAULT_STRATEGY_PARAMETERS

logger = logging.getLogger(__name__)

# Half-normal moment coefficients for the driver-loss term u = |N(0, sigma_u^2)|.
# E[u] = sigma_u * _HN_MEAN, Var[u] = sigma_u^2 * _HN_VAR, mu3[u] = sigma_u^3 * _HN_SKEW_M3.
_HN_MEAN = math.sqrt(2.0 / math.pi)
_HN_VAR = 1.0 - 2.0 / math.pi
_HN_SKEW_M3 = math.sqrt(2.0 / math.pi) * (4.0 / math.pi - 1.0)

MIN_LAPS_FOR_FIT = 4
DEFAULT_BOOTSTRAP_SAMPLES = 500
DEFAULT_SLOW_TRIM_MADS = 4.0


@dataclass(frozen=True)
class CleanLaps:
    """Fuel-corrected clean laps for one compound, ordered oldest-to-newest."""
    compound: str
    tyre_ages: np.ndarray            # tyre age in laps, float
    fuel_corrected_times: np.ndarray  # lap time with fuel-weight effect removed
    recency_rank: np.ndarray          # 0 = oldest, n-1 = most recent


@dataclass(frozen=True)
class FrontierFit:
    """Stochastic-frontier estimate of the pace ceiling for one compound."""
    compound: str
    base_lap_time_seconds: float          # tau0: ceiling at tyre age 0
    degradation_per_lap_seconds: float    # k: ceiling slope vs tyre age
    base_ci: Tuple[float, float]          # bootstrap 95% CI on tau0
    degradation_ci: Tuple[float, float]   # bootstrap 95% CI on k
    driver_loss_sigma: float              # sigma_u: scale of one-sided driver loss
    noise_sigma: float                    # sigma_v: scale of symmetric noise
    n_laps: int                           # clean laps used (after slow-outlier trim)
    n_bootstrap: int                      # valid bootstrap resamples

    @property
    def base_ci_halfwidth(self) -> float:
        return 0.5 * (self.base_ci[1] - self.base_ci[0])

    @property
    def degradation_ci_halfwidth(self) -> float:
        return 0.5 * (self.degradation_ci[1] - self.degradation_ci[0])


def _mean_fuel_onboard(record: dict) -> Optional[float]:
    """Average fuel load over the lap from stored start/end frames; None if unusable."""
    start_frame = record.get("start_frame")
    end_frame = record.get("end_frame")
    if not isinstance(start_frame, dict) or not isinstance(end_frame, dict):
        return None
    start_fuel = start_frame.get("fuel_liters")
    end_fuel = end_frame.get("fuel_liters")
    if start_fuel is None or end_fuel is None:
        return None
    if start_fuel < 0 or end_fuel < 0:
        return None
    return 0.5 * (float(start_fuel) + float(end_fuel))


def extract_clean_laps(
    records: Sequence[dict],
    compound: str,
    *,
    fuel_penalty_per_liter: float = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
) -> CleanLaps:
    """Clean, fuel-corrected laps for one compound from lap boundary records.

    Drops pit and invalid laps; ``corrected = lap_time / (1 + w * mean_fuel_onboard)``.
    """
    if fuel_penalty_per_liter < 0:
        raise ValueError(f"fuel_penalty_per_liter must be >= 0, got {fuel_penalty_per_liter}")

    rows = []
    skipped_no_fuel = 0
    for fallback_order, record in enumerate(records):
        if record.get("tyre_compound") != compound:
            continue
        if record["start_in_pit"] or record["end_in_pit"]:
            continue
        if not record.get("is_valid", True):
            continue
        age = record.get("tyre_age_laps")
        lap_time = record.get("lap_time_seconds")
        if age is None or lap_time is None or lap_time <= 0:
            continue
        fuel_onboard = _mean_fuel_onboard(record)
        if fuel_onboard is None:
            skipped_no_fuel += 1
            continue
        corrected = lap_time / (1.0 + fuel_penalty_per_liter * fuel_onboard)
        order_key = record.get("id", fallback_order)
        rows.append((order_key, float(age), float(corrected)))

    if skipped_no_fuel:
        logger.debug(
            "extract_clean_laps skipped %d %s laps lacking fuel data",
            skipped_no_fuel, compound,
        )

    rows.sort(key=lambda row: row[0])
    ages = np.array([row[1] for row in rows], dtype=float)
    times = np.array([row[2] for row in rows], dtype=float)
    recency = np.arange(len(rows), dtype=float)
    return CleanLaps(compound=compound, tyre_ages=ages, fuel_corrected_times=times, recency_rank=recency)


def exponential_recency_weights(n_laps: int, *, half_life_laps: Optional[float]) -> np.ndarray:
    """Recency weights (latest lap 1.0, half-life decay); None gives uniform weights.

    Assumes laps are ordered oldest-to-newest.
    """
    if n_laps <= 0:
        raise ValueError(f"n_laps must be > 0, got {n_laps}")
    if half_life_laps is None:
        return np.ones(n_laps, dtype=float)
    if half_life_laps <= 0:
        raise ValueError(f"half_life_laps must be > 0, got {half_life_laps}")
    steps_back = (n_laps - 1) - np.arange(n_laps, dtype=float)
    return np.power(0.5, steps_back / half_life_laps)


def _weighted_line_fit(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Weighted least-squares line. Returns (intercept, slope, residuals)."""
    sw = w.sum()
    swx = (w * x).sum()
    swy = (w * y).sum()
    swxx = (w * x * x).sum()
    swxy = (w * x * y).sum()
    denom = sw * swxx - swx * swx
    if abs(denom) < 1e-12:
        raise ValueError("Degenerate tyre-age spread: cannot fit a degradation slope")
    slope = (sw * swxy - swx * swy) / denom
    intercept = (swy - slope * swx) / sw
    residuals = y - (intercept + slope * x)
    return float(intercept), float(slope), residuals


def _cols_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[float, float, float, float]:
    """Corrected OLS frontier fit returning (tau0, k, sigma_u, sigma_v).

    The OLS intercept is shifted down by E[u] recovered from residual skew; with no
    positive skew, sigma_u is 0 and the frontier collapses to the OLS line.
    """
    intercept, slope, residuals = _weighted_line_fit(x, y, w)
    wn = w / w.sum()
    m2 = float((wn * residuals ** 2).sum())
    m3 = float((wn * residuals ** 3).sum())

    sigma_u = (m3 / _HN_SKEW_M3) ** (1.0 / 3.0) if m3 > 0.0 else 0.0
    sigma_v_sq = m2 - sigma_u ** 2 * _HN_VAR
    sigma_v = math.sqrt(sigma_v_sq) if sigma_v_sq > 0.0 else 0.0
    tau0 = intercept - sigma_u * _HN_MEAN
    return tau0, slope, sigma_u, sigma_v


def _trim_slow_outliers(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, slow_trim_mads: Optional[float]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop laps far slower than the line (never fast ones); keeps >= MIN_LAPS_FOR_FIT."""
    if slow_trim_mads is None:
        return x, y, w
    _, _, residuals = _weighted_line_fit(x, y, w)
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median)))
    if mad <= 0.0:
        return x, y, w
    threshold = median + slow_trim_mads * 1.4826 * mad
    keep = residuals <= threshold
    if keep.all() or int(keep.sum()) < MIN_LAPS_FOR_FIT:
        return x, y, w
    return x[keep], y[keep], w[keep]


def _bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> Tuple[Tuple[float, float], Tuple[float, float], int]:
    """Percentile bootstrap 95% CIs for (tau0, k). Returns (base_ci, deg_ci, n_valid)."""
    n = x.size
    rng = np.random.default_rng(seed)
    taus = []
    slopes = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        xb = x[idx]
        if np.unique(xb).size < 2:
            continue
        try:
            tau0, slope, _, _ = _cols_fit(xb, y[idx], w[idx])
        except ValueError:
            continue
        taus.append(tau0)
        slopes.append(slope)

    min_valid = max(20, n_bootstrap // 10)
    if len(taus) < min_valid:
        raise ValueError(
            f"Bootstrap produced only {len(taus)} valid resamples (need {min_valid}); "
            "tyre-age spread is too degenerate for a confidence interval"
        )
    taus_arr = np.array(taus)
    slopes_arr = np.array(slopes)
    base_ci = (float(np.percentile(taus_arr, 2.5)), float(np.percentile(taus_arr, 97.5)))
    deg_ci = (float(np.percentile(slopes_arr, 2.5)), float(np.percentile(slopes_arr, 97.5)))
    return base_ci, deg_ci, len(taus)


def fit_frontier(
    clean: CleanLaps,
    *,
    weights: Optional[np.ndarray] = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    slow_trim_mads: Optional[float] = DEFAULT_SLOW_TRIM_MADS,
    seed: int = 0,
) -> FrontierFit:
    """Fit the pace ceiling (tau0, k) with bootstrap CIs; raises ValueError on thin data."""
    x = clean.tyre_ages
    y = clean.fuel_corrected_times
    n = x.size
    if n < MIN_LAPS_FOR_FIT:
        raise ValueError(f"Need >= {MIN_LAPS_FOR_FIT} clean laps to fit a frontier, got {n}")
    if np.unique(x).size < 2:
        raise ValueError("Need at least 2 distinct tyre ages to fit a degradation slope")

    if weights is None:
        weights = np.ones(n, dtype=float)
    if weights.shape != x.shape:
        raise ValueError(f"weights shape {weights.shape} does not match laps {x.shape}")
    if np.any(weights <= 0.0):
        raise ValueError("weights must all be > 0")

    x_fit, y_fit, w_fit = _trim_slow_outliers(x, y, weights, slow_trim_mads)
    tau0, k, sigma_u, sigma_v = _cols_fit(x_fit, y_fit, w_fit)
    base_ci, deg_ci, n_valid = _bootstrap_ci(
        x_fit, y_fit, w_fit, n_bootstrap=n_bootstrap, seed=seed
    )

    fit = FrontierFit(
        compound=clean.compound,
        base_lap_time_seconds=tau0,
        degradation_per_lap_seconds=k,
        base_ci=base_ci,
        degradation_ci=deg_ci,
        driver_loss_sigma=sigma_u,
        noise_sigma=sigma_v,
        n_laps=int(x_fit.size),
        n_bootstrap=n_valid,
    )
    logger.info(
        "Frontier fit compound=%s base=%.3fs (CI %.3f..%.3f) deg=%.4fs/lap "
        "(CI %.4f..%.4f) sigma_u=%.3f sigma_v=%.3f n_laps=%d",
        fit.compound,
        fit.base_lap_time_seconds,
        fit.base_ci[0],
        fit.base_ci[1],
        fit.degradation_per_lap_seconds,
        fit.degradation_ci[0],
        fit.degradation_ci[1],
        fit.driver_loss_sigma,
        fit.noise_sigma,
        fit.n_laps,
    )
    return fit


def fit_compound_frontier(
    records: Sequence[dict],
    compound: str,
    *,
    fuel_penalty_per_liter: float = DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
    half_life_laps: Optional[float] = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    slow_trim_mads: Optional[float] = DEFAULT_SLOW_TRIM_MADS,
    seed: int = 0,
) -> FrontierFit:
    """Convenience: extract clean laps, build recency weights, and fit in one call."""
    clean = extract_clean_laps(records, compound, fuel_penalty_per_liter=fuel_penalty_per_liter)
    weights = exponential_recency_weights(clean.tyre_ages.size, half_life_laps=half_life_laps)
    return fit_frontier(
        clean,
        weights=weights,
        n_bootstrap=n_bootstrap,
        slow_trim_mads=slow_trim_mads,
        seed=seed,
    )
