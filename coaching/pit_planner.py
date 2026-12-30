# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
import functools
import json
import logging
import math
import threading
from dataclasses import dataclass, replace
from enum import Enum
from typing import FrozenSet, Iterable, Optional, Dict, Any, List, Sequence, Tuple, Set

import numpy as np
logger = logging.getLogger(__name__)
from coaching.coach_base import ICoachBase
from coaching.strategy_config import (
    DEFAULT_STRATEGY_PARAMETERS,
    GRID_CONTINGENCY,
    IN_RACE_CONTINGENCY,
    NO_CONTINGENCY,
    SESSION_START_GRACE_SECONDS,
    SLICK_CLASSES,
    WET_CLASSES,
    FuelContingency,
    TyreChangeMode,
    admissible_compound_classes,
    calculate_pit_stop_time_with_mode
)
from coaching.session_briefing import (
    BOX_IN_TWO_LAPS,
    PitService,
    TyreEvidence,
    TyreOption,
    plan_practice_runs,
    plan_qualifying,
    render_box_call,
    render_conditions_change,
    render_no_race_data,
    render_practice_plan,
    render_qualifying_plan,
    render_unknown_degradation,
    render_unsized_qualifying_tyre,
    tyre_family,
)
from coaching.frontier_fit import (
    MIN_LAPS_FOR_FIT,
    CleanLaps,
    FrontierFit,
    exponential_recency_weights,
    extract_clean_laps,
    fit_frontier,
)
from coaching.canonical import canonical_car, canonical_track, compound_class
from coaching.degradation_pooling import (
    DEFAULT_CROSS_TRACK_VARIANCE,
    DEFAULT_SHAPES,
    MIN_STINTS_FOR_SEVERITY,
    BlendedSeverity,
    GlobalShape,
    LinearizedSlope,
    SeverityFit,
    blend_severity,
    clean_pooled_laps,
    cross_track_prior_variance,
    fit_global_shape,
    fit_track_severity,
    linearized_slope,
)
from coaching.fuel_rate_model import FuelRateModel, build_fuel_rate_model
from coaching.lift_model import brake_decel_from_model, coast_decel_from_model
from coaching.lift_plan import find_braking_zones, plan_lifts, render_lift_plan
from coaching.session_length import SessionLength, effective_session_total, resolve_session_length
from coaching.planner_phase import PlannerPhase, PlannerPhaseEvent, PlannerPhaseState
from coaching.setup_instruction import SetupInstruction, SetupInstructionEvent
from models.session import RaceType, SessionType, TelemetrySession
from models.track.segmented_lap import build_input_curve_model
from models.telemetry import PlayerTelemetry
from models.events import TyreChangeInfo
from models.track import SectorBenchmark, SegmentedTrack
from voice.voice_client import VoiceClient
from storage.database import DatabaseManager
from utils.background_worker import BackgroundMemo

LAP_TIME_CURVE_MIN_BUCKETS = 3
LAP_TIME_LINEAR_MIN_SLOPE = 0.005
# Only trim slow-lap outliers once a bucket has more than this many points, so a
# minimal fittable sample is never thinned below usefulness.
LAP_TIME_MIN_POINTS_FOR_OUTLIER_TRIM = 3
# Discard bucket points slower than this multiple of the compound's best lap
# (>10% off the pace) as traffic/mistake outliers that would distort the fit.
LAP_TIME_OUTLIER_FACTOR = 1.1
_INSUFFICIENT_BUCKET_LOG_KEYS: Set[Tuple[object, ...]] = set()


def wear_slope(fitted_slope: float) -> float:
    """The positive seconds-per-lap wear rate a planning consumer may be handed.

    Clamps fitted or blended slopes to ``LAP_TIME_LINEAR_MIN_SLOPE``; downstream
    consumers divide by the slope or build a monotone cumulative-loss ladder.
    """
    return max(float(fitted_slope), LAP_TIME_LINEAR_MIN_SLOPE)


def degradation_uncertainty_seconds(curve: LapTimeCurve, stint_laps: int) -> float:
    """Seconds of cumulative wear loss a stint of N laps cannot account for.

    Ages the tyre through 0..N-1, so the band between point estimate and upper
    bound integrates to ``band * N * (N - 1) / 2``. Returns 0 when the curve
    carries no confidence interval.
    """
    if stint_laps < 1:
        raise ValueError(f"Invalid stint_laps: {stint_laps}")
    if curve.coeff_a_high is None:
        return 0.0
    band = max(0.0, curve.coeff_a_high - curve.coeff_a)
    return band * stint_laps * (stint_laps - 1) / 2.0


def degradation_is_estimable(
    curve: LapTimeCurve, *, stint_laps: int, pit_stop_seconds: float
) -> bool:
    """Whether a stop count may be derived from this wear estimate.

    True when the uncertainty over the longest runnable stint is worth less
    than one pit stop.
    """
    if pit_stop_seconds <= 0:
        raise ValueError(f"Invalid pit_stop_seconds: {pit_stop_seconds}")
    return degradation_uncertainty_seconds(curve, stint_laps) < pit_stop_seconds


# --- Practice data-collection state machine ---

# Local-frontier practice-collection fit, used only for compounds the pooled
# model cannot classify (compound_class() returns None).
COLLECTION_RECENCY_HALF_LIFE_LAPS = 8.0
COLLECTION_BOOTSTRAP_SAMPLES = 200
COLLECTION_BASE_CI_HALFWIDTH_TARGET = 0.25         # seconds
COLLECTION_DEGRADATION_CI_HALFWIDTH_TARGET = 0.015  # seconds per lap

# A pit stop only affects strategy if the car was actually serviced. Entering the
# pit lane (or having the in-pit flag glitch during a spin near the pits) with no
# refuel and no tyre change is a transit, not a stop, and must not move strategy.
PIT_REFUEL_EPSILON_LITERS = 1.0    # fuel gained beyond frame noise confirms a refuel
PIT_TYRE_RESET_EPSILON_LAPS = 0.5  # tyre age dropping confirms new tyres were fitted

# Age horizon (laps) over which the pooled nonlinear wear curve is collapsed to
# the linear slope the strategy machinery consumes. Approximation of a full fuel
# stint; the observed max tyre age extends this window.
DEGRADATION_PROJECTION_HORIZON_LAPS = 30.0
# Share of blended severity that must come from local laps for practice
# guidance to consider this circuit's wear settled.
COLLECTION_LOCAL_WEIGHT_TARGET = 0.7
# Mid-race drift review: blended slope must move by more than this relative
# fraction and stay moved for CONFIRM_LAPS consecutive laps before a replan.
DEGRADATION_DRIFT_THRESHOLD = 0.25
DEGRADATION_DRIFT_CONFIRM_LAPS = 2
# A drift-triggered replan is adopted only when the next pit target moves by at
# least this many laps, or the stop count changes.
DEGRADATION_REPLAN_MIN_PIT_MOVE_LAPS = 2
# Mid-race guidance is instructions only: the drift path adopts plans silently
# and lets the box ladder deliver the change when it becomes an action.

# One dedup channel per message stream, so alternating streams do not re-speak
# each other's last message.
BRIEFING_CHANNEL_COLLECTION = "collection"
BRIEFING_CHANNEL_PRACTICE = "practice"
BRIEFING_CHANNEL_QUALIFYING = "qualifying"
# Dedicated channel: the race garage's no-data line must not consume the
# strategy_alerted latch that the real fuel-and-tyre call owns.
BRIEFING_CHANNEL_RACE_NODATA = "race_nodata"
# First element of the dedup key stored for a no-data briefing, so a placeholder
# can be superseded when data arrives.
BRIEFING_KEY_NODATA = "nodata"

# Longest tyre age (laps) a briefing ever asks the degradation model about.
BRIEFING_MAX_TYRE_AGE_LAPS = 60
# Spoken when a discipline's briefing has no lap history at all to work from.
BRIEFING_NO_DATA_MESSAGE = "Not enough data to choose a qualifying tyre yet. Run a few laps first."
BRIEFING_NO_PRACTICE_DATA_MESSAGE = (
    "No lap data here for these conditions yet. Any long run will start the model."
)


class CollectionState(str, Enum):
    """Where the planner is in gathering practice data for the current conditions."""
    INACTIVE = "inactive"      # not a practice session
    MONITORING = "monitoring"  # practice, no usable assessment yet (out-lap, mixed tyres)
    COLLECTING = "collecting"  # current compound + conditions still need data
    SATISFIED = "satisfied"    # current compound + conditions are confidently modelled


@dataclass(frozen=True)
class LapTimeCurve:
    compound: str
    raw_points: List[Tuple[float, float]]
    percentile_points: List[Tuple[float, float]]
    model: str
    coeff_a: float
    coeff_b: float
    # Upper confidence bound on the degradation slope; a confidence measure,
    # used only by degradation_uncertainty_seconds, never as a wear rate.
    # None when the fit carries no confidence interval.
    coeff_a_high: Optional[float] = None


@dataclass(frozen=True)
class TyrePerformanceEnvelope:
    compound: str
    best_lap_time_seconds: float
    age_at_good_performance: float
    age_at_risk_performance: float


@dataclass(frozen=True)
class StintConstraints:
    compound: str
    curve: LapTimeCurve
    fuel_per_lap: float
    max_laps: int


@dataclass(frozen=True)
class UnestimableDegradation:
    """Why no stop count was produced, and the measured fuel facts to quote."""
    compound: str
    fuel_per_lap_liters: float
    race_laps: int
    uncertainty_seconds: float
    pit_stop_seconds: float


@dataclass(frozen=True)
class StrategyForecast:
    """The optimiser's conclusion: a strategy, or the reason no stop count exists.

    Exactly one of ``strategy`` and ``unestimable`` is set. A bare None return
    from the optimiser still means no usable lap history at all.
    """
    strategy: Optional[RaceStrategy]
    envelopes: Dict[str, TyrePerformanceEnvelope]
    unestimable: Optional[UnestimableDegradation] = None

    def __post_init__(self) -> None:
        if (self.strategy is None) == (self.unestimable is None):
            raise ValueError(
                "StrategyForecast carries exactly one of strategy/unestimable"
            )


@dataclass()
class StintProjection:
    compound: str
    laps: int
    fuel_per_lap: float
    start_fuel_liters: float
    total_time_seconds: float
    avg_lap_time_seconds: float
    fuel_saving_factor: float = 0.0
    extra_fuel_saving_factor: float = 0.0
    lap_time_increase_factor: float = 0.0
    tyre_age_start_offset: float = 0.0  # Starting tyre age for this stint (0 for new tyres)
    tyre_change_mode: TyreChangeMode = TyreChangeMode.FULL_CHANGE
    is_tyre_change_stop: bool = True  # Whether this stint starts with a tyre change


@dataclass()
class RaceStrategy:
    total_time_seconds: float
    total_laps: int
    pit_stops: int
    stints: List[StintProjection]


def _apply_contingency_fuel(
    strategy: RaceStrategy,
    contingency: FuelContingency,
    fuel_capacity_liters: float,
) -> RaceStrategy:
    """Add the un-raced laps' fuel to the stints that actually burn it.

    Returns a new strategy: estimators share StintProjection instances from
    their projection cache, so mutating one would affect other candidates.
    """
    if not strategy.stints:
        raise ValueError("Cannot apply contingency fuel: strategy has no stints")
    if fuel_capacity_liters <= 0:
        raise ValueError(f"Invalid fuel_capacity_liters: {fuel_capacity_liters}")

    first_index = 0
    last_index = len(strategy.stints) - 1
    # Accumulated, not assigned: in a no-stop race the single stint is both the
    # first and the last, and owes the pair.
    owed_laps: Dict[int, float] = {}
    for index, laps in (
        (first_index, contingency.formation_laps),
        (last_index, contingency.return_to_box_laps),
    ):
        owed_laps[index] = owed_laps.get(index, 0.0) + laps

    stints = list(strategy.stints)
    for index, laps in owed_laps.items():
        if laps <= 0:
            continue
        stint = stints[index]
        extra = contingency.liters(stint.fuel_per_lap, laps, DEFAULT_STRATEGY_PARAMETERS)
        loaded = math.ceil(stint.start_fuel_liters + extra)
        if loaded > fuel_capacity_liters:
            # The tank cannot hold the racing laps AND their contingency. Say so
            # rather than quietly loading less than the plan assumes: a stint
            # this close to the limit is one the driver should be shortening.
            logger.warning(
                "Contingency fuel clamped by tank capacity: stint %d wants %dL "
                "(%.2fL racing + %.2fL contingency) but capacity is %.1fL",
                index,
                loaded,
                stint.start_fuel_liters,
                extra,
                fuel_capacity_liters,
            )
            loaded = math.floor(fuel_capacity_liters)
        stints[index] = replace(stint, start_fuel_liters=loaded)

    return replace(strategy, stints=stints)


def _has_immediate_stop(strategy: Optional[RaceStrategy]) -> bool:
    """True when the plan counts a stop that no stint boundary expresses.

    Immediate-stop plans (first_stint_laps == 0) count the stop in pit_stops
    but let stints[0] be the post-stop stint; consumers walking boundaries must
    special-case this.
    """
    return (
        strategy is not None
        and bool(strategy.stints)
        and strategy.pit_stops > len(strategy.stints) - 1
    )


def _log_context_from_records(records: List[dict]) -> Optional[Tuple[str, str, str, int, int]]:
    if not records:
        return None
    record = records[0]
    start_frame = record.get("start_frame")
    if not isinstance(start_frame, dict):
        return None
    simulator = record.get("simulator") or start_frame.get("simulator_name")
    track = record.get("track") or start_frame.get("track_name")
    car_name = record.get("car_name") or start_frame.get("car_name")
    wetness = start_frame.get("track_wetness_bucket")
    temperature = start_frame.get("track_temp_bucket")
    if not simulator or not track or not car_name:
        return None
    if wetness is None or temperature is None:
        return None
    return str(simulator), str(track), str(car_name), int(wetness), int(temperature)


def build_lap_time_curves_by_compound_age(
    records: List[dict],
    fast_percentile: float = 0.9,
    log_context: Optional[Tuple[str, str, str, int, int]] = None,
) -> Dict[str, LapTimeCurve]:
    """
    Build lap time curves using an exponential fit (log of lap times) on the
    fastest lap per tyre age bucket, with a linear fallback if the slope is
    non-positive.
    Compounds with insufficient bucket coverage are skipped; if none are fit,
    the function returns an empty dict.
    """
    if fast_percentile <= 0 or fast_percentile > 1.0:
        raise ValueError(f"fast_percentile must be in (0, 1], got {fast_percentile}")

    raw_points_by_compound: Dict[str, List[Tuple[float, float]]] = {}
    lap_times_by_compound_age: Dict[Tuple[str, float], List[float]] = {}

    for record in records:
        if record["start_in_pit"] or record["end_in_pit"]:
            continue
        compound = record.get("tyre_compound")
        if not compound:
            raise ValueError("Lap boundary record missing tyre_compound")
        tyre_age_laps = record.get("tyre_age_laps")
        if tyre_age_laps is None:
            raise ValueError("Lap boundary record missing tyre_age_laps")
        if tyre_age_laps < 0:
            raise ValueError(f"Invalid tyre_age_laps in lap boundary: {tyre_age_laps}")
        lap_time = record.get("lap_time_seconds")
        if lap_time is None or lap_time <= 0:
            raise ValueError("Lap boundary record missing lap_time_seconds")
        raw_points_by_compound.setdefault(compound, []).append((tyre_age_laps, lap_time))
        lap_times_by_compound_age.setdefault((compound, tyre_age_laps), []).append(lap_time)

    if not raw_points_by_compound:
        return {}

    curves: Dict[str, LapTimeCurve] = {}
    insufficient_compounds: List[Tuple[str, int]] = []

    for compound, raw_points in raw_points_by_compound.items():
        percentile_points: List[Tuple[float, float]] = []
        for (compound_key, age), lap_times in lap_times_by_compound_age.items():
            if compound_key != compound:
                continue
            percentile_points.append((age, min(lap_times)))

        if len(percentile_points) < LAP_TIME_CURVE_MIN_BUCKETS:
            insufficient_compounds.append((compound, len(percentile_points)))
            continue

        percentile_points.sort(key=lambda x: x[0])
        
        if len(percentile_points) > LAP_TIME_MIN_POINTS_FOR_OUTLIER_TRIM:
            best_time = min(point[1] for point in percentile_points)
            time_threshold = best_time * LAP_TIME_OUTLIER_FACTOR
            percentile_points = [point for point in percentile_points if point[1] <= time_threshold]
        
        ages = np.array([point[0] for point in percentile_points], dtype=float)
        times = np.array([point[1] for point in percentile_points], dtype=float)

        if np.any(times <= 0):
            raise ValueError(f"Invalid lap time values for curve fitting: {times}")
        log_times = np.log(times)
        if not np.all(np.isfinite(log_times)):
            raise ValueError(f"Invalid log lap times for curve fitting: {log_times}")
        exp_coeffs = np.polyfit(ages, log_times, 1)
        exp_a = float(exp_coeffs[0])
        exp_b = float(exp_coeffs[1])
        model = "exp"
        coeff_a = exp_a
        coeff_b = exp_b
        if not all(math.isfinite(coeff) for coeff in (exp_a, exp_b)) or exp_a <= 0:
            linear_coeffs = np.polyfit(ages, times, 1)
            linear_a = float(linear_coeffs[0])
            linear_b = float(linear_coeffs[1])
            if not all(math.isfinite(coeff) for coeff in (linear_a, linear_b)):
                raise ValueError(
                    "Invalid lap time curve fit coefficients: "
                    f"compound={compound} coeffs={linear_coeffs}"
                )
            if linear_a < LAP_TIME_LINEAR_MIN_SLOPE:
                avg_time = float(np.mean(times))
                max_age = float(np.max(ages))
                linear_a = LAP_TIME_LINEAR_MIN_SLOPE
                linear_b = avg_time - linear_a * (max_age / 2.0)
                logger.warning(
                    "Clamping linear lap time slope to minimum: "
                    "compound=%s slope=%.4f",
                    compound,
                    linear_a,
                )
            logger.warning(
                "Exponential curve slope non-positive; using linear fit: compound=%s slope=%.4f",
                compound,
                linear_a,
            )
            model = "linear"
            coeff_a = linear_a
            coeff_b = linear_b

        curves[compound] = LapTimeCurve(
            compound=compound,
            raw_points=raw_points,
            percentile_points=percentile_points,
            model=model,
            coeff_a=coeff_a,
            coeff_b=coeff_b,
        )
        logger.info(
            "Built lap time curve for compound=%s model=%s coeff_a=%.6f coeff_b=%.6f "
            "data_points=%d percentile_points=%d",
            compound,
            model,
            coeff_a,
            coeff_b,
            len(raw_points),
            len(percentile_points),
        )

    if insufficient_compounds:
        details = []
        for compound, points in sorted(insufficient_compounds):
            log_key = (*log_context, compound) if log_context is not None else (compound,)
            if log_key in _INSUFFICIENT_BUCKET_LOG_KEYS:
                continue
            _INSUFFICIENT_BUCKET_LOG_KEYS.add(log_key)
            details.append(f"{compound} ({points}/{LAP_TIME_CURVE_MIN_BUCKETS})")
        if details:
            logger.warning(
                "Skipping lap time curve fit due to insufficient buckets: %s",
                ", ".join(details),
            )
    if not curves and insufficient_compounds:
        return {}

    return curves


def _compounds_on_track(records: List[dict]) -> Set[str]:
    """Compounds observed on laps that neither start nor end in the pit lane."""
    return {
        record.get("tyre_compound")
        for record in records
        if record.get("tyre_compound") and not record["start_in_pit"] and not record["end_in_pit"]
    }


def _seed_canonicalize(row: dict) -> Optional[dict]:
    """race_stints row -> canonical lap_samples identity for the one-shot seed.

    Canonical keys are resolved here and passed to storage as a callback, since
    storage must not import the coaching layer. canonical_car is called without
    a class hint: race_stints has no class, so car_class must derive from the
    car name alone, matching stint_logger's live key.
    """
    simulator = row.get("simulator") or ""
    track_key = canonical_track(simulator, row.get("track") or "")
    car_key = canonical_car(simulator, row.get("car_name") or "")
    if car_key.car_id == "unknown" or track_key.circuit == "unknown":
        # Unresolvable identity (e.g. the LMU 'Unknown' car sentinel, or an
        # empty track string): pooling under a shared 'unknown' key would merge
        # unrelated cars/tracks into one fake entity - worse than skipping.
        return None
    return {
        "circuit": track_key.circuit,
        "layout": track_key.layout,
        "car_id": car_key.car_id,
        "car_class": car_key.car_class,
        "compound_class": compound_class(simulator, row.get("tyre_compound")),
    }


@dataclass(frozen=True)
class PooledAssessment:
    """How much the pooled degradation posterior knows about one compound here."""
    compound_class: str
    shape_is_default: bool  # True: no global pool fit yet, riding the cold-start prior
    local_weight: float     # share of the blended severity coming from THIS circuit, [0, 1]
    local_stints: int       # stints behind the local severity fit (or in the local pool)
    local_laps: int         # clean pooled laps at this circuit for this compound class
    global_laps: int        # clean pooled laps across all circuits for this class/bucket


@dataclass(frozen=True)
class _PooledModel:
    """Memoized per-compound-class pooled model: shape + blended severity."""
    shape: GlobalShape
    blended: BlendedSeverity
    local_fit: Optional[SeverityFit]
    local_laps: int
    local_stints: int
    global_laps: int


class PooledDegradationSource:
    """Serves blended pooled-degradation slopes for one session's track and car.

    Model per compound class: global wear shape (falling back to DEFAULT_SHAPES),
    local severity fit over this circuit's samples, blended with the cross-track
    prior. Wet is a separate pool; dry temperature buckets are pooled.

    Models are memoized per compound class on (circuit, car_class, compound_class,
    temp, wet, lap-sample generation). Fits run off-thread: a memo miss serves
    the previous model or the cold-start prior while a background thread per
    class computes the real model.
    """

    # Cross-track severity spread is estimated from the largest few other
    # circuits only; past ~8 the variance estimate is stable.
    MAX_PRIOR_REFERENCE_TRACKS = 8

    def __init__(self, db: DatabaseManager, session_info: TelemetrySession) -> None:
        self._db = db
        self._session_info = session_info
        simulator = getattr(session_info, "simulator_name", None)
        self._simulator = simulator
        self._track_key = canonical_track(simulator, getattr(session_info, "track_name", None))
        self._car_key = canonical_car(
            simulator,
            getattr(session_info, "player_car_name", None),
            getattr(session_info, "player_car_class", None),
        )
        length = getattr(session_info, "track_length_meters", None)
        # Without a real track length the tyre-km axis (and any per-lap slope)
        # is undefined; the source then declines to pool.
        self._track_length_m = (
            float(length)
            if isinstance(length, (int, float)) and math.isfinite(length) and length > 0
            else None
        )
        self._seed_attempted = False
        # Seeding runs on background fit threads, so the once-only guard needs
        # its own lock (never _refresh_lock, which the caller thread holds).
        self._seed_lock = threading.Lock()
        # Single-slot memo per compound class: {class: (key, model)}.
        self._models: Dict[str, Tuple[Tuple[Any, ...], _PooledModel]] = {}
        # Session-stable halves: keyed without the lap-sample generation, so
        # they recompute only on a session, car or weather change.
        self._shapes: Dict[Tuple[Any, ...], Tuple[GlobalShape, int]] = {}
        self._priors: Dict[Tuple[Any, ...], float] = {}
        # Stale-while-revalidate machinery: at most one background refresh
        # per compound class at a time (see _model_for).
        self._refresh_lock = threading.Lock()
        self._refresh_threads: Dict[str, threading.Thread] = {}

    def linearized_slope_for(
        self, compound: str, *, age_horizon_laps: float
    ) -> Optional[LinearizedSlope]:
        """Blended seconds-per-lap slope for one raw compound name, or None.

        None means the compound does not classify or the session has no usable
        track length.
        """
        cls = compound_class(self._simulator, compound)
        if cls is None:
            return None
        if self._track_length_m is None:
            return None
        model = self._model_for(cls)
        horizon = max(float(age_horizon_laps), 1.0)
        # tire_multiplier is not applied here: build_stint_constraints already
        # scales effective tyre age by it downstream.
        return linearized_slope(
            model.shape,
            model.blended,
            track_length_m=self._track_length_m,
            age_window=(0.0, horizon),
        )

    def prewarm(self, compound: Optional[str]) -> bool:
        """Start the background fit for this compound's class.

        Never blocks or touches the DB. Returns True when a real model is in
        hand, when the compound is unclassifiable, or when no fit thread is
        alive.
        """
        cls = compound_class(self._simulator, compound) if compound else None
        if cls is None or cls in self._models:
            return True
        self._maybe_refresh_async(cls)
        thread = self._refresh_threads.get(cls)
        return thread is None or not thread.is_alive()

    @property
    def refresh_in_flight(self) -> bool:
        """Whether any class refresh is still running."""
        with self._refresh_lock:
            return any(t.is_alive() for t in self._refresh_threads.values())

    def assess(self, compound: str) -> Optional[PooledAssessment]:
        """Posture of the pooled model for practice guidance (None: unclassifiable)."""
        cls = compound_class(self._simulator, compound)
        if cls is None:
            return None
        model = self._model_for(cls)
        return PooledAssessment(
            compound_class=cls,
            shape_is_default=model.shape.is_default,
            local_weight=model.blended.local_weight,
            local_stints=model.local_stints,
            local_laps=model.local_laps,
            global_laps=model.global_laps,
        )

    def _wet(self) -> bool:
        """Wet/dry split: wetness > 0 pools together, dry is exactly 0."""
        wetness = getattr(self._session_info, "track_wetness_bucket", 0)
        return isinstance(wetness, int) and wetness > 0

    def _temp_bucket(self) -> Any:
        return getattr(self._session_info, "track_temp_bucket", 0)

    def _ensure_seeded(self) -> None:
        """First-read auto-seed: backfill lap_samples from historical race_stints.

        Runs at most once per source, from the background fit thread only. Any
        failure leaves the pool empty and the default priors take over.
        """
        if self._seed_attempted:
            return
        with self._seed_lock:
            if self._seed_attempted:
                return
            try:
                if self._db.count_lap_samples() != 0:
                    return
                inserted = self._db.seed_lap_samples_from_race_stints(_seed_canonicalize)
                if isinstance(inserted, int) and inserted > 0:
                    logger.info("Seeded %d lap samples from historical race stints", inserted)
            except Exception:
                logger.warning("Lap-sample auto-seed failed; continuing without seed", exc_info=True)
            finally:
                self._seed_attempted = True

    @staticmethod
    def _read_samples(reader: Any, *args: Any) -> List[dict]:
        """Read a lap-sample list defensively; failures degrade to an empty pool."""
        try:
            rows = reader(*args)
        except Exception:
            logger.warning("Lap-sample read failed for args=%r", args, exc_info=True)
            return []
        return rows if isinstance(rows, list) else []

    def _model_key(self, cls: str) -> Tuple[Any, ...]:
        """O(1) freshness key for the per-class memo, evaluated on every ask.

        Uses db.lap_sample_generation rather than a row count, and reads the
        weather buckets live since they mutate in place on the session object.
        """
        try:
            generation = self._db.lap_sample_generation
        except Exception:
            # A db without the generation property pins one constant key so the
            # fit runs once instead of respawning per frame.
            generation = -1
        return (
            self._track_key.circuit,
            self._car_key.car_class,
            cls,
            self._temp_bucket(),
            self._wet(),
            generation,
        )

    def _model_for(self, cls: str) -> _PooledModel:
        cached = self._models.get(cls)
        if cached is not None and cached[0] == self._model_key(cls):
            return cached[1]
        # Memo miss: the caller is the connector thread, so never fit inline.
        # Serve the previous model (or the cold-start prior) and refresh off-thread.
        self._maybe_refresh_async(cls)
        if cached is not None:
            return cached[1]
        return self._cold_start_model(cls)

    @staticmethod
    def _cold_start_model(cls: str) -> _PooledModel:
        """The built-in prior, built without touching the database."""
        return _PooledModel(
            shape=DEFAULT_SHAPES[cls],
            blended=blend_severity(None, prior_variance=DEFAULT_CROSS_TRACK_VARIANCE),
            local_fit=None,
            local_laps=0,
            local_stints=0,
            global_laps=0,
        )

    def _maybe_refresh_async(self, cls: str) -> None:
        with self._refresh_lock:
            thread = self._refresh_threads.get(cls)
            if thread is not None and thread.is_alive():
                return  # a refresh is already running; its result will re-key
            thread = threading.Thread(
                target=self._refresh_model,
                args=(cls,),
                daemon=True,
                name=f"pooled-degradation-refresh-{cls}",
            )
            self._refresh_threads[cls] = thread
            thread.start()

    def _refresh_model(self, cls: str) -> None:
        try:
            # Seed before keying (seeding bumps the generation), and key before
            # fitting so laps stored during the fit still invalidate the model.
            self._ensure_seeded()
            key = self._model_key(cls)
            model = self._compute_model(cls)
        except Exception:
            logger.warning(
                "Pooled model refresh failed for %s; keeping previous model",
                cls, exc_info=True,
            )
            return
        # Atomic dict assignment; if laps landed during the refresh, the next
        # _model_for sees a stale key and kicks another refresh.
        self._models[cls] = (key, model)

    def _compute_model(self, cls: str) -> _PooledModel:
        temp = self._temp_bucket()
        wet = self._wet()
        circuit = self._track_key.circuit
        car_class = self._car_key.car_class

        shape, global_laps = self._global_shape(cls, car_class, temp, wet)

        # Local severity: all dry temp buckets pooled (the wet flag splits the
        # pool). Seeded rows are excluded since confidence claims use only
        # fully-recorded laps.
        local_samples = self._read_samples(
            self._db.get_track_lap_samples, circuit, car_class, wet
        )
        local_pooled = clean_pooled_laps(
            local_samples, compound_class=cls, exclude_seeded=True
        )
        local_fit = fit_track_severity(local_pooled, shape)

        blended = blend_severity(
            local_fit,
            prior_variance=self._prior_variance(cls, shape, car_class, temp, wet, circuit),
        )

        model = _PooledModel(
            shape=shape,
            blended=blended,
            local_fit=local_fit,
            local_laps=local_pooled.n_laps,
            local_stints=(
                local_fit.n_stints if local_fit is not None else local_pooled.stints
            ),
            global_laps=global_laps,
        )
        logger.info(
            "Pooled degradation model class=%s circuit=%s car_class=%s temp=%s wet=%s "
            "shape=%s k_hat=%.3f ci=%.3f..%.3f local_weight=%.2f "
            "local_laps=%d local_stints=%d global_laps=%d",
            cls, circuit, car_class, temp, wet,
            "default" if shape.is_default else f"fit({shape.n_laps} laps)",
            blended.k_hat, blended.ci_low, blended.ci_high, blended.local_weight,
            model.local_laps, model.local_stints, model.global_laps,
        )
        return model

    def _global_shape(
        self, cls: str, car_class: str, temp: Any, wet: bool
    ) -> Tuple[GlobalShape, int]:
        """The pooled wear shape, plus the lap count behind it.

        Pools every circuit, so memoized without the lap-sample generation.
        Seeded rows participate; a shape is not a confidence claim.
        """
        key = (cls, car_class, temp, wet)
        cached = self._shapes.get(key)
        if cached is not None:
            return cached
        global_samples = self._read_samples(
            self._db.get_global_lap_samples, cls, car_class, temp, wet
        )
        global_pooled = clean_pooled_laps(global_samples, compound_class=cls)
        shape = fit_global_shape(global_pooled)
        if shape is None:
            shape = DEFAULT_SHAPES[cls]
        result = (shape, global_pooled.n_laps)
        self._shapes[key] = result
        return result

    def _prior_variance(
        self, cls: str, shape: GlobalShape, car_class: str, temp: Any, wet: bool, circuit: str
    ) -> float:
        """Cross-track prior variance from severity fits at the largest other circuits.

        Seeded rows are excluded: the prior variance is a confidence quantity.
        Memoized without the generation since these circuits cannot change
        mid-session.
        """
        key = (cls, car_class, temp, wet, circuit)
        cached = self._priors.get(key)
        if cached is not None:
            return cached
        summaries = self._read_samples(
            self._db.get_lap_sample_track_summaries, car_class, wet
        )
        others = [
            summary for summary in summaries
            if isinstance(summary, dict) and summary.get("circuit") not in (None, circuit)
        ]
        others.sort(key=lambda summary: summary.get("n_laps", 0), reverse=True)
        fits: List[SeverityFit] = []
        for summary in others[: self.MAX_PRIOR_REFERENCE_TRACKS]:
            samples = self._read_samples(
                self._db.get_track_lap_samples, summary["circuit"], car_class, wet
            )
            fit = fit_track_severity(
                clean_pooled_laps(samples, compound_class=cls, exclude_seeded=True),
                shape,
            )
            if fit is not None:
                fits.append(fit)
        variance = cross_track_prior_variance(fits)
        self._priors[key] = variance
        return variance


def build_frontier_curves(
    records: List[dict],
    *,
    fuel_penalty_per_liter: float,
    log_context: Optional[Tuple[str, str, str, int, int]] = None,
    degradation_source: Optional[PooledDegradationSource] = None,
) -> Dict[str, LapTimeCurve]:
    """Build per-compound lap time curves from the stochastic-frontier pace model.

    Each curve is the fuel-corrected pace ceiling ``tau0 + k * age`` expressed
    as a linear LapTimeCurve; the fuel penalty downstream is applied once.
    """
    return assemble_frontier_curves(
        fit_local_frontiers(records, fuel_penalty_per_liter=fuel_penalty_per_liter),
        log_context=log_context,
        degradation_source=degradation_source,
    )


@dataclass(frozen=True)
class LocalFrontier:
    """One compound's clean laps, and its frontier fit when they can identify a slope."""
    clean: CleanLaps
    fit: Optional[FrontierFit]


def fit_local_frontiers(
    records: List[dict],
    *,
    fuel_penalty_per_liter: float,
    half_life_laps: Optional[float] = None,
    n_bootstrap: int = 300,
) -> Dict[str, LocalFrontier]:
    """The player's own pace evidence per compound: the expensive half of the curves.

    A pure function of the records; the bootstrapped fit_frontier is where the
    time goes, so it can run off the connector thread.
    """
    frontiers: Dict[str, LocalFrontier] = {}
    for compound in sorted(_compounds_on_track(records)):
        clean = extract_clean_laps(records, compound, fuel_penalty_per_liter=fuel_penalty_per_liter)
        n_clean = int(clean.tyre_ages.size)
        fit = None
        if n_clean >= MIN_LAPS_FOR_FIT and np.unique(clean.tyre_ages).size >= 2:
            try:
                fit = fit_frontier(
                    clean,
                    weights=exponential_recency_weights(n_clean, half_life_laps=half_life_laps),
                    n_bootstrap=n_bootstrap,
                )
            except ValueError:
                fit = None
        frontiers[compound] = LocalFrontier(clean=clean, fit=fit)
    return frontiers


def assemble_frontier_curves(
    local: Dict[str, LocalFrontier],
    *,
    log_context: Optional[Tuple[str, str, str, int, int]] = None,
    degradation_source: Optional[PooledDegradationSource] = None,
) -> Dict[str, LapTimeCurve]:
    """Turn fitted local frontiers into per-compound lap time curves.

    With ``degradation_source=None`` this is the local-only fit: compounds with
    too few clean laps to identify a slope are skipped. With a source, the
    degradation slope comes from the pooled posterior while base pace stays
    local (frontier fit, or best clean lap below the fit minimum).
    """
    curves: Dict[str, LapTimeCurve] = {}
    for compound, frontier in local.items():
        clean = frontier.clean
        fit = frontier.fit
        n_clean = int(clean.tyre_ages.size)

        pooled: Optional[LinearizedSlope] = None
        horizon = DEGRADATION_PROJECTION_HORIZON_LAPS
        if degradation_source is not None and n_clean >= 1:
            # The linearization window must span every age a stint projection
            # will evaluate: the observed ages, extended to a full fuel-stint
            # horizon for the projected part.
            horizon = max(float(clean.tyre_ages.max()), DEGRADATION_PROJECTION_HORIZON_LAPS)
            pooled = degradation_source.linearized_slope_for(
                compound, age_horizon_laps=horizon
            )

        if pooled is None:
            # Local-only path: no source, or the source cannot pool this compound.
            if fit is None:
                continue
            slope = wear_slope(fit.degradation_per_lap_seconds)
            # Upper CI bound for stint-length limiting only when the fit
            # establishes degradation (CI lower bound > 0); a CI straddling zero
            # leaves the stint fuel-limited.
            slope_high = max(slope, fit.degradation_ci[1]) if fit.degradation_ci[0] > 0 else None
            base = fit.base_lap_time_seconds
            ages = clean.tyre_ages
            min_age = float(ages.min())
            max_age = float(ages.max())
            endpoints = [
                (min_age, base + slope * min_age),
                (max_age, base + slope * max_age),
            ]
            logger.info(
                "Built frontier curve compound=%s base=%.3fs deg=%.4fs/lap (CI %.4f..%.4f, "
                "wear_slope=%s) slope_clamped=%s n_laps=%d base_ci=%.3f..%.3f",
                compound,
                base,
                slope,
                fit.degradation_ci[0],
                fit.degradation_ci[1],
                f"{slope_high:.4f}" if slope_high is not None else "unidentified",
                fit.degradation_per_lap_seconds < LAP_TIME_LINEAR_MIN_SLOPE,
                n_clean,
                fit.base_ci[0],
                fit.base_ci[1],
            )
        else:
            # Pooled path: degradation is the blended cross-track posterior,
            # base pace stays local.
            base = (
                fit.base_lap_time_seconds
                if fit is not None
                else float(np.min(clean.fuel_corrected_times))
            )
            slope = wear_slope(pooled.slope)
            slope_high = max(slope, pooled.slope_high)
            # percentile_points endpoints carry the age range downstream, so
            # span age 0 to the projection horizon.
            endpoints = [(0.0, base), (horizon, base + slope * horizon)]
            logger.info(
                "Built pooled-degradation curve compound=%s base=%.3fs (%s) "
                "slope=%.4fs/lap (low=%.4f high=%.4f) local_weight=%.2f "
                "default_shape=%s n_laps=%d horizon=%.0f",
                compound,
                base,
                "frontier" if fit is not None else "best-clean-lap",
                slope,
                pooled.slope_low,
                pooled.slope_high,
                pooled.local_weight,
                pooled.from_default_shape,
                n_clean,
                horizon,
            )

        curves[compound] = LapTimeCurve(
            compound=compound,
            raw_points=list(zip(clean.tyre_ages.tolist(), clean.fuel_corrected_times.tolist())),
            percentile_points=endpoints,
            model="linear",
            coeff_a=slope,
            coeff_b=base,
            coeff_a_high=slope_high,
        )

    if not curves and log_context is not None:
        logger.info("No frontier curves built for context=%s", log_context)
    return curves


def evaluate_lap_time_curve(curve: LapTimeCurve, tyre_age_laps: float) -> float:
    if tyre_age_laps < 0:
        raise ValueError(f"Invalid tyre_age_laps: {tyre_age_laps}")
    if curve.model == "exp":
        exponent = curve.coeff_a * tyre_age_laps + curve.coeff_b
        lap_time = math.exp(exponent)
    elif curve.model == "linear":
        lap_time = curve.coeff_a * tyre_age_laps + curve.coeff_b
    else:
        raise ValueError(f"Unknown lap time curve model: {curve.model}")
    if lap_time <= 0 or not math.isfinite(lap_time):
        raise ValueError(f"Invalid lap time curve evaluation: {lap_time}")
    logger.debug(
        "Evaluated lap time curve: compound=%s model=%s age=%.1f lap_time=%.3fs",
        curve.compound,
        curve.model,
        tyre_age_laps,
        lap_time,
    )
    return lap_time


def _solve_age_for_lap_time(
    curve: LapTimeCurve,
    target_time: float,
    min_age: float,
    max_age: float,
    *,
    allow_extrapolation: bool,
) -> float:
    if min_age < 0 or max_age <= min_age:
        raise ValueError(f"Invalid age range for curve solve: {min_age}..{max_age}")
    if target_time <= 0 or not math.isfinite(target_time):
        raise ValueError(f"Invalid target lap time: {target_time}")

    coeff_a = curve.coeff_a
    coeff_b = curve.coeff_b
    if not all(math.isfinite(coeff) for coeff in (coeff_a, coeff_b)):
        raise ValueError(
            "Lap time curve coefficients are not finite: "
            f"compound={curve.compound} coeffs={coeff_a},{coeff_b}"
        )
    if curve.model == "exp":
        if coeff_a <= 0:
            raise ValueError(
                "Lap time exponential curve slope is non-positive: "
                f"compound={curve.compound} coeff_a={coeff_a}"
            )
        solved_age = (math.log(target_time) - coeff_b) / coeff_a
    elif curve.model == "linear":
        if coeff_a <= 0:
            raise ValueError(
                "Lap time linear curve slope is non-positive: "
                f"compound={curve.compound} coeff_a={coeff_a}"
            )
        solved_age = (target_time - coeff_b) / coeff_a
    else:
        raise ValueError(f"Unknown lap time curve model: {curve.model}")

    if not math.isfinite(solved_age):
        raise ValueError(f"Invalid lap time curve solve age: {solved_age}")
    if solved_age < min_age:
        raise ValueError(
            "Lap time curve target age is below bounds: "
            f"compound={curve.compound} target={target_time:.3f} "
            f"range={min_age:.2f}..{max_age:.2f} age={solved_age:.2f}"
        )
    if not allow_extrapolation and solved_age > max_age:
        raise ValueError(
            "Lap time curve target age is above bounds: "
            f"compound={curve.compound} target={target_time:.3f} "
            f"range={min_age:.2f}..{max_age:.2f} age={solved_age:.2f}"
        )
    return solved_age


def _lap_boundary_recency(record: dict) -> Tuple[float, int]:
    """Ordering key for how recently a lap boundary record was written.

    Order by write timestamp, falling back to the row id for legacy rows that
    predate updated_at.
    """
    updated_at = record.get("updated_at")
    updated = float(updated_at) if isinstance(updated_at, (int, float)) else 0.0
    record_id = record.get("id")
    return (updated, record_id if isinstance(record_id, int) else -1)


def derive_fuel_capacity_liters(records: List[dict]) -> float:
    capacities: Set[float] = set()
    latest_capacity: Optional[float] = None
    latest_recency: Optional[Tuple[float, int]] = None
    for record in records:
        if record["start_in_pit"] or record["end_in_pit"]:
            continue
        start_frame = record.get("start_frame")
        end_frame = record.get("end_frame")
        if not isinstance(start_frame, dict) or not isinstance(end_frame, dict):
            raise TypeError("Lap boundary frames must be dict payloads")
        recency = _lap_boundary_recency(record)
        for frame in (start_frame, end_frame):
            capacity = frame.get("fuel_capacity_liters")
            if capacity is None:
                raise ValueError("Lap boundary frame missing fuel_capacity_liters")
            if capacity <= 0:
                raise ValueError(f"Invalid fuel_capacity_liters: {capacity}")
            capacities.add(float(capacity))
            if latest_recency is None or recency >= latest_recency:
                latest_capacity = float(capacity)
                latest_recency = recency
    if not capacities:
        raise ValueError("No fuel capacity data available for lap boundaries")
    if len(capacities) != 1:
        # Capacity can legitimately change across sessions (BoP updates, car
        # tweaks); trust the most recently recorded lap instead of failing.
        logger.warning(
            "Inconsistent fuel capacity values %s; using most recent %.2fL",
            sorted(capacities),
            latest_capacity,
        )
    return latest_capacity


def _find_age_for_performance(
    curve: LapTimeCurve,
    target_performance: float,
    min_age: float,
    max_age: float,
    *,
    allow_extrapolation: bool,
) -> float:
    """Find the tyre age at which performance degrades to target_performance."""
    if target_performance <= 0 or target_performance >= 1.0:
        raise ValueError(f"Invalid target performance: {target_performance}")
    if min_age < 0 or max_age <= min_age:
        raise ValueError(f"Invalid age range for curve search: {min_age}..{max_age}")

    base_time = evaluate_lap_time_curve(curve, min_age)
    max_time = evaluate_lap_time_curve(curve, max_age)
    # Performance degradation: 98% performance means lap times are 2% SLOWER (102% of base time)
    threshold_time = base_time / target_performance
    
    curve_degrades_enough = max_time >= threshold_time
    
    if curve.model == "exp" and curve_degrades_enough:
        return _solve_age_for_lap_time(
            curve,
            threshold_time,
            min_age,
            max_age,
            allow_extrapolation=allow_extrapolation,
        )
    else:
        return _solve_age_for_lap_time(
            curve,
            threshold_time,
            min_age,
            max_age,
            allow_extrapolation=True,
        )


def build_tyre_performance_envelopes(
    curves: Dict[str, LapTimeCurve],
) -> Dict[str, TyrePerformanceEnvelope]:
    if not curves:
        raise ValueError("Lap time curves are required to build tyre envelopes")

    envelopes: Dict[str, TyrePerformanceEnvelope] = {}
    for compound, curve in curves.items():
        ages = [age for age, _ in curve.percentile_points]
        if not ages:
            raise ValueError(f"Lap time curve missing age points for compound={compound}")
        min_age = min(ages)
        max_age = max(ages)
        best_lap_time = evaluate_lap_time_curve(curve, min_age)
        # Envelope uses the point estimate only; uncertainty is handled by
        # degradation_uncertainty_seconds.
        age_good = _find_age_for_performance(
            curve,
            DEFAULT_STRATEGY_PARAMETERS.TYRE_PERFORMANCE_TARGET_GOOD,
            min_age,
            max_age,
            allow_extrapolation=False,
        )
        age_risk = _find_age_for_performance(
            curve,
            DEFAULT_STRATEGY_PARAMETERS.TYRE_PERFORMANCE_TARGET_RISK,
            min_age,
            max_age,
            allow_extrapolation=False,
        )
        if age_risk < age_good:
            raise ValueError(
                "Tyre performance envelope out of order: "
                f"compound={compound} good={age_good:.2f} risk={age_risk:.2f}"
            )
        envelopes[compound] = TyrePerformanceEnvelope(
            compound=compound,
            best_lap_time_seconds=best_lap_time,
            age_at_good_performance=age_good,
            age_at_risk_performance=age_risk,
        )
        logger.info(
            "Built tyre performance envelope for compound=%s best_lap_time=%.3fs "
            "age_at_good=%.1f age_at_risk=%.1f",
            compound,
            best_lap_time,
            age_good,
            age_risk,
        )
    return envelopes


def build_stint_constraints(
    curves: Dict[str, LapTimeCurve],
    average_fuel_by_compound: Dict[str, float],
    envelopes: Dict[str, TyrePerformanceEnvelope],
    fuel_capacity_liters: float,
    fuel_saving_factor: float = 0.0,
    lap_time_increase_factor: float = 0.0,
    fuel_multiplier: float = 1.0,
    tire_multiplier: float = 1.0,
) -> Dict[str, StintConstraints]:
    if fuel_capacity_liters <= 0:
        raise ValueError(f"Invalid fuel_capacity_liters: {fuel_capacity_liters}")
    if not curves:
        raise ValueError("Lap time curves are required to build stint constraints")
    if not average_fuel_by_compound:
        raise ValueError("Fuel consumption data is required to build stint constraints")
    if not (0.0 <= fuel_saving_factor <= 0.10):
        raise ValueError(f"fuel_saving_factor must be 0.0-0.10, got {fuel_saving_factor}")
    if not (0.0 <= lap_time_increase_factor <= 0.01):
        raise ValueError(f"lap_time_increase_factor must be 0.0-0.01, got {lap_time_increase_factor}")

    constraints: Dict[str, StintConstraints] = {}
    for compound, curve in curves.items():
        fuel_per_lap = average_fuel_by_compound.get(compound)
        if fuel_per_lap is None:
            raise ValueError(f"Missing fuel consumption for compound={compound}")
        if fuel_per_lap <= 0:
            raise ValueError(f"Invalid fuel consumption for compound={compound}: {fuel_per_lap}")
        
        fuel_per_lap *= (1.0 - fuel_saving_factor) * fuel_multiplier
        
        envelope = envelopes.get(compound)
        if envelope is None:
            raise ValueError(f"Missing tyre envelope for compound={compound}")
        
        if tire_multiplier < 0.01:
             max_laps_by_wear = 999999 # Effectively infinite
        else:
             max_laps_by_wear = int(math.floor(envelope.age_at_good_performance / tire_multiplier))
        
        if fuel_per_lap < 0.0001:
            fuel_max_laps = 999999 # Effectively infinite
        else:
            fuel_max_laps = int(math.floor(fuel_capacity_liters / fuel_per_lap))
            
        if fuel_max_laps < 1:
            raise ValueError(
                "Fuel capacity cannot support a single lap: "
                f"compound={compound} fuel_capacity={fuel_capacity_liters:.2f} "
                f"fuel_per_lap={fuel_per_lap:.2f}"
            )
        max_laps = min(max_laps_by_wear, fuel_max_laps)
        if max_laps < 1:
            logger.warning(
                "Skipping compound unable to complete a single stint lap: "
                "compound=%s wear_limit=%d fuel_limit=%d tire_multiplier=%.2f",
                compound,
                max_laps_by_wear,
                fuel_max_laps,
                tire_multiplier,
            )
            continue
        constraints[compound] = StintConstraints(
            compound=compound,
            curve=curve,
            fuel_per_lap=fuel_per_lap,
            max_laps=max_laps,
        )
        logger.info(
            "Built stint constraints for compound=%s max_laps=%d "
            "wear_limit=%d (age_at_good/mult) fuel_limit=%d (fuel_capacity/fuel_per_lap)",
            compound,
            max_laps,
            max_laps_by_wear,
            fuel_max_laps,
        )
    if not constraints:
        raise ValueError(
            "No compound can support a single stint lap: "
            f"compounds={sorted(curves.keys())} tire_multiplier={tire_multiplier}"
        )
    return constraints


def _build_stint_projections(
    constraints: StintConstraints,
    fuel_penalty_per_liter: float,
    fuel_saving_factor: float = 0.0,
    lap_time_increase_factor: float = 0.0,
    tyre_age_start_offset: float = 0.0,
    tyre_change_mode: TyreChangeMode = TyreChangeMode.FULL_CHANGE,
    is_tyre_change_stop: bool = True,
    tire_multiplier: float = 1.0,
    ) -> Dict[int, StintProjection]:
    if fuel_penalty_per_liter < 0:
        raise ValueError(f"Invalid fuel_penalty_per_liter: {fuel_penalty_per_liter}")
    max_laps = constraints.max_laps
    
    base_lap_times = [
        evaluate_lap_time_curve(constraints.curve, float((age + tyre_age_start_offset) * tire_multiplier))
        for age in range(max_laps)
    ]
    projections: Dict[int, StintProjection] = {}
    for laps in range(1, max_laps + 1):
        start_fuel = constraints.fuel_per_lap * laps
        if start_fuel <= 0:
            raise ValueError(
                f"Invalid start fuel for stint: compound={constraints.compound} laps={laps}"
            )
        total_time = 0.0
        for lap_index in range(laps):
            fuel_on_lap = start_fuel - constraints.fuel_per_lap * lap_index
            lap_time = base_lap_times[lap_index]
            adjusted_lap_time = lap_time * (1.0 + fuel_penalty_per_liter * fuel_on_lap)
            adjusted_lap_time *= (1.0 + lap_time_increase_factor)
            total_time += adjusted_lap_time
        avg_lap_time = total_time / laps
        projections[laps] = StintProjection(
            compound=constraints.compound,
            laps=laps,
            fuel_per_lap=constraints.fuel_per_lap,
            start_fuel_liters=math.ceil(start_fuel),
            total_time_seconds=total_time,
            avg_lap_time_seconds=avg_lap_time,
            fuel_saving_factor=fuel_saving_factor,
            lap_time_increase_factor=lap_time_increase_factor,
            tyre_age_start_offset=tyre_age_start_offset,
            tyre_change_mode=tyre_change_mode,
            is_tyre_change_stop=is_tyre_change_stop,
        )
    logger.info(
        "Built stint projections for compound=%s max_laps=%d "
        "num_projections=%d fuel_per_lap=%.3fL "
        "fuel_saving_factor=%.3f lap_time_increase_factor=%.3f tire_mult=%.2f",
        constraints.compound,
        max_laps,
        len(projections),
        constraints.fuel_per_lap,
        fuel_saving_factor,
        lap_time_increase_factor,
        tire_multiplier,
    )
    return projections


def _build_custom_stint_projection(
    constraints: StintConstraints,
    laps: int,
    start_fuel_liters: float,
    fuel_penalty_per_liter: float,
    fuel_saving_factor: float = 0.0,
    lap_time_increase_factor: float = 0.0,
    tyre_age_start_offset: float = 0.0,
    tyre_change_mode: TyreChangeMode = TyreChangeMode.FULL_CHANGE,
    is_tyre_change_stop: bool = True,
    tire_multiplier: float = 1.0,
) -> StintProjection:
    if laps < 0:
        raise ValueError(f"Invalid laps for custom stint: {laps}")
    if start_fuel_liters <= 0:
        raise ValueError(f"Invalid start_fuel_liters for custom stint: {start_fuel_liters}")
    if fuel_penalty_per_liter < 0:
        raise ValueError(f"Invalid fuel_penalty_per_liter: {fuel_penalty_per_liter}")
    if laps > constraints.max_laps:
        raise ValueError(
            f"Custom stint laps exceed constraints: compound={constraints.compound} "
            f"laps={laps} max_laps={constraints.max_laps}"
        )

    # Zero-lap stints: player joining with insufficient fuel or entering pits.
    if laps == 0:
        return StintProjection(
            compound=constraints.compound,
            laps=0,
            fuel_per_lap=constraints.fuel_per_lap,
            start_fuel_liters=start_fuel_liters,
            total_time_seconds=0.0,
            avg_lap_time_seconds=0.0,
            fuel_saving_factor=fuel_saving_factor,
            lap_time_increase_factor=lap_time_increase_factor,
            tyre_age_start_offset=tyre_age_start_offset,
            tyre_change_mode=tyre_change_mode,
            is_tyre_change_stop=is_tyre_change_stop,
        )

    required_fuel = constraints.fuel_per_lap * laps
    if start_fuel_liters < required_fuel:
        raise ValueError(
            "Custom stint fuel insufficient for planned laps: "
            f"compound={constraints.compound} laps={laps} start_fuel={start_fuel_liters:.2f}L "
            f"required_fuel={required_fuel:.2f}L"
        )

    base_lap_times = [
        evaluate_lap_time_curve(constraints.curve, float((age + tyre_age_start_offset) * tire_multiplier))
        for age in range(laps)
    ]
    total_time = 0.0
    for lap_index in range(laps):
        fuel_on_lap = start_fuel_liters - constraints.fuel_per_lap * lap_index
        lap_time = base_lap_times[lap_index]
        adjusted_lap_time = lap_time * (1.0 + fuel_penalty_per_liter * fuel_on_lap)
        adjusted_lap_time *= (1.0 + lap_time_increase_factor)
        total_time += adjusted_lap_time
    avg_lap_time = total_time / laps

    return StintProjection(
        compound=constraints.compound,
        laps=laps,
        fuel_per_lap=constraints.fuel_per_lap,
        start_fuel_liters=start_fuel_liters,
        total_time_seconds=total_time,
        avg_lap_time_seconds=avg_lap_time,
        fuel_saving_factor=fuel_saving_factor,
        lap_time_increase_factor=lap_time_increase_factor,
        tyre_age_start_offset=tyre_age_start_offset,
        tyre_change_mode=tyre_change_mode,
        is_tyre_change_stop=is_tyre_change_stop,
    )


def _calculate_total_time_for_stints(stints: List[StintProjection]) -> float:
    pit_time_sum = 0.0
    for i in range(len(stints) - 1):
        next_stint = stints[i + 1]
        pit_time = calculate_pit_stop_time_with_mode(
            fuel_liters=next_stint.start_fuel_liters,
            tyre_change_mode=next_stint.tyre_change_mode,
            is_change_stop=next_stint.is_tyre_change_stop,
            params=DEFAULT_STRATEGY_PARAMETERS,
        )
        pit_time_sum += pit_time
    return sum(stint.total_time_seconds for stint in stints) + pit_time_sum


def _try_alternative_last_stint_tyre(
    strategy: RaceStrategy,
    stint_projections: Dict[str, Dict[int, StintProjection]],
    constraints: Dict[str, StintConstraints],
    tyre_change_mode: TyreChangeMode,
    tire_multiplier: float = 1.0,
) -> Optional[RaceStrategy]:
    """Try alternative compounds for the last stint; return a faster plan or None."""
    if not strategy.stints:
        return None

    last_stint = strategy.stints[-1]
    if last_stint.laps <= 1:
        return None

    if not last_stint.is_tyre_change_stop:
        return None

    last_stint_laps = last_stint.laps
    original_total_time = strategy.total_time_seconds

    best_strategy: Optional[RaceStrategy] = None

    for alt_compound, alt_projections in stint_projections.items():
        if alt_compound == last_stint.compound:
            continue  # Skip original tyre

        alt_constraint = constraints[alt_compound]

        if last_stint_laps > alt_constraint.max_laps:
            continue  # Alternative tyre can't do this many laps

        projection_with_offset = _build_stint_projections(
            alt_constraint,
            fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
            fuel_saving_factor=last_stint.fuel_saving_factor,
            lap_time_increase_factor=last_stint.lap_time_increase_factor,
            tyre_age_start_offset=0.0,  # New tyres for last stint
            tyre_change_mode=tyre_change_mode,
            is_tyre_change_stop=True,  # Last stint is a tyre change stop
            tire_multiplier=tire_multiplier,
        )
        
        if last_stint_laps not in projection_with_offset:
            raise ValueError(
                f"Projection not found for last stint: compound={alt_compound} "
                f"laps={last_stint_laps} max_laps={alt_constraint.max_laps}"
            )
        
        alt_last_stint = projection_with_offset[last_stint_laps]
        
        new_stints = list(strategy.stints[:-1]) + [alt_last_stint]
        
        pit_time_sum = 0.0
        for i in range(len(new_stints) - 1):
            next_stint = new_stints[i + 1]
            pit_time = calculate_pit_stop_time_with_mode(
                fuel_liters=next_stint.start_fuel_liters,
                tyre_change_mode=tyre_change_mode,
                is_change_stop=next_stint.is_tyre_change_stop,
                params=DEFAULT_STRATEGY_PARAMETERS
            )
            pit_time_sum += pit_time
        
        new_total_time = sum(s.total_time_seconds for s in new_stints) + pit_time_sum
        
        if new_total_time < original_total_time:
            best_strategy = RaceStrategy(
                total_time_seconds=new_total_time,
                total_laps=sum(s.laps for s in new_stints),
                pit_stops=len(new_stints) - 1,
                stints=new_stints,
            )
            original_total_time = new_total_time
    
    return best_strategy


def _next_stint_tyre_state(
    tyre_change_mode: TyreChangeMode,
    stint_index: int,
    cumulative_tyre_age: float,
) -> Tuple[bool, float, float]:
    """Tyre state for the stint at ``stint_index`` while building a strategy.

    Returns ``(is_change_stop, tyre_age_offset, cumulative_tyre_age)``; the
    accumulator resets to zero on a fresh-tyre stint.
    """
    if tyre_change_mode == TyreChangeMode.FULL_CHANGE:
        is_change_stop = True
    elif tyre_change_mode == TyreChangeMode.EVERY_OTHER_STOP:
        is_change_stop = (stint_index % 2 == 1)
    else:
        raise ValueError(f"Unknown tyre change mode: {tyre_change_mode}")
    if is_change_stop or stint_index == 0:
        cumulative_tyre_age = 0.0
    return is_change_stop, cumulative_tyre_age, cumulative_tyre_age


def _rebalance_stints(
    strategy: RaceStrategy,
    stint_projections: Dict[str, Dict[int, StintProjection]],
    constraints: Dict[str, StintConstraints],
    tyre_change_mode: TyreChangeMode,
    tire_multiplier: float = 1.0,
) -> Optional[RaceStrategy]:
    """Re-balance stints to similar lap counts, avoiding short last stints."""
    if not strategy.stints:
        return None
    
    last_stint = strategy.stints[-1]
    if last_stint.laps <= 1:
        return None
    
    num_stints = len(strategy.stints)
    total_laps = strategy.total_laps
    
    base_laps_per_stint = total_laps // num_stints
    remainder = total_laps % num_stints
    
    balanced_laps: List[int] = []
    for i in range(num_stints):
        if i < remainder:
            balanced_laps.append(base_laps_per_stint + 1)
        else:
            balanced_laps.append(base_laps_per_stint)
    
    original_compound = strategy.stints[0].compound
    constraint = constraints[original_compound]
    
    for stint_laps in balanced_laps:
        if stint_laps > constraint.max_laps:
            return None  # Can't balance within tyre/fuel constraints
    
    new_stints: List[StintProjection] = []
    cumulative_tyre_age = 0.0
    
    for stint_idx, stint_laps in enumerate(balanced_laps):
        is_change_stop, tyre_age_offset, cumulative_tyre_age = _next_stint_tyre_state(
            tyre_change_mode, stint_idx, cumulative_tyre_age
        )

        projection_with_offset = _build_stint_projections(
            constraint,
            fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
            fuel_saving_factor=strategy.stints[0].fuel_saving_factor,
            lap_time_increase_factor=strategy.stints[0].lap_time_increase_factor,
            tyre_age_start_offset=tyre_age_offset,
            tyre_change_mode=tyre_change_mode,
            is_tyre_change_stop=is_change_stop,
            tire_multiplier=tire_multiplier,
        )
        
        if stint_laps not in projection_with_offset:
            raise ValueError(
                f"Projection not found for balanced stint: compound={original_compound} "
                f"stint_idx={stint_idx} laps={stint_laps} max_laps={constraint.max_laps}"
            )
        stint = projection_with_offset[stint_laps]
        
        new_stints.append(stint)
        cumulative_tyre_age += stint.laps
    
    pit_time_sum = 0.0
    for i in range(len(new_stints) - 1):
        next_stint = new_stints[i + 1]
        pit_time = calculate_pit_stop_time_with_mode(
            fuel_liters=next_stint.start_fuel_liters,
            tyre_change_mode=tyre_change_mode,
            is_change_stop=next_stint.is_tyre_change_stop,
            params=DEFAULT_STRATEGY_PARAMETERS
        )
        pit_time_sum += pit_time
    
    total_time = sum(s.total_time_seconds for s in new_stints) + pit_time_sum
    
    return RaceStrategy(
        total_time_seconds=total_time,
        total_laps=sum(s.laps for s in new_stints),
        pit_stops=len(new_stints) - 1,
        stints=new_stints,
    )


def _optimize_last_stint(
    strategy: RaceStrategy,
    stint_projections: Dict[str, Dict[int, StintProjection]],
    constraints: Dict[str, StintConstraints],
    tyre_change_mode: TyreChangeMode,
    tire_multiplier: float = 1.0,
) -> RaceStrategy:
    """Optimize the last stint by trying alternative tyres, then re-balancing."""
    if not strategy.stints:
        return strategy

    last_stint = strategy.stints[-1]
    if last_stint.laps <= 1:
        return strategy

    improved_strategy = _try_alternative_last_stint_tyre(
        strategy,
        stint_projections,
        constraints,
        tyre_change_mode,
        tire_multiplier=tire_multiplier,
    )

    if improved_strategy is not None:
        logger.info(
            "Last stint optimization: found faster alternative tyre "
            "(original_compound=%s laps=%d new_compound=%s time_improvement=%.3fs)",
            last_stint.compound,
            last_stint.laps,
            improved_strategy.stints[-1].compound,
            strategy.total_time_seconds - improved_strategy.total_time_seconds,
        )
        return improved_strategy

    rebalanced_strategy = _rebalance_stints(
        strategy,
        stint_projections,
        constraints,
        tyre_change_mode,
        tire_multiplier=tire_multiplier,
    )

    if (
        rebalanced_strategy is not None
        and rebalanced_strategy.total_time_seconds <= strategy.total_time_seconds
    ):
        logger.info(
            "Last stint optimization: re-balanced stints "
            "(original_laps=%s rebalanced_laps=%s time_change=%.3fs)",
            [s.laps for s in strategy.stints],
            [s.laps for s in rebalanced_strategy.stints],
            strategy.total_time_seconds - rebalanced_strategy.total_time_seconds,
        )
        return rebalanced_strategy

    return strategy


def _estimate_strategy_lap_based(
    total_laps: int,
    stint_projections: Dict[str, Dict[int, StintProjection]],
    constraints: Dict[str, StintConstraints],
    fuel_penalty_per_liter: float,
    fuel_saving_factor: float,
    lap_time_increase_factor: float,
    tyre_change_mode: TyreChangeMode,
    tire_multiplier: float = 1.0,
) -> RaceStrategy:
    """Fast estimator for lap-based races using heuristic stint length selection."""
    candidates: List[Dict[str, Any]] = []
    projection_laps = total_laps + 1
    projection_cache: Dict[Tuple[str, float, bool], Dict[int, StintProjection]] = {}
    max_stints = min(5, projection_laps)  # Cap at 5 stints for performance
    for num_stints in range(1, max_stints + 1):
        for compound, projections in stint_projections.items():
            constraint = constraints[compound]
            max_stint_laps = constraint.max_laps
            
            target_stint_laps = min(max_stint_laps, (projection_laps + num_stints - 1) // num_stints)
            
            stints: List[StintProjection] = []
            laps_done = 0
            cumulative_tyre_age = 0.0
            
            while laps_done < total_laps:
                remaining_laps = total_laps - laps_done

                is_change_stop, tyre_age_offset, cumulative_tyre_age = _next_stint_tyre_state(
                    tyre_change_mode, len(stints), cumulative_tyre_age
                )

                # Memoised: the same (compound, offset, change-stop) tuple
                # recurs constantly across the candidate grid.
                cache_key = (compound, tyre_age_offset, is_change_stop)
                projection_with_offset = projection_cache.get(cache_key)
                if projection_with_offset is None:
                    projection_with_offset = _build_stint_projections(
                        constraint,
                        fuel_penalty_per_liter,
                        fuel_saving_factor=fuel_saving_factor,
                        lap_time_increase_factor=lap_time_increase_factor,
                        tyre_age_start_offset=tyre_age_offset,
                        tyre_change_mode=tyre_change_mode,
                        is_tyre_change_stop=is_change_stop,
                        tire_multiplier=tire_multiplier,
                    )
                    projection_cache[cache_key] = projection_with_offset

                stint_laps = min(target_stint_laps, remaining_laps)
                stint_laps = min(stint_laps, max_stint_laps)

                if stint_laps not in projection_with_offset:
                    raise ValueError(
                        f"Projection not found for lap-based stint: compound={compound} "
                        f"stint_laps={stint_laps} max_laps={constraint.max_laps}"
                    )

                stint = projection_with_offset[stint_laps]
                stints.append(stint)
                laps_done += stint_laps
                cumulative_tyre_age += stint_laps
            
            pit_time_sum = 0.0
            for i in range(len(stints) - 1):
                next_stint = stints[i + 1]
                pit_time = calculate_pit_stop_time_with_mode(
                    fuel_liters=next_stint.start_fuel_liters,
                    tyre_change_mode=tyre_change_mode,
                    is_change_stop=next_stint.is_tyre_change_stop,
                    params=DEFAULT_STRATEGY_PARAMETERS
                )
                pit_time_sum += pit_time
            
            total_time = sum(s.total_time_seconds for s in stints) + pit_time_sum
            
            base_strategy = RaceStrategy(
                total_time_seconds=total_time,
                total_laps=total_laps,
                pit_stops=len(stints) - 1,
                stints=stints,
            )
            
            optimized_strategy = _optimize_last_stint(
                base_strategy,
                stint_projections,
                constraints,
                tyre_change_mode,
                tire_multiplier=tire_multiplier,
            )

            candidates.append({
                "strategy": optimized_strategy,
                "total_time": optimized_strategy.total_time_seconds,
            })

    if not candidates:
        raise ValueError("No feasible strategy found with fast estimator")
    
    best_candidate = min(candidates, key=lambda c: c["total_time"])
    return best_candidate["strategy"]


def _estimate_strategy_time_based(
    total_time_seconds: float,
    stint_projections: Dict[str, Dict[int, StintProjection]],
    constraints: Dict[str, StintConstraints],
    fuel_penalty_per_liter: float,
    fuel_saving_factor: float,
    lap_time_increase_factor: float,
    tyre_change_mode: TyreChangeMode,
    tire_multiplier: float = 1.0,
) -> Optional[RaceStrategy]:
    """Fast estimator for time-based races: run the clock, count the laps.

    Stint length is the only free variable. A timed race ends when the first lap
    whose finish falls at or after the flag completes. Ranks by most laps, then
    own elapsed time including pit stops.
    """
    if not stint_projections:
        return None
    candidates: List[RaceStrategy] = []
    projection_cache: Dict[Tuple[str, float, bool], Dict[int, StintProjection]] = {}


    def _projections_for(
        compound: str,
        constraint: StintConstraints,
        stint_index: int,
        cumulative_tyre_age: float,
    ) -> Tuple[Dict[int, StintProjection], float]:
        """Projections for the stint about to be run, and the age it carries."""
        is_change_stop, tyre_age_offset, cumulative_tyre_age = _next_stint_tyre_state(
            tyre_change_mode, stint_index, cumulative_tyre_age
        )
        # Memoised: the same (compound, offset, change-stop) tuple recurs
        # constantly across the candidate grid.
        cache_key = (compound, tyre_age_offset, is_change_stop)
        projection_with_offset = projection_cache.get(cache_key)
        if projection_with_offset is None:
            projection_with_offset = _build_stint_projections(
                constraint,
                fuel_penalty_per_liter,
                fuel_saving_factor=fuel_saving_factor,
                lap_time_increase_factor=lap_time_increase_factor,
                tyre_age_start_offset=tyre_age_offset,
                tyre_change_mode=tyre_change_mode,
                is_tyre_change_stop=is_change_stop,
                tire_multiplier=tire_multiplier,
            )
            projection_cache[cache_key] = projection_with_offset
        return projection_with_offset, cumulative_tyre_age

    for compound in stint_projections:
        constraint = constraints[compound]
        for target_stint_laps in range(1, constraint.max_laps + 1):
            stints: List[StintProjection] = []
            laps_done = 0
            elapsed = 0.0
            cumulative_tyre_age = 0.0

            while True:
                projection_with_offset, cumulative_tyre_age = _projections_for(
                    compound, constraint, len(stints), cumulative_tyre_age
                )
                if stints:
                    # Charge the stop before the stint's laps, so a late stop
                    # is counted against the clock.
                    elapsed += calculate_pit_stop_time_with_mode(
                        fuel_liters=projection_with_offset[target_stint_laps].start_fuel_liters,
                        tyre_change_mode=tyre_change_mode,
                        is_change_stop=projection_with_offset[
                            target_stint_laps
                        ].is_tyre_change_stop,
                        params=DEFAULT_STRATEGY_PARAMETERS,
                    )
                final_laps = next(
                    (
                        laps
                        for laps in range(1, target_stint_laps + 1)
                        if elapsed + projection_with_offset[laps].total_time_seconds
                        >= total_time_seconds
                    ),
                    None,
                )
                stint = projection_with_offset[final_laps or target_stint_laps]
                stints.append(stint)
                elapsed += stint.total_time_seconds
                laps_done += stint.laps
                cumulative_tyre_age += stint.laps
                if final_laps is not None:
                    break

            total_time = elapsed

            base_strategy = RaceStrategy(
                total_time_seconds=total_time,
                total_laps=laps_done,
                pit_stops=len(stints) - 1,
                stints=stints,
            )
            
            optimized_strategy = _optimize_last_stint(
                base_strategy,
                stint_projections,
                constraints,
                tyre_change_mode,
                tire_multiplier=tire_multiplier,
            )

            candidates.append(optimized_strategy)

    return max(candidates, key=lambda s: (s.total_laps, -s.total_time_seconds))


def _race_laps_ahead(
    curve: LapTimeCurve,
    *,
    total_laps: int,
    total_time_seconds: Optional[float],
) -> int:
    """Laps still to run, off whichever half of the polymorphic length applies.

    A timed race carries no lap count, so the curve's own base pace converts
    it; a lap race already has one.
    """
    if total_time_seconds is None:
        return max(1, total_laps)
    return max(1, int(math.ceil(total_time_seconds / evaluate_lap_time_curve(curve, 0.0))))


def _drop_unestimable_compounds(
    constraints: Dict[str, StintConstraints],
    *,
    total_laps: int,
    total_time_seconds: Optional[float],
    tyre_change_mode: TyreChangeMode,
) -> Tuple[Dict[str, StintConstraints], Optional[UnestimableDegradation]]:
    """Keep only compounds whose wear is certain enough to plan stops from.

    The returned doubt is the closest-to-plannable rejected compound, whose
    fuel rate is quoted when no stint plan survives.
    """
    estimable: Dict[str, StintConstraints] = {}
    doubts: List[UnestimableDegradation] = []
    for compound, constraint in constraints.items():
        race_laps = _race_laps_ahead(
            constraint.curve,
            total_laps=total_laps,
            total_time_seconds=total_time_seconds,
        )
        # Measure doubt over the longest stint the race can contain, not the tank.
        stint_laps = max(1, min(constraint.max_laps, race_laps))
        pit_stop_seconds = calculate_pit_stop_time_with_mode(
            fuel_liters=constraint.fuel_per_lap * stint_laps,
            tyre_change_mode=tyre_change_mode,
            is_change_stop=True,
            params=DEFAULT_STRATEGY_PARAMETERS,
        )
        if degradation_is_estimable(
            constraint.curve,
            stint_laps=stint_laps,
            pit_stop_seconds=pit_stop_seconds,
        ):
            estimable[compound] = constraint
            continue
        doubt = UnestimableDegradation(
            compound=compound,
            fuel_per_lap_liters=constraint.fuel_per_lap,
            race_laps=race_laps,
            uncertainty_seconds=degradation_uncertainty_seconds(
                constraint.curve, stint_laps
            ),
            pit_stop_seconds=pit_stop_seconds,
        )
        doubts.append(doubt)
        logger.info(
            "Degradation unestimable for compound=%s over %d laps: "
            "doubt=%.1fs exceeds one stop=%.1fs (slope=%.4f high=%s)",
            compound,
            stint_laps,
            doubt.uncertainty_seconds,
            pit_stop_seconds,
            constraint.curve.coeff_a,
            f"{constraint.curve.coeff_a_high:.4f}"
            if constraint.curve.coeff_a_high is not None
            else "none",
        )
    closest = min(doubts, key=lambda d: d.uncertainty_seconds) if doubts else None
    return estimable, closest


def find_optimal_pit_strategy(
    records: List[dict],
    total_laps: int,
    fuel_capacity_liters: float,
    *,
    fuel_penalty_per_liter: float,
    fast_percentile: float = 0.9,
    fuel_saving_factor: float = 0.0,
    lap_time_increase_factor: float = 0.0,
    tyre_change_mode: TyreChangeMode = TyreChangeMode.FULL_CHANGE,
    total_time_seconds: Optional[float] = None,
    fuel_multiplier: float = 1.0,
    tire_multiplier: float = 1.0,
    log_context: Optional[Tuple[str, str, str, int, int]] = None,
    degradation_source: Optional[PooledDegradationSource] = None,
    contingency: FuelContingency = NO_CONTINGENCY,
) -> Optional[StrategyForecast]:
    if total_laps <= 0:
        raise ValueError(f"Invalid total_laps: {total_laps}")
    if fuel_capacity_liters <= 0:
        raise ValueError(f"Invalid fuel_capacity_liters: {fuel_capacity_liters}")
    if not (0.0 <= fuel_saving_factor <= 0.10):
        raise ValueError(f"fuel_saving_factor must be 0.0-0.10, got {fuel_saving_factor}")
    if not (0.0 <= lap_time_increase_factor <= 0.01):
        raise ValueError(f"lap_time_increase_factor must be 0.0-0.01, got {lap_time_increase_factor}")

    curves = build_frontier_curves(
        records,
        fuel_penalty_per_liter=fuel_penalty_per_liter,
        log_context=log_context or _log_context_from_records(records),
        degradation_source=degradation_source,
    )
    if not curves:
        return None
    avg_fuel = average_fuel_consumption_by_compound(records)
    if not avg_fuel:
        raise ValueError("Fuel consumption data is required for pit strategy planning")

    envelopes = build_tyre_performance_envelopes(curves)
    try:
        constraints = build_stint_constraints(
            curves, avg_fuel, envelopes, fuel_capacity_liters,
            fuel_saving_factor=fuel_saving_factor,
            lap_time_increase_factor=lap_time_increase_factor,
            fuel_multiplier=fuel_multiplier,
            tire_multiplier=tire_multiplier,
        )
    except ValueError:
        # No compound's wear limit reaches a single lap, so nothing is plannable.
        logger.warning(
            "No plannable stint from the current curves; skipping strategy",
            exc_info=True,
        )
        return None

    constraints, doubt = _drop_unestimable_compounds(
        constraints,
        total_laps=total_laps,
        total_time_seconds=total_time_seconds,
        tyre_change_mode=tyre_change_mode,
    )
    if not constraints:
        return StrategyForecast(
            strategy=None, envelopes=envelopes, unestimable=doubt
        )

    stint_projections: Dict[str, Dict[int, StintProjection]] = {}
    for compound, constraint in constraints.items():
        stint_projections[compound] = _build_stint_projections(
            constraint,
            fuel_penalty_per_liter,
            fuel_saving_factor=fuel_saving_factor,
            lap_time_increase_factor=lap_time_increase_factor,
            tyre_age_start_offset=0.0,
            tyre_change_mode=tyre_change_mode,
            is_tyre_change_stop=True,
            tire_multiplier=tire_multiplier,
        )

    logger.info(
        "Finding optimal pit strategy using fast estimator: total_laps=%d "
        "compounds=%s fuel_saving_factor=%.3f lap_time_increase_factor=%.3f "
        "tyre_change_mode=%s total_time_seconds=%s "
        "fuel_mult=%.2f tire_mult=%.2f",
        total_laps,
        sorted(constraints.keys()),
        fuel_saving_factor,
        lap_time_increase_factor,
        tyre_change_mode,
        total_time_seconds,
        fuel_multiplier,
        tire_multiplier,
    )
    
    if total_time_seconds is None:
        strategy = _estimate_strategy_lap_based(
            total_laps=total_laps,
            stint_projections=stint_projections,
            constraints=constraints,
            fuel_penalty_per_liter=fuel_penalty_per_liter,
            fuel_saving_factor=fuel_saving_factor,
            lap_time_increase_factor=lap_time_increase_factor,
            tyre_change_mode=tyre_change_mode,
            tire_multiplier=tire_multiplier,
        )
    else:
        strategy = _estimate_strategy_time_based(
            total_time_seconds=total_time_seconds,
            stint_projections=stint_projections,
            constraints=constraints,
            fuel_penalty_per_liter=fuel_penalty_per_liter,
            fuel_saving_factor=fuel_saving_factor,
            lap_time_increase_factor=lap_time_increase_factor,
            tyre_change_mode=tyre_change_mode,
            tire_multiplier=tire_multiplier,
        )

    if strategy is None:
        logger.warning(
            "No feasible pit strategy found: total_laps=%d total_time_seconds=%s compounds=%s",
            total_laps,
            total_time_seconds,
            sorted(constraints.keys()),
        )
        return None

    strategy = _apply_contingency_fuel(strategy, contingency, fuel_capacity_liters)

    logger.info(
        "Optimal pit strategy found: total_time=%.3fs total_laps=%d pit_stops=%d stints=%s",
        strategy.total_time_seconds,
        strategy.total_laps,
        strategy.pit_stops,
        [
            f"{s.compound}x{s.laps} (fuel={s.start_fuel_liters:.0f}L avg={s.avg_lap_time_seconds:.3f}s)"
            for s in strategy.stints
        ],
    )
    return StrategyForecast(strategy=strategy, envelopes=envelopes)


def find_all_strategy_candidates(
    records: List[dict],
    total_laps: int,
    fuel_capacity_liters: float,
    *,
    fuel_penalty_per_liter: float,
    fast_percentile: float = 0.9,
    total_time_seconds: Optional[float] = None,
    fuel_multiplier: float = 1.0,
    tire_multiplier: float = 1.0,
    fuel_profiles: Optional[List[Dict[str, Any]]] = None,
    log_context: Optional[Tuple[str, str, str, int, int]] = None,
    degradation_source: Optional[PooledDegradationSource] = None,
    contingency: FuelContingency = NO_CONTINGENCY,
) -> Optional[List[Dict[str, Any]]]:
    """Find all pit strategy candidates across fuel-saving levels and tyre-change modes.

    ``fuel_profiles`` may supply physics-derived lift-and-coast levels; when
    omitted, fixed guessed levels are used.
    """
    if fuel_profiles is None:
        fuel_profiles = [
            {"name": "balanced", "fuel_saving_factor": 0.0, "lap_time_increase_factor": 0.0},
            {"name": "mild", "fuel_saving_factor": 0.045, "lap_time_increase_factor": 0.003},
            {"name": "medium", "fuel_saving_factor": 0.075, "lap_time_increase_factor": 0.005},
        ]
    
    tyre_modes = [
        TyreChangeMode.FULL_CHANGE,
        TyreChangeMode.EVERY_OTHER_STOP,
    ]
    
    candidates: List[Dict[str, Any]] = []
    for fuel_profile in fuel_profiles:
        for tyre_mode in tyre_modes:
            try:
                strategy_result = find_optimal_pit_strategy(
                    records=records,
                    total_laps=total_laps,
                    fuel_capacity_liters=fuel_capacity_liters,
                    fuel_penalty_per_liter=fuel_penalty_per_liter,
                    fast_percentile=fast_percentile,
                    fuel_saving_factor=fuel_profile["fuel_saving_factor"],
                    lap_time_increase_factor=fuel_profile["lap_time_increase_factor"],
                    tyre_change_mode=tyre_mode,
                    total_time_seconds=total_time_seconds,
                    fuel_multiplier=fuel_multiplier,
                    tire_multiplier=tire_multiplier,
                    log_context=log_context,
                    degradation_source=degradation_source,
                    contingency=contingency,
                )
                if strategy_result is None or strategy_result.strategy is None:
                    continue
                strategy = strategy_result.strategy

                pit_time_sum = 0.0
                for i in range(len(strategy.stints) - 1):
                    next_stint = strategy.stints[i + 1]
                    pit_time = calculate_pit_stop_time_with_mode(
                        fuel_liters=next_stint.start_fuel_liters,
                        tyre_change_mode=tyre_mode,
                        is_change_stop=next_stint.is_tyre_change_stop,
                        params=DEFAULT_STRATEGY_PARAMETERS
                    )
                    pit_time_sum += pit_time
                
                lap_time_sum = sum(s.total_time_seconds for s in strategy.stints)
                
                candidates.append({
                    "strategy": strategy,
                    "fuel_profile": fuel_profile["name"],
                    "tyre_mode": tyre_mode,
                    "total_time": strategy.total_time_seconds,
                    "lap_time_sum": lap_time_sum,
                    "pit_time_sum": pit_time_sum,
                    "total_laps": strategy.total_laps,
                })
            except ValueError:
                logger.debug(
                    "Strategy candidate failed: fuel_profile=%s tyre_mode=%s",
                    fuel_profile["name"],
                    tyre_mode,
                    exc_info=True,
                )
                continue
    
    if not candidates:
        return None
    
    return candidates


def find_optimal_strategy_combined(
    records: List[dict],
    total_laps: int,
    fuel_capacity_liters: float,
    *,
    fuel_penalty_per_liter: float,
    fast_percentile: float = 0.9,
    total_time_seconds: Optional[float] = None,
    fuel_multiplier: float = 1.0,
    tire_multiplier: float = 1.0,
    fuel_profiles: Optional[List[Dict[str, Any]]] = None,
    log_context: Optional[Tuple[str, str, str, int, int]] = None,
    degradation_source: Optional[PooledDegradationSource] = None,
    contingency: FuelContingency = NO_CONTINGENCY,
) -> Optional[StrategyForecast]:

    curves = build_frontier_curves(
        records,
        fuel_penalty_per_liter=fuel_penalty_per_liter,
        log_context=log_context or _log_context_from_records(records),
        degradation_source=degradation_source,
    )
    if not curves:
        return None
    envelopes = build_tyre_performance_envelopes(curves)

    candidates = find_all_strategy_candidates(
        records=records,
        total_laps=total_laps,
        fuel_capacity_liters=fuel_capacity_liters,
        fuel_penalty_per_liter=fuel_penalty_per_liter,
        fast_percentile=fast_percentile,
        total_time_seconds=total_time_seconds,
        fuel_multiplier=fuel_multiplier,
        tire_multiplier=tire_multiplier,
        fuel_profiles=fuel_profiles,
        log_context=log_context,
        degradation_source=degradation_source,
        contingency=contingency,
    )

    if not candidates:
        return None

    if total_time_seconds is None:
        best_candidate = min(candidates, key=lambda c: c["total_time"])
        logger.info(
            "Lap-based race: selected best strategy fuel=%s tyre=%s total_time=%.3fs",
            best_candidate["fuel_profile"],
            best_candidate["tyre_mode"],
            best_candidate["total_time"]
        )
    else:
        best_candidate = None
        max_laps = -1
        best_lap_time_sum = float("inf")
        
        for candidate in candidates:
            available_driving_time = total_time_seconds - candidate["pit_time_sum"]
            avg_lap_time = candidate["lap_time_sum"] / candidate["total_laps"]
            if avg_lap_time <= 0: continue
            estimated_laps = available_driving_time / avg_lap_time
            
            if estimated_laps > max_laps or (
                abs(estimated_laps - max_laps) < 0.001 and
                candidate["lap_time_sum"] < best_lap_time_sum
            ):
                max_laps = estimated_laps
                best_lap_time_sum = candidate["lap_time_sum"]
                best_candidate = candidate
        
        if best_candidate is None:
            raise ValueError("No feasible strategy for time-based race")
        
        logger.info(
            "Time-based race: selected best strategy fuel=%s tyre=%s "
            "available_driving_time=%.1fs estimated_laps=%.1f",
            best_candidate["fuel_profile"],
            best_candidate["tyre_mode"],
            total_time_seconds - best_candidate["pit_time_sum"],
            max_laps
        )
    
    return StrategyForecast(strategy=best_candidate["strategy"], envelopes=envelopes)


def average_fuel_consumption_by_compound(records: List[dict]) -> Dict[str, float]:
    total_fuel_by_compound: Dict[str, float] = {}
    lap_count_by_compound: Dict[str, int] = {}

    for record in records:
        if record["start_in_pit"] or record["end_in_pit"]:
            continue
        compound = record.get("tyre_compound")
        if not compound:
            raise ValueError("Lap boundary record missing tyre_compound")
        fuel_used = record.get("fuel_used_liters")
        if fuel_used is None:
            raise ValueError("Lap boundary record missing fuel_used_liters")
        if fuel_used <= 0:
            raise ValueError(
                "Invalid fuel_used_liters in lap boundary: "
                f"{fuel_used} (session_id={record.get('session_id')}, "
                f"lap_number={record.get('lap_number')}, "
                f"compound={compound})"
            )
        total_fuel_by_compound[compound] = total_fuel_by_compound.get(compound, 0.0) + fuel_used
        lap_count_by_compound[compound] = lap_count_by_compound.get(compound, 0) + 1

    if not total_fuel_by_compound:
        return {}

    avg_fuel_by_compound = {
        compound: total_fuel_by_compound[compound] / lap_count_by_compound[compound]
        for compound in total_fuel_by_compound
    }
    for compound, avg_fuel in sorted(avg_fuel_by_compound.items()):
        logger.info(
            "Average fuel consumption: compound=%s avg_fuel=%.3fL/lap lap_count=%d",
            compound,
            avg_fuel,
            lap_count_by_compound[compound],
        )
    return avg_fuel_by_compound


def _positive_or_none(seconds: Optional[float]) -> Optional[float]:
    """A positive seconds budget, or None when there is nothing left to spend."""
    if seconds is None or seconds <= 0.0:
        return None
    return seconds


# (simulator, track, car, wetness bucket) key for the stored best lap.
FuelModelKey = Tuple[str, str, str, int]


@dataclass(frozen=True)
class FittedFuelModel:
    """A fuel-rate model and the lap time of the stored lap it was fitted from."""
    model: FuelRateModel
    lap_seconds: float


def fit_stored_fuel_rate_model(
    db: DatabaseManager, key: FuelModelKey
) -> Optional[FittedFuelModel]:
    """The fuel-rate model fitted from the player's stored best lap, or None.

    The stored best lap is at racing pace, so it spans the speeds consumers ask
    about. The fuel curve is track- and car-local and never pooled.
    """
    lap = db.load_best_player_lap(*key)
    if lap is None:
        return None
    model = build_fuel_rate_model(lap)
    if model is None:
        return None
    logger.info(
        "Fuel-rate model fitted from stored best lap: %s %s wet=%d lap=%.3fs "
        "fit_range=%.1f-%.1fm/s",
        key[2], key[1], key[3], lap.lap_time_seconds,
        model.fit_speed_min_ms, model.fit_speed_max_ms,
    )
    return FittedFuelModel(model=model, lap_seconds=lap.lap_time_seconds)


class PitPlanner(ICoachBase):
    """Optimal pit stop strategy and race/practice/qualifying voice guidance."""
    def __init__(self, voice: VoiceClient):
        self._voice = voice
        self.db = DatabaseManager.get_instance()
        # Fuel-model fits and briefing frontier fits are expensive; run them
        # off the connector thread.
        self._fuel_rate_fit: BackgroundMemo[FuelModelKey, Optional[FittedFuelModel]] = (
            BackgroundMemo(
                functools.partial(fit_stored_fuel_rate_model, self.db),
                name="fuel-rate-fit",
            )
        )
        self._briefing_frontiers: BackgroundMemo[List[dict], Dict[str, LocalFrontier]] = (
            BackgroundMemo(
                functools.partial(
                    fit_local_frontiers,
                    fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                ),
                name="briefing-frontier-fit",
            )
        )
        self.session_info: Optional[TelemetrySession] = None
        self.current_strategy: Optional[RaceStrategy] = None
        self._setup_instruction = SetupInstruction()
        self._last_pit_check_lap = -1
        self.fuel_saving_factor = 0.0
        self.lap_time_increase_factor = 0.0
        self._fuel_warning_2_percent_given: bool = False
        self._fuel_warning_6_percent_given: bool = False
        self._fuel_warning_10_percent_given: bool = False
        self._fuel_warning_15_percent_given: bool = False
        self._next_strategy_at_pit: Optional[RaceStrategy] = None
        # Fuel and tyre age captured at pit entry, used to confirm at pit exit that
        # the car was actually serviced before reacting to the stop (None: not in a
        # pit-lane visit).
        self._pit_entry_fuel: Optional[float] = None
        self._pit_entry_tyre_age: Optional[float] = None
        # Fuel-saving percentage last spoken to the driver, so a mid-race refresher
        # only fires when the target actually changes (None: nothing said yet).
        self._last_announced_saving_target: Optional[int] = None
        self._current_stint_start_lap: Optional[int] = None
        # Absolute lap number at which current_strategy's first stint starts.
        # Strategy stint lap counts are relative to this base, while
        # player.lap_number counts laps for the whole session.
        self._strategy_base_lap: int = 0
        # (lap_number, session_total) of the last initial-strategy attempt;
        # gates retries to once per lap (see on_player_telemetry_update).
        self._last_initial_strategy_attempt_key: Optional[Tuple[int, Any]] = None
        self.fuel_multiplier: float = 1.0
        self.tire_multiplier: float = 1.0
        # Pooled degradation source, rebuilt lazily when session identity changes.
        self._degradation_source_cache: Optional[PooledDegradationSource] = None
        self._degradation_source_key: Optional[Tuple[Any, Any, Any]] = None
        # Pooled slopes the adopted plan was built on, per compound, for drift review.
        self._strategy_slope_snapshot: Optional[Dict[str, float]] = None
        # Consecutive laps the blended slope has exceeded the drift threshold.
        self._degradation_drift_laps: int = 0
        self._reset_collection_state()

        logger.info("PitPlanner initialized.")

    @property
    def strategy_alerted(self) -> bool:
        """Whether the single-shot setup instruction can no longer be spoken."""
        return not self._setup_instruction.shot_is_available

    @property
    def _pending_initial_strategy(self) -> bool:
        """Whether the driver is still owed the setup instruction."""
        return self._setup_instruction.is_owed

    def _reset_collection_state(self) -> None:
        self._collection_state: CollectionState = CollectionState.INACTIVE
        # Last dedup key spoken per guidance channel; absent means never spoken.
        self._briefing_last_spoken: Dict[str, Tuple[Any, ...]] = {}
        self._planner_phase = PlannerPhaseState()
        # Inputs of the last briefing attempt: (stored-lap generation, pooled
        # model still fitting, local frontier fits landed).
        self._briefing_attempt_inputs: Optional[Tuple[int, bool, int]] = None
        self._conditions_call_key: Optional[Tuple[FrozenSet[str], Optional[str]]] = None
        self._collection_confident_compounds: Dict[Tuple[int, int], Set[str]] = {}
        self._fuel_rate_fit.clear()

    def close(self) -> None:
        """Release the fit threads. The planner computes nothing after this."""
        self._fuel_rate_fit.close()
        self._briefing_frontiers.close()

    @property
    def _fuel_rate_model(self) -> Optional[FuelRateModel]:
        """The fuel-rate model for this car and track, once its fit has landed."""
        fitted = self._fuel_rate_fit.get()
        return fitted.model if fitted is not None else None

    def _refresh_fuel_rate_model(self, completed_lap_seconds: Optional[float] = None) -> None:
        """Request the fuel-rate model fitted from the stored best lap for this car and track.

        Runs on a background worker. Refits when the weather bucket changes or
        the driver beats the fitted lap, or while no model exists yet.
        """
        if not self.session_info or not self.session_info.player_car_name:
            return
        self._fuel_rate_fit.request((
            self.session_info.simulator_name,
            self.session_info.track_name,
            self.session_info.player_car_name,
            self.session_info.track_wetness_bucket,
        ))
        if self._fuel_rate_fit.pending:
            return
        fitted = self._fuel_rate_fit.get()
        if fitted is None or (
            completed_lap_seconds is not None and completed_lap_seconds < fitted.lap_seconds
        ):
            self._fuel_rate_fit.refresh()

    def lift_recommendation(
        self,
        reference_segments: Sequence[Any],
        target_fuel_saved_liters: float,
    ) -> Optional[str]:
        """A spoken lift-and-coast plan to save the requested fuel at least time cost.

        Pure forward simulation over the reference lap's physics curves + the live
        fuel-rate model. Returns None when there is not enough data yet (no fuel
        model, no usable curves, or no braking zones).
        """
        fuel_rate_model = self._fuel_rate_model
        if fuel_rate_model is None or not reference_segments or target_fuel_saved_liters <= 0:
            return None
        try:
            curve_model = build_input_curve_model(list(reference_segments))
        except (ValueError, ZeroDivisionError):
            return None
        zones = find_braking_zones(reference_segments)
        if not zones:
            return None
        plan = plan_lifts(
            zones,
            coast_decel_from_model(curve_model),
            brake_decel_from_model(curve_model),
            fuel_rate_model,
            target_fuel_saved_liters,
        )
        if not plan.lifts:
            return None
        return render_lift_plan(plan)

    @staticmethod
    def _reference_segments(track_info: Optional[SegmentedTrack]) -> Optional[Sequence[Any]]:
        """The live reference lap's segments, or None before one has been built."""
        reference_lap = track_info.reference_lap if track_info is not None else None
        return getattr(reference_lap, "segments", None) or None

    def _derive_fuel_profiles(
        self,
        records: List[dict],
        track_info: Optional[SegmentedTrack],
    ) -> Optional[List[Dict[str, Any]]]:
        """Physics-derived lift-and-coast fuel-saving levels for the strategy search.

        Each level is a (fuel saved, time cost) pair from the lift simulator,
        kept within the strategy machinery's bounds. Returns None when the
        fuel model, reference lap, braking zones, or baselines are unavailable.
        """
        fuel_rate_model = self._fuel_rate_model
        if fuel_rate_model is None:
            return None
        reference_segments = self._reference_segments(track_info)
        if not reference_segments:
            return None
        try:
            curve_model = build_input_curve_model(list(reference_segments))
        except (ValueError, ZeroDivisionError):
            return None
        zones = find_braking_zones(reference_segments)
        if not zones:
            return None
        avg_fuel = average_fuel_consumption_by_compound(records)
        curves = build_frontier_curves(
            records,
            fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
            degradation_source=self._pooled_degradation_source(),
        )
        if not avg_fuel or not curves:
            return None
        baseline_fuel_per_lap = sum(avg_fuel.values()) / len(avg_fuel)
        baseline_lap_time = min(curve.coeff_b for curve in curves.values())
        if baseline_fuel_per_lap <= 0 or baseline_lap_time <= 0:
            return None

        coast = coast_decel_from_model(curve_model)
        brake = brake_decel_from_model(curve_model)
        profiles: List[Dict[str, Any]] = [
            {"name": "balanced", "fuel_saving_factor": 0.0, "lap_time_increase_factor": 0.0}
        ]
        for target_fraction in (0.025, 0.05, 0.075):
            plan = plan_lifts(
                zones, coast, brake, fuel_rate_model,
                target_fraction * baseline_fuel_per_lap,
            )
            if not plan.lifts:
                continue
            save_factor = plan.total_fuel_saved_liters / baseline_fuel_per_lap
            time_factor = plan.total_delta_time_s / baseline_lap_time
            if not (0.0 < save_factor <= 0.10) or time_factor > 0.01:
                continue
            profiles.append({
                "name": f"lift_{int(round(target_fraction * 100))}pct",
                "fuel_saving_factor": save_factor,
                "lap_time_increase_factor": time_factor,
            })
        if len(profiles) <= 1:
            return None  # only balanced derived -> let the caller use fixed levels
        logger.info("Derived %d physics-based fuel-saving profiles", len(profiles))
        return profiles

    def _fuel_save_prompt(
        self,
        target_fuel_saved_liters: float,
        fallback: str,
        track_info: Optional[SegmentedTrack],
    ) -> str:
        """A concrete lift plan for the needed saving, or a generic phrase if unavailable."""
        reference_segments = self._reference_segments(track_info)
        if reference_segments:
            recommendation = self.lift_recommendation(reference_segments, target_fuel_saved_liters)
            if recommendation:
                return recommendation
        return fallback

    @staticmethod
    def _current_player_compound(player: PlayerTelemetry) -> Optional[str]:
        """The compound on the car now, or None if unavailable or mixed across wheels."""
        compounds = getattr(player, "wheel_compounds", None)
        if not compounds:
            return None
        names = {wc.tyre_compound for wc in compounds if wc.tyre_compound}
        if len(names) != 1:
            return None
        return names.pop()

    def _fitted_compound(self) -> Optional[str]:
        """The compound physically on the car right now, or None when unknown.

        Reads session player_compound (written from the wheels), so it follows
        unscheduled stops. Mixed wheel compounds raise.
        """
        player_compound = self.session_info.player_compound
        if not player_compound:
            return None
        return self._extract_uniform_compound(player_compound)

    @staticmethod
    def _extract_uniform_compound(player_compound: str) -> str:
        if not player_compound:
            raise ValueError("player_compound is required for compound extraction")
        try:
            tyre_map = json.loads(player_compound)
        except json.JSONDecodeError as exc:
            raise ValueError("player_compound must be a JSON object") from exc
        if not isinstance(tyre_map, dict):
            raise ValueError("player_compound must be a JSON object")
        required_keys = ("fl", "fr", "rl", "rr")
        for key in required_keys:
            if key not in tyre_map:
                raise ValueError(f"player_compound missing '{key}' wheel compound")
            if not tyre_map[key]:
                raise ValueError(f"player_compound missing tyre_compound for '{key}' wheel")
        compounds = {tyre_map[key] for key in required_keys}
        if len(compounds) != 1:
            raise ValueError(f"player_compound has mixed wheel compounds: {sorted(compounds)}")
        return compounds.pop()

    def set_multipliers(self, fuel_multiplier: float, tire_multiplier: float) -> None:
        self.fuel_multiplier = max(0.0, fuel_multiplier)
        self.tire_multiplier = max(0.0, tire_multiplier)
        
        # Force recalculation of initial strategy
        self._last_initial_strategy_attempt_key = None

        # Re-announce the load instruction if the driver can still act on it.
        if self.session_info and (
            self._is_pre_session()
            or (self.session_info.status.is_running and self._driver_has_not_started())
        ):
            self._setup_instruction.apply(SetupInstructionEvent.RE_ARM)
            
        logger.info(f"PitPlanner multipliers updated: fuel={self.fuel_multiplier}, tire={self.tire_multiplier}")

    def request_initial_strategy(self, player: Optional[PlayerTelemetry]) -> Optional[RaceStrategy]:
        return self._calculate_initial_strategy(player=player)

    def on_session_change(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        
        self.session_info = session_info
        self.current_strategy = None
        # Re-arm on a new session and on re-entering any pre stage.
        if (
            session_info.status.is_pre
            or previous_session_info is None
            or session_info.session_id != previous_session_info.session_id
        ):
            self._setup_instruction.apply(SetupInstructionEvent.RE_ARM)
        self._last_pit_check_lap = -1
        self._reset_fuel_warnings()
        self._next_strategy_at_pit = None
        self._pit_entry_fuel = None
        self._pit_entry_tyre_age = None
        self._last_announced_saving_target = None
        self._current_stint_start_lap = None
        self._strategy_base_lap = 0
        self._last_initial_strategy_attempt_key = None
        self._degradation_source_cache = None
        self._degradation_source_key = None
        self._strategy_slope_snapshot = None
        self._degradation_drift_laps = 0
        self._reset_collection_state()
        self._enter_session_phase()
        self._refresh_fuel_rate_model()
        # Arm only for a live race.
        if (
            session_info
            and session_info.status.session_type == SessionType.RACE
            and not session_info.status.is_checkered
        ):
            self._setup_instruction.apply(SetupInstructionEvent.ARM)
        # Session change may be the only practice/qualifying event; also warms
        # the off-thread fits.
        self._update_pre_session_briefing()

    def _session_length(self) -> SessionLength:
        """This session's length in its own unit, or None fields if unknown yet."""
        if not self.session_info:
            raise RuntimeError("Pit planner missing session info while resolving race length")
        return resolve_session_length(
            race_type=self.session_info.race_type,
            session_total=self.session_info.session_total,
            overloaded_total=self.session_info.overloaded_session_total,
            session_progress=self.session_info.session_progress,
        )

    def _calculate_initial_strategy(self, player: Optional[PlayerTelemetry] = None) -> Optional[RaceStrategy]:
        # A full pit strategy is a race-only artifact.
        if not self.session_info or self.session_info.status.session_type != SessionType.RACE:
            return None
        self._setup_instruction.apply(SetupInstructionEvent.ARM)

        # A running session with no player frames cannot be judged; build the
        # plan but defer its announcement until a frame can judge the moment.
        can_judge_the_moment = player is not None or self._is_pre_session()
        at_session_start = self._at_session_start(player)

        # Filter weather before the empty guard: a wet grid with dry-only
        # history must not reach derive_fuel_capacity_liters with an empty list.
        records = self._conditions_filtered_records()
        if not records:
            self._announce_no_race_data(at_session_start=at_session_start)
            return None

        fuel_capacity = derive_fuel_capacity_liters(records)

        length = self._session_length()
        total_laps = length.total_laps
        time_remaining = length.remaining_seconds

        if not length.is_known:
            logger.warning(
                "Skipping pit strategy forecast: race length unavailable "
                "(session_total=%s session_progress=%s)",
                self.session_info.session_total,
                self.session_info.session_progress,
            )
            return None

        # Lap the strategy starts on: 0 at race start, the player's current
        # lap when joining a session already in progress.
        strategy_start_lap = (
            player.lap_number if not at_session_start and player is not None else 0
        )

        if strategy_start_lap > 0:
            # Mid-race (joined in progress or replanned): the plan must start
            # from the fuel and tyres actually on the car, not a fresh grid.
            strategy = self._build_strategy_with_current_fuel(
                records=records,
                total_laps=total_laps,
                time_remaining=time_remaining,
                fuel_capacity=fuel_capacity,
                player=player,
            )
        else:
            strategy_result = find_optimal_pit_strategy(
                records,
                total_laps if total_laps is not None else 1,
                fuel_capacity,
                fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                fuel_saving_factor=self.fuel_saving_factor,
                lap_time_increase_factor=self.lap_time_increase_factor,
                total_time_seconds=time_remaining,
                fuel_multiplier=self.fuel_multiplier,
                tire_multiplier=self.tire_multiplier,
                log_context=self._build_log_context(),
                degradation_source=self._pooled_degradation_source(),
                contingency=GRID_CONTINGENCY,
            )
            if strategy_result is None:
                return None
            if strategy_result.unestimable is not None:
                self._announce_unknown_degradation(
                    strategy_result.unestimable,
                    at_session_start=at_session_start,
                    can_judge_the_moment=can_judge_the_moment,
                )
                return None
            strategy = strategy_result.strategy

        if strategy is None:
            return None
        # Set anchors before publishing so current_strategy is never observable
        # with stale anchors if the announcement raises.
        self._strategy_base_lap = strategy_start_lap
        self._current_stint_start_lap = strategy_start_lap
        self.update_strategy(strategy)
        self._snapshot_strategy_slopes()
        if not self.strategy_alerted and can_judge_the_moment:
            self._announce_strategy(strategy, at_session_start=at_session_start)
            self._setup_instruction.apply(SetupInstructionEvent.SPOKEN)
        return strategy

    def _announce_strategy(self, strategy: RaceStrategy, *, at_session_start: bool) -> None:
        """Speak the plan only where it tells the player something to act on.

        At the start this is the fuel-and-tyre load; once under way it is only an
        upcoming stop or a changed fuel-saving target.
        """
        logger.info("Announcing strategy: %s", strategy)
        if not strategy.stints:
            raise ValueError("Cannot announce strategy: no stints available")
        if not self.session_info:
            raise RuntimeError("Pit planner missing session info while announcing strategy")

        if at_session_start:
            self._announce_grid_load(strategy)
        else:
            self._announce_in_progress_plan(strategy)

    def _announce_grid_load(self, strategy: RaceStrategy) -> None:
        """The grid setup instruction: fuel to load, starting tyre, and stop count."""
        first_stint = strategy.stints[0]
        announcement = (
            f"LOAD {math.ceil(first_stint.start_fuel_liters)} LITER OF FUEL "
            f"AND START WITH {first_stint.compound} TIRES"
        )
        if strategy.pit_stops > 0:
            plural = "" if strategy.pit_stops == 1 else "S"
            announcement += f", {strategy.pit_stops} STOP{plural} TOTAL"
        logger.info("Strategy announcement (pre-start): %s", announcement)
        self._voice.speak(announcement)

    def _announce_unknown_degradation(
        self,
        doubt: UnestimableDegradation,
        *,
        at_session_start: bool,
        can_judge_the_moment: bool,
    ) -> None:
        """Give the measured fuel load at the grid and refuse a stop count.

        Consumes the setup instruction: the load is final for the race. Grid
        only, since mid-race the fuel is already in the car.
        """
        if not at_session_start or not can_judge_the_moment:
            return
        if self.strategy_alerted:
            return
        fuel_liters = math.ceil(
            doubt.fuel_per_lap_liters * doubt.race_laps
            + GRID_CONTINGENCY.liters(
                doubt.fuel_per_lap_liters,
                GRID_CONTINGENCY.formation_laps + GRID_CONTINGENCY.return_to_box_laps,
                DEFAULT_STRATEGY_PARAMETERS,
            )
        )
        message = render_unknown_degradation(
            fuel_liters=fuel_liters,
            compound=doubt.compound,
            race_laps=doubt.race_laps,
        )
        logger.info(
            "Degradation unestimable; fuel-only grid call: %s "
            "(doubt=%.1fs stop=%.1fs fuel_per_lap=%.3fL)",
            message,
            doubt.uncertainty_seconds,
            doubt.pit_stop_seconds,
            doubt.fuel_per_lap_liters,
        )
        self._voice.speak(message)
        self._setup_instruction.apply(SetupInstructionEvent.SPOKEN)

    def _announce_no_race_data(self, *, at_session_start: bool) -> None:
        """Break grid silence when no stored lap survives the weather filter.

        Uses its own dedup channel and does not consume strategy_alerted.
        Silent unless the session length is known.
        """
        if not at_session_start:
            return
        if self.session_info.race_type is None or not self._session_length().is_known:
            return
        message = render_no_race_data(
            wetness_bucket=self.session_info.track_wetness_bucket,
            wetness_percent=self.session_info.track_wetness_percent,
        )
        # Include the message in the key: the named tyre family can change inside
        # bucket 0 as the raw wetness percent moves.
        self._announce_briefing(
            BRIEFING_CHANNEL_RACE_NODATA,
            (message,) + self._briefing_conditions(),
            message,
        )

    def _announce_in_progress_plan(self, strategy: RaceStrategy) -> None:
        """Mid-race guidance: only a required stop or a changed fuel-saving target."""
        if strategy.pit_stops >= 1:
            # The tank will not reach the flag: flag that a stop is still to come.
            # The fuel and tyres to take are delivered by the box/pit-entry calls as
            # the player nears the stop, so this stays a strategic heads-up.
            self._last_announced_saving_target = None
            stops = strategy.pit_stops
            message = f"Strategy needs {stops} more stop{'s' if stops != 1 else ''}."
            logger.info("Stop-plan heads-up: %s", message)
            self._voice.speak(message)
            return
        # No stop means the fuel already reaches the finish on the current tyres;
        # the only thing left worth a word is a fuel-saving target that changed.
        self._announce_saving_target_if_changed(strategy)

    def _announce_saving_target_if_changed(self, strategy: RaceStrategy) -> None:
        """Refresh the fuel-saving target only when it differs from the last one."""
        saving_factor = strategy.stints[0].fuel_saving_factor
        target_percent = round(saving_factor * 100) if saving_factor > 0 else 0
        if target_percent == self._last_announced_saving_target:
            return
        was_saving = bool(self._last_announced_saving_target)
        self._last_announced_saving_target = target_percent
        if target_percent > 0:
            message = f"Save about {target_percent} percent fuel to reach the finish."
        elif was_saving:
            message = "Fuel is fine now, you can run at full pace."
        else:
            return
        logger.info("Fuel-saving refresher: %s", message)
        self._voice.speak(message)

    def _at_session_start(self, player: Optional[PlayerTelemetry]) -> bool:
        """Whether a setup instruction is still something this driver can act on.

        True in the pre stage, or when the session is running, a player is
        present on lap 1, and the driver has not yet started. A lap-limited tie
        between a grid and a mid-race join on a sim with no pre stage resolves
        toward the grid.
        """
        if self._is_pre_session():
            return True
        if not self.session_info.status.is_running:
            return False
        if player is None:
            return False
        if player.lap_number > 1:
            return False
        return self._driver_has_not_started()

    def _driver_has_not_started(self) -> bool:
        """The half of _at_session_start that needs no player telemetry."""
        return self._planner_phase.in_garage and not self._session_already_under_way()

    def _session_already_under_way(self) -> bool:
        """Whether the session's own clock has moved materially past its start.

        Unknown counts as not under way. Reads race_type directly so an unset
        type never raises.
        """
        race_type = self.session_info.race_type
        progress = self.session_info.session_progress
        if race_type is None or progress is None:
            return False
        if race_type is RaceType.LAP:
            return progress > 1
        return progress > SESSION_START_GRACE_SECONDS

    def _is_pre_session(self) -> bool:
        """Whether the session is loaded but not under way (garage/grid)."""
        if self.session_info is None:
            raise RuntimeError("Session info not set in pit planner")
        return self.session_info.status.is_pre

    def _build_log_context(self) -> Optional[Tuple[str, str, str, int, int]]:
        if not self.session_info:
            return None
        if not self.session_info.player_car_name:
            raise ValueError("player_car_name missing from session state")
        return (
            self.session_info.simulator_name,
            self.session_info.track_name,
            self.session_info.player_car_name,
            self.session_info.track_wetness_bucket,
            self.session_info.track_temp_bucket,
        )

    def _pooled_degradation_source(self) -> Optional[PooledDegradationSource]:
        """The session's pooled degradation source, built lazily and cached.

        Rebuilt only when the session identity (sim/track/car) changes.
        """
        if not self.session_info:
            return None
        key = (
            self.session_info.simulator_name,
            self.session_info.track_name,
            self.session_info.player_car_name,
        )
        if self._degradation_source_cache is None or self._degradation_source_key != key:
            self._degradation_source_cache = PooledDegradationSource(self.db, self.session_info)
            self._degradation_source_key = key
        return self._degradation_source_cache

    def _pooled_fit_pending(self, compound: Optional[str]) -> bool:
        """Whether the pooled model for this compound's class is still fitting.

        Gates grid-plan entry points so the one-shot announcement is not burned
        on the cold-start prior. The fit runs off-thread, so waiting costs a frame.
        """
        source = self._pooled_degradation_source()
        return source is not None and not source.prewarm(compound)

    def _snapshot_strategy_slopes(self) -> None:
        """Capture the pooled slopes the just-adopted plan was built on and reset drift count."""
        self._degradation_drift_laps = 0
        source = self._pooled_degradation_source()
        if source is None or not self.current_strategy:
            self._strategy_slope_snapshot = None
            return
        snapshot: Dict[str, float] = {}
        compounds = {
            getattr(stint, "compound", None)
            for stint in self.current_strategy.stints
        }
        for compound in compounds:
            if not compound:
                continue
            pooled = source.linearized_slope_for(
                compound, age_horizon_laps=DEGRADATION_PROJECTION_HORIZON_LAPS
            )
            if pooled is not None:
                snapshot[compound] = pooled.slope
        self._strategy_slope_snapshot = snapshot or None

    def _build_strategy_with_current_fuel(
        self,
        records: List[dict],
        total_laps: Optional[int],
        fuel_capacity: float,
        player: PlayerTelemetry,
        time_remaining: Optional[float] = None,
    ) -> Optional[RaceStrategy]:
        """Strategy for a race under way: first stint on current fuel and tyres, rest optimised.

        Exactly one of ``total_laps`` and ``time_remaining`` must be given.
        Returns None while lap records are insufficient to fit models.
        """
        if not self.session_info:
            raise RuntimeError("Pit planner missing session info while building current-fuel strategy")
        if (total_laps is None) == (time_remaining is None):
            raise ValueError(
                "Exactly one of total_laps and time_remaining is required "
                f"(got total_laps={total_laps}, time_remaining={time_remaining})"
            )
        if player.fuel_liters is None:
            raise ValueError("Player telemetry missing fuel_liters for current-fuel strategy")
        if player.current_tyre_age_laps is None:
            raise ValueError("Player telemetry missing current_tyre_age_laps for current-fuel strategy")

        compound = self._extract_uniform_compound(self.session_info.player_compound)
        curves = build_frontier_curves(
            records,
            fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
            log_context=self._build_log_context(),
            degradation_source=self._pooled_degradation_source(),
        )
        if not curves:
            return None  # not enough clean laps yet; retried as data accumulates
        avg_fuel = average_fuel_consumption_by_compound(records)
        if not avg_fuel:
            return None
        envelopes = build_tyre_performance_envelopes(curves)
        try:
            constraints = build_stint_constraints(
                curves,
                avg_fuel,
                envelopes,
                fuel_capacity,
                fuel_saving_factor=self.fuel_saving_factor,
                lap_time_increase_factor=self.lap_time_increase_factor,
                fuel_multiplier=self.fuel_multiplier,
                tire_multiplier=self.tire_multiplier,
            )
        except ValueError:
            # No compound's wear limit reaches a single lap; retried as data accrues.
            logger.warning(
                "No plannable stint from the current curves; skipping strategy",
                exc_info=True,
            )
            return None
        constraint = constraints.get(compound)
        if constraint is None:
            logger.info(
                "No stint constraints for the fitted compound yet "
                "(compound=%s, fitted=%s); waiting for laps on it",
                compound,
                sorted(constraints.keys()),
            )
            return None
        if constraint.fuel_per_lap <= 0 and self.fuel_multiplier > 0.01:
            raise ValueError(f"Invalid fuel per lap for compound={compound}: {constraint.fuel_per_lap}")

        tyre_age = float(player.current_tyre_age_laps)
        if total_laps is None:
            # Timed race: estimate how many laps fit in the remaining time at
            # the pace the car is actually doing (current tyre age).
            lap_time = evaluate_lap_time_curve(constraint.curve, tyre_age)
            total_laps = max(1, int(math.ceil(time_remaining / lap_time)))

        current_fuel = float(player.fuel_liters)
        if constraint.fuel_per_lap < 0.0001:
             max_laps_on_fuel = 999999
        else:
             max_laps_on_fuel = int(math.floor(current_fuel / constraint.fuel_per_lap))

        # Wear allowance left on the current set: max_laps is for fresh tyres.
        wear_laps_left = max(0, constraint.max_laps - int(math.floor(tyre_age)))
        first_stint_laps = min(max_laps_on_fuel, wear_laps_left, total_laps)
        if first_stint_laps < 1:
            # Cannot even finish a lap on the current fuel/tyres: an immediate
            # stop plan covering the whole remaining race.
            first_stint_laps = 0

        stints: List[StintProjection] = []
        if first_stint_laps > 0:
            stints.append(_build_custom_stint_projection(
                constraint,
                laps=first_stint_laps,
                start_fuel_liters=current_fuel,
                fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                fuel_saving_factor=self.fuel_saving_factor,
                lap_time_increase_factor=self.lap_time_increase_factor,
                tyre_age_start_offset=tyre_age,
                tyre_change_mode=TyreChangeMode.FULL_CHANGE,
                is_tyre_change_stop=True,
                tire_multiplier=self.tire_multiplier,
            ))

        remaining_laps = total_laps - first_stint_laps
        if remaining_laps <= 0:
            first_stint = stints[0]
            return RaceStrategy(
                total_time_seconds=first_stint.total_time_seconds,
                total_laps=first_stint.laps,
                pit_stops=0,
                stints=[first_stint],
            )

        rest_strategy_result = find_optimal_pit_strategy(
            records,
            remaining_laps,
            fuel_capacity,
            fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
            fuel_saving_factor=self.fuel_saving_factor,
            lap_time_increase_factor=self.lap_time_increase_factor,
            fuel_multiplier=self.fuel_multiplier,
            tire_multiplier=self.tire_multiplier,
            log_context=self._build_log_context(),
            degradation_source=self._pooled_degradation_source(),
            contingency=IN_RACE_CONTINGENCY,
        )
        if rest_strategy_result is None or rest_strategy_result.strategy is None:
            return None
        rest_strategy = rest_strategy_result.strategy

        # With no first stint the plan starts with an immediate stop, which the
        # stint list cannot express: count that stop explicitly.
        immediate_stop = 1 if first_stint_laps == 0 else 0
        stints = stints + rest_strategy.stints
        total_time = _calculate_total_time_for_stints(stints)

        return RaceStrategy(
            total_time_seconds=total_time,
            total_laps=sum(stint.laps for stint in stints),
            pit_stops=len(stints) - 1 + immediate_stop,
            stints=stints,
        )

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        if not self.session_info:
            raise RuntimeError("Pit planner missing session info while applying weather change")
        self.session_info.track_wetness_bucket = wetness_bucket
        self.session_info.track_temp_bucket = temperature_bucket
        # Copy the raw percent too: inside bucket 0 the percent is what moves.
        self.session_info.track_wetness_percent = current_session.track_wetness_percent
        self._collection_state = CollectionState.MONITORING
        # Briefing dedup keys carry weather buckets, so no explicit clear here.
        if self.session_info.status.is_checkered:
            self._setup_instruction.apply(SetupInstructionEvent.CHECKERED)
            return
        if self.current_strategy is None:
            self._setup_instruction.apply(SetupInstructionEvent.ARM)
            self._last_initial_strategy_attempt_key = None
        self._announce_conditions_change()
        # A weather change is a first-class briefing trigger.
        self._update_pre_session_briefing()

    def on_session_update(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
    ) -> None:
        """Re-attempt the grid strategy on every same-session update while none exists.

        Also fires on the first race frame with no strategy yet, since some sims
        report no pre-race stage.
        """
        self.session_info = session_info
        status = session_info.status
        if status.session_type != SessionType.RACE:
            self._update_pre_session_briefing()
            return
        if status.is_checkered:
            return
        if self.current_strategy is not None:
            return
        if not (status.is_pre or status.is_running):
            return
        logger.info(
            "PitPlanner: re-attempting initial strategy on session update (status=%s reason=%s)",
            status.value,
            reason,
        )
        self._setup_instruction.apply(SetupInstructionEvent.ARM)
        self._last_initial_strategy_attempt_key = None
        # Gate on compounds the plan can choose from (not player_compound).
        if self._briefing_fit_pending(
            self._record_compounds(self._conditions_filtered_records())
        ):
            return
        self._calculate_initial_strategy(player=None)

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        pass

    def before_graphic_update(self, track_info: SegmentedTrack, laps: Any, drivers: Any, player: PlayerTelemetry, player_current_lap: Any, player_previous_lap: Any, current_session: TelemetrySession) -> None:
        pass

    def on_player_telemetry_update(self, track_info: SegmentedTrack, player: PlayerTelemetry, drivers: Any, current_session: TelemetrySession) -> None:
        self._retry_briefing_in_garage()
        if not self._pending_initial_strategy:
            return
        if not self.session_info:
            raise RuntimeError("Pit planner missing session info while pending initial strategy")
        if self.session_info.status.is_checkered:
            self._setup_instruction.apply(SetupInstructionEvent.CHECKERED)
            return
        if self.session_info.race_type is None:
            raise ValueError("Race type not set, cannot determine race length")
        # Retry next frame while the fit is in flight without consuming the
        # attempt key.
        if self._pooled_fit_pending(self._current_player_compound(player)):
            return
        session_total = effective_session_total(
            session_total=self.session_info.session_total,
            overloaded_total=self.session_info.overloaded_session_total,
        )

        # Attempt at most once per lap, or when session_total changes.
        attempt_key = (player.lap_number, session_total)
        if attempt_key == self._last_initial_strategy_attempt_key:
            return
        self._last_initial_strategy_attempt_key = attempt_key
        try:
            self._calculate_initial_strategy(player=player)
        except Exception:
            logger.warning("Initial strategy calculation failed; will retry", exc_info=True)
            return

    def on_sector_change(self, track_info: SegmentedTrack, benchmark: SectorBenchmark, player: PlayerTelemetry, drivers: Any, current_session: TelemetrySession) -> None:
        pass

    def on_player_lap_completed(self, track_info: SegmentedTrack, last_lap: Any, player: PlayerTelemetry, drivers: Any, last_lap_telemetry: Any, current_session: TelemetrySession) -> None:
        # Enter phase before any early returns below.
        self._enter_session_phase()
        self._update_collection_state(player)
        self._planner_phase.apply(PlannerPhaseEvent.DRIVER_STARTED)
        self._refresh_fuel_rate_model(
            getattr(last_lap_telemetry, "lap_time_seconds", None)
        )

        if not self.current_strategy:
            return
            
        current_lap = player.lap_number

        if current_lap != self._last_pit_check_lap:
            self._last_pit_check_lap = current_lap

            relative_lap, pit_targets = self._pit_targets(current_lap)

            # A boundary strictly behind the current lap means a scheduled stop
            # was driven past without pitting; rebuild the plan from race state.
            # An immediate-stop plan's virtual boundary at 0 gets one lap grace.
            skipped = [b for b in pit_targets if b < relative_lap]
            immediate_overdue = (
                _has_immediate_stop(self.current_strategy) and relative_lap > 1
            )
            if skipped or immediate_overdue:
                logger.info(
                    "Scheduled pit stop at strategy lap %s was skipped "
                    "(relative_lap=%d); replanning from current state",
                    skipped[0] if skipped else "0 (immediate stop)",
                    relative_lap,
                )
                self._replan_after_skipped_stop(player)
                if _has_immediate_stop(self.current_strategy):
                    self._voice.speak(
                        render_box_call(self._pit_service(player, current_lap))
                    )
                return

            # Check fuel consumption against strategy
            self._check_fuel_consumption(player, current_lap, track_info)

            # Check if player has less than 2 laps of fuel remaining
            self._in_progress_strategy_check(player, current_lap)

            # Pre-calculate the post-stop strategy ahead of scheduled
            # (tyre-limited) stops the fuel check above would not catch
            self._precalculate_strategy_before_pit(player, current_lap, track_info)

            # Pooled-degradation drift review.
            if self._check_degradation_drift(player, current_lap):
                relative_lap, pit_targets = self._pit_targets(current_lap)
                if _has_immediate_stop(self.current_strategy):
                    self._voice.speak(
                        render_box_call(self._pit_service(player, current_lap))
                    )
                    return

            # Announce only the next upcoming stop.
            for pit_lap in pit_targets:
                laps_to_pit = pit_lap - relative_lap
                if laps_to_pit == 1:
                    self._voice.speak(
                        render_box_call(self._pit_service(player, current_lap))
                    )
                    break
                if laps_to_pit == 2:
                    self._voice.speak(BOX_IN_TWO_LAPS)
                    break
                if laps_to_pit > 2:
                    break

    def _replan_after_skipped_stop(self, player: PlayerTelemetry) -> None:
        """Drop the stale strategy and pre-calculated next strategy; rebuild from current state."""
        self.current_strategy = None
        self._next_strategy_at_pit = None
        self._setup_instruction.apply(SetupInstructionEvent.ARM)
        self._last_initial_strategy_attempt_key = None
        self._calculate_initial_strategy(player=player)

    def _check_degradation_drift(self, player: PlayerTelemetry, current_lap: int) -> bool:
        """Mid-race review when the pooled wear estimate drifts off the plan.

        Adopts a rebuilt plan silently only when it is materially different.
        Returns True when a new plan was adopted this lap.
        """
        snapshot = self._strategy_slope_snapshot
        if not snapshot or not self.current_strategy:
            return False
        source = self._pooled_degradation_source()
        if source is None:
            return False
        compound = self._current_player_compound(player)
        if compound is None:
            return False
        reference = snapshot.get(compound)
        if reference is None or reference <= 0:
            return False
        pooled = source.linearized_slope_for(
            compound, age_horizon_laps=DEGRADATION_PROJECTION_HORIZON_LAPS
        )
        if pooled is None:
            return False

        drift = abs(pooled.slope - reference) / reference
        if drift <= DEGRADATION_DRIFT_THRESHOLD:
            self._degradation_drift_laps = 0
            return False
        self._degradation_drift_laps += 1
        if self._degradation_drift_laps < DEGRADATION_DRIFT_CONFIRM_LAPS:
            return False

        logger.info(
            "Degradation drift confirmed: compound=%s snapshot=%.4f now=%.4f "
            "(%.0f%%) - rebuilding plan for review",
            compound, reference, pooled.slope, drift * 100,
        )
        candidate = self._drift_candidate_strategy(player)
        if candidate is None or not candidate.stints:
            self._degradation_drift_laps = 0
            return False
        if not self._plans_materially_differ(candidate, current_lap):
            # Same actionable outcome: keep the plan and rebase the reference.
            logger.info("Drift replan equivalent to current plan; keeping it")
            self._strategy_slope_snapshot[compound] = pooled.slope
            self._degradation_drift_laps = 0
            return False

        # Adopt silently; the box call ladder delivers the change when it matters.
        self._next_strategy_at_pit = None
        self._strategy_base_lap = current_lap
        self._current_stint_start_lap = current_lap
        self.update_strategy(candidate)
        self._snapshot_strategy_slopes()
        return True

    def _drift_candidate_strategy(self, player: PlayerTelemetry) -> Optional[RaceStrategy]:
        """Rebuild a candidate plan from the current race state, without adopting it."""
        if not self.session_info:
            return None
        try:
            records = self._get_lap_boundary_records()
            if not records:
                return None
            fuel_capacity = derive_fuel_capacity_liters(records)
            if self.session_info.race_type is None:
                return None
            length = self._session_length()
            if not length.is_known:
                return None
            return self._build_strategy_with_current_fuel(
                records=records,
                total_laps=length.total_laps,
                time_remaining=length.remaining_seconds,
                fuel_capacity=fuel_capacity,
                player=player,
            )
        except Exception:
            logger.warning("Degradation-drift replan failed; keeping current plan", exc_info=True)
            return None

    def _plans_materially_differ(self, candidate: RaceStrategy, current_lap: int) -> bool:
        """Whether adopting ``candidate`` changes stop count or moves the next pit target."""
        relative_lap, boundaries = self._pit_targets(current_lap)
        remaining = [boundary for boundary in boundaries if boundary >= relative_lap]
        candidate_stops = candidate.pit_stops
        if candidate_stops != len(remaining):
            return True
        if not remaining or not candidate.stints:
            return False
        current_next_pit_abs = self._strategy_base_lap + remaining[0]
        if _has_immediate_stop(candidate):
            # Candidate's first stop is now; stints[0] is the post-stop stint.
            candidate_next_pit_abs = current_lap
        elif len(candidate.stints) < 2:
            return False
        else:
            candidate_next_pit_abs = current_lap + candidate.stints[0].laps
        return (
            abs(candidate_next_pit_abs - current_next_pit_abs)
            >= DEGRADATION_REPLAN_MIN_PIT_MOVE_LAPS
        )

    def _reset_fuel_warnings(self) -> None:
        """Clear the per-stint fuel-deviation warning latches."""
        self._fuel_warning_2_percent_given = False
        self._fuel_warning_6_percent_given = False
        self._fuel_warning_10_percent_given = False
        self._fuel_warning_15_percent_given = False

    def on_pit_entry(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry, is_teleport: bool) -> None:
        """Record entry state so pit exit can tell a real stop from a pit-lane transit."""
        logger.info("Player entering pits - recording entry state, resetting fuel warnings")
        self._pit_entry_fuel = player.fuel_liters
        self._pit_entry_tyre_age = player.current_tyre_age_laps
        self._reset_fuel_warnings()

    def on_session_end(self, session_info: TelemetrySession, track_info: SegmentedTrack, previous_session_info: Optional[TelemetrySession] = None) -> None:
        """Reset session-scoped state when a session ends."""
        logger.info(
            "Session ending - clearing strategy, alert latch, collection and fuel state, "
            "previous_session_info=%s",
            previous_session_info
        )
        self._reset_fuel_warnings()
        self._next_strategy_at_pit = None
        self._pit_entry_fuel = None
        self._pit_entry_tyre_age = None
        self.current_strategy = None
        self._setup_instruction.apply(SetupInstructionEvent.NOT_A_RACE)
        self._last_initial_strategy_attempt_key = None
        self._reset_collection_state()

    def _pit_was_serviced(self, player: PlayerTelemetry) -> bool:
        """True when the pit visit actually refuelled or re-tyred the car."""
        if self._pit_entry_fuel is None:
            return False
        fuel_now = player.fuel_liters
        if fuel_now is not None and fuel_now > self._pit_entry_fuel + PIT_REFUEL_EPSILON_LITERS:
            return True
        tyre_age_now = player.current_tyre_age_laps
        if (
            tyre_age_now is not None
            and self._pit_entry_tyre_age is not None
            and tyre_age_now < self._pit_entry_tyre_age - PIT_TYRE_RESET_EPSILON_LAPS
        ):
            return True
        return False

    def on_pit_exit(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry) -> None:
        """React to a completed pit stop only if the car was actually serviced."""
        serviced = self._pit_was_serviced(player)
        self._pit_entry_fuel = None
        self._pit_entry_tyre_age = None
        if not serviced:
            logger.info("Pit exit with no service (fuel/tyres unchanged) - pit-lane transit, strategy left unchanged")
            return

        if self._next_strategy_at_pit is None:
            self._recalculate_strategy_immediately(player)

        if self._next_strategy_at_pit:
            logger.info("Swapping to next strategy after pit exit")
            self.current_strategy = self._next_strategy_at_pit
            self._next_strategy_at_pit = None
            self._reset_fuel_warnings()
            # The swapped strategy covers the remaining race from this lap, so
            # strategy-relative lap counting restarts here.
            self._strategy_base_lap = player.lap_number
            # The swapped plan is a fresh adoption: rebase the drift review's
            # slope reference on it.
            self._snapshot_strategy_slopes()
        # A new stint starts at every serviced pit exit, swap or not
        if self.current_strategy:
            self._current_stint_start_lap = player.lap_number

    def _pit_targets(self, current_lap: int) -> Tuple[int, List[int]]:
        """Return the strategy-relative lap and scheduled pit-stop boundaries.

        Boundaries are cumulative stint-length prefix sums with the final entry
        dropped (race end, not a stop).
        """
        relative_lap = current_lap - self._strategy_base_lap
        cumulative_laps = 0
        pit_laps: List[int] = []
        for stint in self.current_strategy.stints:
            cumulative_laps += stint.laps
            pit_laps.append(cumulative_laps)
        return relative_lap, pit_laps[:-1]

    def _current_stint_index(self, current_lap: int) -> Optional[int]:
        """Index of the stint the driver is running, or None without a plan.

        A lap past every boundary reports the last stint.
        """
        if not self.current_strategy or not self.current_strategy.stints:
            return None

        relative_lap = current_lap - self._strategy_base_lap
        cumulative_laps = 0
        for index, stint in enumerate(self.current_strategy.stints):
            cumulative_laps += stint.laps
            if relative_lap < cumulative_laps:
                return index

        return len(self.current_strategy.stints) - 1

    def _find_current_stint(self, current_lap: int) -> Optional[StintProjection]:
        """Find the current stint based on the current lap number."""
        index = self._current_stint_index(current_lap)
        if index is None:
            return None
        return self.current_strategy.stints[index]

    def _stint_after_stop(self, current_lap: int) -> Optional[StintProjection]:
        """The stint the driver comes out of the pits on, or None if there is none.

        Immediate-stop plans already have the post-stop stint at stints[0].
        """
        if not self.current_strategy or not self.current_strategy.stints:
            return None
        if _has_immediate_stop(self.current_strategy):
            return self.current_strategy.stints[0]
        index = self._current_stint_index(current_lap)
        if index is None or index + 1 >= len(self.current_strategy.stints):
            return None
        return self.current_strategy.stints[index + 1]

    def _pit_service(
        self, player: PlayerTelemetry, current_lap: int
    ) -> Optional[PitService]:
        """What the crew will do at the stop the driver is being sent to.

        Sizes fuel at the stop (accounting for the current lap's burn), flooring
        arrival fuel and ceiling target fuel. Returns None when the stop cannot
        be described.
        """
        next_stint = self._stint_after_stop(current_lap)
        if next_stint is None:
            return None
        fuel_now = player.fuel_liters
        if fuel_now is None:
            return None
        current_stint = self._find_current_stint(current_lap)
        burn_this_lap = current_stint.fuel_per_lap if current_stint else 0.0
        fuel_at_stop = max(fuel_now - burn_this_lap, 0.0)
        target_liters = math.ceil(next_stint.start_fuel_liters)
        add_liters = max(target_liters - math.floor(fuel_at_stop), 0)
        return PitService(
            change_tyres=next_stint.is_tyre_change_stop,
            add_liters=int(add_liters),
            target_liters=int(target_liters),
        )

    def _get_lap_boundary_records(self) -> List[dict]:
        if not self.session_info:
             raise RuntimeError("Pit planner session_info not set")
        sim_name = self.session_info.simulator_name
        track_name = self.session_info.track_name
        car_name = self.session_info.player_car_name
        
        wetness_bucket = self.session_info.track_wetness_bucket
        temperature_bucket = self.session_info.track_temp_bucket
        
        return self.db.get_lap_boundaries(sim_name, track_name, car_name, wetness_bucket, temperature_bucket)

    # Adapter only: rules and spoken text live in coaching.session_briefing.

    def _conditions_appropriate(self, compound: Optional[str]) -> bool:
        """Whether this compound is appropriate in the current weather.

        Shared single weather gate. Unclassifiable compounds always pass.
        """
        cls = compound_class(self.session_info.simulator_name, compound)
        if cls is None:
            return True
        return cls in self._admissible_classes()

    def _admissible_classes(self) -> FrozenSet[str]:
        """The tyre classes today's weather allows, read once for gate and dedup."""
        return admissible_compound_classes(
            self.session_info.track_wetness_bucket,
            self.session_info.track_wetness_percent,
        )

    def _announce_conditions_change(self) -> None:
        """Call the box when the weather invalidated the tyre currently fitted.

        Judges the fitted tyre, not the plan's stint. Dedups on the pair
        (admissible class set, fitted class); the call is discharged when the
        conditions name a single family or the driver changes compound.
        """
        if self.current_strategy is None:
            return
        fitted = self._fitted_compound()
        if fitted is None:
            return
        fitted_class = compound_class(self.session_info.simulator_name, fitted)
        admissible = self._admissible_classes()
        if self._conditions_appropriate(fitted):
            answered_by_the_weather = admissible in (SLICK_CLASSES, WET_CLASSES)
            answered_by_the_driver = (
                self._conditions_call_key is not None
                and self._conditions_call_key[1] != fitted_class
            )
            if answered_by_the_weather or answered_by_the_driver:
                self._conditions_call_key = None
            return
        if self._conditions_call_key == (admissible, fitted_class):
            return
        self._conditions_call_key = (admissible, fitted_class)
        family = tyre_family(fitted_class)
        message = render_conditions_change(current_family=family)
        logger.info("Conditions call: %s", message)
        self._voice.speak(message)

    def _briefing_fit_pending(self, compounds: Iterable[str]) -> bool:
        """Whether the pooled model still owes a fit for any compound the output may name."""
        source = self._pooled_degradation_source()
        if source is None:
            return False
        # Ask every compound so all their fits start now.
        ready = [source.prewarm(compound) for compound in compounds]
        return not all(ready)

    def _briefing_conditions(self) -> Tuple[int, int]:
        """The weather buckets every briefing dedup key carries."""
        return (
            self.session_info.track_wetness_bucket,
            self.session_info.track_temp_bucket,
        )

    def _briefing_session_seconds(
        self, curves: Dict[str, LapTimeCurve]
    ) -> Optional[float]:
        """Seconds of running this session buys, or None when its length is unknown.

        Converts remaining laps at the quickest available pace; returns None on
        an unknown length or non-positive budget.
        """
        if self.session_info.race_type is None:
            return None
        length = self._session_length()
        if length.race_type is not RaceType.LAP:
            return _positive_or_none(length.remaining_seconds)
        if length.remaining_laps is None:
            return None
        if length.remaining_laps == 0:
            return None
        if not curves:
            raise ValueError(
                "Cannot convert a lap-limited session length to seconds without a "
                "pace curve; the briefings must return on an empty curves dict first"
            )
        return length.remaining_laps * min(curve.coeff_b for curve in curves.values())

    def _conditions_filtered_records(self) -> List[dict]:
        """Stored laps worth learning from in today's weather.

        Single filtered view shared by briefings and race strategy.
        """
        return [
            record
            for record in self._get_lap_boundary_records()
            if self._conditions_appropriate(record.get("tyre_compound"))
        ]

    def _record_compounds(self, records: Iterable[dict]) -> Set[str]:
        """The compound names a plan built from these records could name."""
        return {
            record["tyre_compound"]
            for record in records
            if record.get("tyre_compound")
        }

    def _briefing_curves(self) -> Optional[Tuple[List[dict], Dict[str, LapTimeCurve]]]:
        """This session's weather-appropriate lap history and pace curves.

        None while the local frontier fits are still running off-thread.
        """
        records = self._conditions_filtered_records()
        self._briefing_fit_pending(self._record_compounds(records))
        self._briefing_frontiers.request(records)
        local = self._briefing_frontiers.get()
        if local is None:
            return None
        curves = assemble_frontier_curves(
            local, degradation_source=self._pooled_degradation_source()
        )
        return records, curves

    def _briefing_tyre_age_horizon(
        self, base_lap_seconds: float, session_seconds: Optional[float]
    ) -> int:
        """How many laps of tyre age the briefing needs a wear figure for."""
        horizon = DEFAULT_STRATEGY_PARAMETERS.QUALI_MAX_FLYING_LAPS
        if session_seconds is not None:
            horizon = max(horizon, math.ceil(session_seconds / base_lap_seconds))
        return min(horizon, BRIEFING_MAX_TYRE_AGE_LAPS)

    def _cumulative_loss(
        self,
        compound: str,
        curve: LapTimeCurve,
        horizon_laps: int,
        pooled_at_one: Optional[LinearizedSlope],
        source: Optional[PooledDegradationSource],
    ) -> Tuple[float, ...]:
        """Seconds lost from fresh tyres to each tyre age up to horizon_laps.

        Uses n * linearized_slope_for(age_horizon_laps=n) when pooled, else
        curve.coeff_a.
        """
        if source is None or pooled_at_one is None:
            return tuple(age * curve.coeff_a for age in range(horizon_laps + 1))
        losses = [0.0]
        for age in range(1, horizon_laps + 1):
            pooled = source.linearized_slope_for(compound, age_horizon_laps=float(age))
            losses.append(age * wear_slope(pooled.slope))
        return tuple(losses)

    def _tyre_options(
        self,
        records: List[dict],
        curves: Dict[str, LapTimeCurve],
        session_seconds: Optional[float],
    ) -> List[TyreOption]:
        """Everything the pure briefing rules need, per compound."""
        source = self._pooled_degradation_source()
        fuel_by_compound = average_fuel_consumption_by_compound(records)
        simulator = self.session_info.simulator_name
        options: List[TyreOption] = []
        for compound, curve in curves.items():
            pooled_at_one = (
                source.linearized_slope_for(compound, age_horizon_laps=1.0)
                if source is not None
                else None
            )
            assessment = source.assess(compound) if source is not None else None
            horizon = self._briefing_tyre_age_horizon(curve.coeff_b, session_seconds)
            options.append(
                TyreOption(
                    compound=compound,
                    compound_cls=compound_class(simulator, compound),
                    base_lap_seconds=curve.coeff_b,
                    fuel_per_lap=fuel_by_compound.get(compound),
                    cumulative_loss=self._cumulative_loss(
                        compound, curve, horizon, pooled_at_one, source
                    ),
                    has_pace_curve=True,
                    from_default_shape=(
                        pooled_at_one.from_default_shape if pooled_at_one is not None else False
                    ),
                    shape_data_weight=(
                        pooled_at_one.shape_data_weight if pooled_at_one is not None else 1.0
                    ),
                    local_evidence=(
                        TyreEvidence(
                            local_weight=assessment.local_weight,
                            local_stints=assessment.local_stints,
                            local_laps=assessment.local_laps,
                        )
                        if assessment is not None
                        else None
                    ),
                )
            )
        return options

    def _briefing_window_open(self, channel: str) -> bool:
        """Whether this channel may still deliver its once-per-session briefing.

        Open in the pre stage and during the running-session fallback while the
        driver is still in the garage. A no-data placeholder does not close it.
        """
        status = self.session_info.status
        if status.is_pre:
            return True
        if not status.is_running:
            return False
        if not self._planner_phase.in_garage:
            return False
        spoken = self._briefing_last_spoken.get(channel)
        return spoken is None or spoken[0] == BRIEFING_KEY_NODATA

    def _session_is_spent(self) -> bool:
        """Whether the session has no running left to give in either unit."""
        if not self.session_info or self.session_info.race_type is None:
            return False
        length = self._session_length()
        return length.remaining_laps == 0 or length.remaining_seconds == 0.0

    def _retry_briefing_in_garage(self) -> None:
        """Keep trying to brief for as long as the driver is still in the garage.

        Retries when the stored laps or fit state change.
        """
        if not self._planner_phase.in_garage or not self.session_info:
            return
        session_type = self.session_info.status.session_type
        if session_type not in (SessionType.PRACTICE, SessionType.QUALIFYING):
            return
        source = self._pooled_degradation_source()
        inputs = (
            self.db.lap_sample_generation,
            source.refresh_in_flight if source is not None else False,
            self._briefing_frontiers.generation,
        )
        if inputs == self._briefing_attempt_inputs:
            return
        self._briefing_attempt_inputs = inputs
        self._update_pre_session_briefing()

    def _enter_session_phase(self) -> None:
        """Note that a session is being coached, entering PRE if it is new."""
        if self._planner_phase.phase is PlannerPhase.NO_SESSION:
            self._planner_phase.apply(PlannerPhaseEvent.SESSION_SEEN)

    def _log_briefing_skip(self, discipline: str, reason: str) -> None:
        """Say why no briefing was spoken."""
        logger.info("Briefing skipped (%s): %s", discipline, reason)

    def _update_pre_session_briefing(self) -> None:
        """Dispatch the discipline's pre-session briefing."""
        if not self.session_info:
            return
        self._enter_session_phase()
        status = self.session_info.status
        # A session that has ended at the flag is not a briefing opportunity:
        # nothing forward-looking can still be acted on.
        if status.is_checkered:
            return
        if self._session_is_spent():
            return
        session_type = status.session_type
        if session_type == SessionType.PRACTICE:
            if self._briefing_window_open(BRIEFING_CHANNEL_PRACTICE):
                self._brief_practice()
            else:
                self._log_briefing_skip(
                    "practice",
                    f"driver is under way (phase={self._planner_phase.phase.value}), "
                    f"already spoken={BRIEFING_CHANNEL_PRACTICE in self._briefing_last_spoken})",
                )
        elif session_type == SessionType.QUALIFYING:
            if self._briefing_window_open(BRIEFING_CHANNEL_QUALIFYING):
                self._brief_qualifying()
            else:
                self._log_briefing_skip(
                    "qualifying",
                    f"driver is under way (phase={self._planner_phase.phase.value}), "
                    f"already spoken={BRIEFING_CHANNEL_QUALIFYING in self._briefing_last_spoken})",
                )
        elif session_type == SessionType.RACE:
            # Kick the pooled fit; the race briefing itself is the grid call.
            self._briefing_fit_pending(
                self._record_compounds(self._conditions_filtered_records())
            )

    def _brief_practice(self) -> None:
        """Ask for the runs that would buy the most information this session."""
        conditions = self._briefing_conditions()
        briefing = self._briefing_curves()
        if briefing is None:
            self._log_briefing_skip("practice", "frontier fit in flight; resumes when it lands")
            return
        records, curves = briefing
        if not curves:
            self._announce_briefing(
                BRIEFING_CHANNEL_PRACTICE,
                (BRIEFING_KEY_NODATA,) + conditions,
                BRIEFING_NO_PRACTICE_DATA_MESSAGE,
            )
            return
        if self._briefing_fit_pending(curves):
            self._log_briefing_skip(
                "practice", f"pooled fit in flight for {sorted(curves)}; resumes when it lands"
            )
            return
        session_seconds = self._briefing_session_seconds(curves)
        if session_seconds is None and not self.session_info.status.is_running:
            return
        plan = plan_practice_runs(
            wetness_bucket=self.session_info.track_wetness_bucket,
            wetness_percent=self.session_info.track_wetness_percent,
            options=self._tyre_options(records, curves, session_seconds),
            session_seconds=session_seconds,
            params=DEFAULT_STRATEGY_PARAMETERS,
            min_local_stints=MIN_STINTS_FOR_SEVERITY,
            min_local_weight=COLLECTION_LOCAL_WEIGHT_TARGET,
        )
        message = render_practice_plan(plan, DEFAULT_STRATEGY_PARAMETERS)
        self._announce_briefing(
            BRIEFING_CHANNEL_PRACTICE, (message,) + conditions, message
        )

    def _brief_qualifying(self) -> None:
        """Name the tyre, the run length, the fuel load and how many runs fit."""
        conditions = self._briefing_conditions()
        briefing = self._briefing_curves()
        if briefing is None:
            self._log_briefing_skip("qualifying", "frontier fit in flight; resumes when it lands")
            return
        records, curves = briefing
        if not curves:
            self._announce_briefing(
                BRIEFING_CHANNEL_QUALIFYING,
                (BRIEFING_KEY_NODATA,) + conditions,
                BRIEFING_NO_DATA_MESSAGE,
            )
            return
        if self._briefing_fit_pending(curves):
            self._log_briefing_skip(
                "qualifying", f"pooled fit in flight for {sorted(curves)}; resumes when it lands"
            )
            return
        session_seconds = self._briefing_session_seconds(curves)
        if session_seconds is None:
            if not self.session_info.status.is_running:
                return
            message = render_unsized_qualifying_tyre(
                wetness_bucket=self.session_info.track_wetness_bucket,
                wetness_percent=self.session_info.track_wetness_percent,
                options=self._tyre_options(records, curves, None),
            )
            if message is not None:
                self._announce_briefing(
                    BRIEFING_CHANNEL_QUALIFYING, (message,) + conditions, message
                )
            return
        plan = plan_qualifying(
            wetness_bucket=self.session_info.track_wetness_bucket,
            wetness_percent=self.session_info.track_wetness_percent,
            options=self._tyre_options(records, curves, session_seconds),
            session_seconds=session_seconds,
            tank_liters=derive_fuel_capacity_liters(records),
            params=DEFAULT_STRATEGY_PARAMETERS,
        )
        if plan is None:
            return
        message = render_qualifying_plan(plan, DEFAULT_STRATEGY_PARAMETERS)
        self._announce_briefing(
            BRIEFING_CHANNEL_QUALIFYING, (message,) + conditions, message
        )

    def _update_collection_state(self, player: PlayerTelemetry) -> None:
        """Dispatch session-type-specific data guidance."""
        if not self.session_info:
            return
        status = self.session_info.status
        if status.is_checkered:
            self._collection_state = CollectionState.INACTIVE
            return
        session_type = status.session_type
        if session_type == SessionType.PRACTICE:
            self._update_practice_collection(player)
        elif session_type == SessionType.QUALIFYING:
            self._collection_state = CollectionState.INACTIVE
            self._update_pre_session_briefing()
        else:
            self._collection_state = CollectionState.INACTIVE

    def _update_practice_collection(self, player: PlayerTelemetry) -> None:
        """Track how well this compound is modelled, and speak only to change the run."""
        compound = self._current_player_compound(player)
        if compound is None:
            self._collection_state = CollectionState.MONITORING
            return

        bucket = (self.session_info.track_wetness_bucket, self.session_info.track_temp_bucket)
        source = self._pooled_degradation_source()
        if source is not None and not source.prewarm(compound):
            # Fit still in flight; coverage from the placeholder would be wrong.
            self._collection_state = CollectionState.MONITORING
            return
        assessment = source.assess(compound) if source is not None else None
        if assessment is None:
            self._update_practice_collection_legacy(compound, bucket)
            return

        confident = (
            assessment.local_weight >= COLLECTION_LOCAL_WEIGHT_TARGET
            and assessment.local_stints >= MIN_STINTS_FOR_SEVERITY
        )
        state = CollectionState.SATISFIED if confident else CollectionState.COLLECTING
        self._collection_state = state
        if state == CollectionState.SATISFIED:
            self._collection_confident_compounds.setdefault(bucket, set()).add(compound)
        self._announce_compound_switch(
            self._get_lap_boundary_records(), compound, bucket, state
        )

    def _update_practice_collection_legacy(
        self, compound: str, bucket: Tuple[int, int]
    ) -> None:
        """Coverage tracking for compounds the pooled model cannot classify."""
        records = self._get_lap_boundary_records()
        state = self._assess_compound_collection(records, compound)
        self._collection_state = state
        if state == CollectionState.SATISFIED:
            self._collection_confident_compounds.setdefault(bucket, set()).add(compound)
        self._announce_compound_switch(records, compound, bucket, state)

    def _assess_compound_collection(
        self,
        records: List[dict],
        compound: str,
    ) -> CollectionState:
        """Fit the frontier for one compound and decide whether its conditions are covered."""
        clean = extract_clean_laps(records, compound)
        clean_lap_count = int(clean.tyre_ages.size)
        fit: Optional[FrontierFit] = None
        if clean_lap_count >= MIN_LAPS_FOR_FIT:
            try:
                fit = fit_frontier(
                    clean,
                    weights=exponential_recency_weights(
                        clean_lap_count, half_life_laps=COLLECTION_RECENCY_HALF_LIFE_LAPS
                    ),
                    n_bootstrap=COLLECTION_BOOTSTRAP_SAMPLES,
                )
            except ValueError:
                fit = None
        if fit is None:
            return CollectionState.COLLECTING
        confident = (
            fit.base_ci_halfwidth <= COLLECTION_BASE_CI_HALFWIDTH_TARGET
            and fit.degradation_ci_halfwidth <= COLLECTION_DEGRADATION_CI_HALFWIDTH_TARGET
        )
        return CollectionState.SATISFIED if confident else CollectionState.COLLECTING

    def _announce_briefing(self, channel: str, key: Tuple[Any, ...], message: str) -> None:
        """Speak once on one channel, suppressing repeats until its key changes."""
        if self._briefing_last_spoken.get(channel) == key:
            return
        self._briefing_last_spoken[channel] = key
        logger.info("Briefing [%s]: %s", channel, message)
        self._voice.speak(message)

    def _suggest_next_compound(
        self,
        records: List[dict],
        bucket: Tuple[int, int],
        current_compound: str,
    ) -> Optional[str]:
        """A compound seen in this bucket that still lacks confident coverage, if any.

        Steers remaining practice toward under-covered compounds instead of
        re-running one that is already confirmed.
        """
        confident = self._collection_confident_compounds.get(bucket, set())
        seen = _compounds_on_track(records)
        candidates = sorted(
            compound for compound in seen
            if compound and compound != current_compound and compound not in confident
        )
        return candidates[0] if candidates else None

    def _announce_compound_switch(
        self,
        records: List[dict],
        compound: str,
        bucket: Tuple[int, int],
        state: CollectionState,
    ) -> None:
        """The one piece of data-collection talk a driver can act on mid-session.

        Spoken when the current compound is covered and another seen compound
        still needs data.
        """
        if state != CollectionState.SATISFIED:
            return
        next_compound = self._suggest_next_compound(records, bucket, compound)
        if next_compound is None:
            return
        message = (
            f"{compound} is covered. Switch to {next_compound} next - "
            "it still needs a long run."
        )
        self._announce_briefing(
            BRIEFING_CHANNEL_COLLECTION, (compound, bucket, next_compound), message
        )

    def update_strategy(self, new_strategy: RaceStrategy):
        if new_strategy != self.current_strategy:
            logger.info(f"Updating pit strategy: {new_strategy}")
            self.current_strategy = new_strategy

    def _precalculate_strategy_before_pit(
        self,
        player: PlayerTelemetry,
        current_lap: int,
        track_info: Optional[SegmentedTrack],
    ) -> None:
        """Pre-calculate the next strategy when within 2 laps of a scheduled pit stop."""
        try:
            if self._next_strategy_at_pit is not None:
                logger.debug("Next strategy already pre-calculated, skipping")
                return

            if not self.current_strategy or not self.current_strategy.stints:
                return

            relative_lap, pit_targets = self._pit_targets(current_lap)

            scheduled_pit_lap = None  # Absolute session lap of the upcoming stop
            laps_to_scheduled_pit = None
            for pit_lap in pit_targets:
                laps_to_pit = pit_lap - relative_lap
                if 1 <= laps_to_pit <= 2:
                    scheduled_pit_lap = self._strategy_base_lap + pit_lap
                    laps_to_scheduled_pit = laps_to_pit
                    logger.info(f"Within {laps_to_pit} lap(s) of scheduled pit stop at strategy lap {pit_lap}")
                    break

            if scheduled_pit_lap is None:
                logger.debug("Not within 2 laps of a scheduled pit stop, skipping pre-calculation")
                return

            records = self._get_lap_boundary_records()
            if not records:
                logger.warning("Cannot pre-calculate strategy: no lap boundary records available")
                return

            # Size remaining race at the scheduled stop; the plan is rebased there.
            length = self._session_length()
            if not length.is_known:
                logger.warning("Cannot pre-calculate strategy: race length unavailable")
                return
            if length.total_laps is not None:
                remaining_laps = length.total_laps - scheduled_pit_lap
                time_remaining_at_stop = None
            else:
                avg_lap_time = self.current_strategy.stints[0].avg_lap_time_seconds
                if avg_lap_time <= 0:
                    logger.warning("Cannot pre-calculate strategy: invalid average lap time")
                    return
                time_remaining_at_stop = (
                    length.remaining_seconds - laps_to_scheduled_pit * avg_lap_time
                )
                remaining_laps = int(time_remaining_at_stop / avg_lap_time) + 1

            if remaining_laps <= 0:
                logger.info("Race nearly complete, no strategy pre-calculation needed")
                return

            fuel_capacity = derive_fuel_capacity_liters(records)

            logger.info(
                "Pre-calculating strategy from pit lap %d (remaining_laps=%d, time_at_stop=%s)",
                scheduled_pit_lap,
                remaining_laps,
                f"{time_remaining_at_stop:.0f}s" if time_remaining_at_stop is not None else "n/a",
            )

            new_strategy_result = find_optimal_strategy_combined(
                records,
                remaining_laps,
                fuel_capacity,
                fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                total_time_seconds=time_remaining_at_stop,
                fuel_multiplier=self.fuel_multiplier,
                tire_multiplier=self.tire_multiplier,
                fuel_profiles=self._derive_fuel_profiles(records, track_info),
                log_context=self._build_log_context(),
                degradation_source=self._pooled_degradation_source(),
                contingency=IN_RACE_CONTINGENCY,
            )
            if new_strategy_result is None or new_strategy_result.strategy is None:
                logger.info("Skipping pre-calculated strategy: insufficient lap time data")
                return
            new_strategy = new_strategy_result.strategy
            
            if len(new_strategy.stints) > 0:
                self._next_strategy_at_pit = new_strategy
                logger.info(f"Pre-calculated next strategy stored for pit exit: {new_strategy}")
            else:
                logger.warning("No stints in new strategy, cannot store for pit exit")
            
        except Exception:
            logger.exception("Failed to pre-calculate strategy before pit")
            raise

    def _in_progress_strategy_check(
        self,
        player: PlayerTelemetry,
        current_lap: int
    ) -> None:
        """Recalculate the strategy when under 2 laps of fuel remain; store for pit exit."""
        try:
            current_fuel = player.fuel_liters
            if current_fuel is None:
                logger.warning("Cannot check in-progress strategy: player fuel data unavailable")
                return
            
            if not self.current_strategy or not self.current_strategy.stints:
                logger.warning("Cannot check in-progress strategy: no current strategy available")
                return
            
            current_stint = self._find_current_stint(current_lap)
            if current_stint is None:
                logger.warning("Cannot check in-progress strategy: no current stint found")
                return
            
            fuel_per_lap = current_stint.fuel_per_lap
            if fuel_per_lap <= 0:
                logger.warning(f"Invalid fuel per lap from strategy: {fuel_per_lap}")
                return
            
            laps_remaining_on_fuel = current_fuel / fuel_per_lap
            
            logger.info(
                "In-progress strategy check: current_fuel=%.2fL fuel_per_lap=%.3fL/lap "
                "laps_remaining_on_fuel=%.1f current_lap=%d",
                current_fuel,
                fuel_per_lap,
                laps_remaining_on_fuel,
                current_lap
            )
            
            if laps_remaining_on_fuel >= 2.0:
                logger.info("Sufficient fuel remaining, no strategy check needed")
                return
            
            records = self._get_lap_boundary_records()
            if not records:
                logger.warning("Cannot recalculate strategy: no lap boundary records available")
                return
            
            fuel_capacity = derive_fuel_capacity_liters(records)
            
            length = self._session_length()
            if not length.is_known:
                logger.warning("Cannot recalculate strategy: race length unavailable")
                return
            if length.total_laps is not None:
                total_laps = length.total_laps
                remaining_laps = total_laps - current_lap
                if remaining_laps <= 1:
                    logger.info("Race in final lap, no strategy recalculation needed")
                    return
                logger.info(
                    "Recalculating strategy from lap %d to %d (remaining_laps=%d)",
                    current_lap,
                    total_laps,
                    remaining_laps
                )
            else:
                time_remaining = length.remaining_seconds
                avg_lap_time = self.current_strategy.stints[0].avg_lap_time_seconds
                if avg_lap_time <= 0:
                    logger.warning("Cannot estimate remaining laps: invalid average lap time")
                    return
                remaining_laps = int(time_remaining / avg_lap_time) + 1
                if remaining_laps <= 1:
                    logger.info("Race in final lap, no strategy recalculation needed")
                    return
                logger.info(
                    "Recalculating strategy for time-based race: time_remaining=%.0fs "
                    "avg_lap_time=%.3fs estimated_remaining_laps=%d",
                    time_remaining,
                    avg_lap_time,
                    remaining_laps
                )

            new_strategy_result = find_optimal_pit_strategy(
                records,
                remaining_laps,
                fuel_capacity,
                fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                fuel_saving_factor=self.fuel_saving_factor,
                lap_time_increase_factor=self.lap_time_increase_factor,
                fuel_multiplier=self.fuel_multiplier,
                tire_multiplier=self.tire_multiplier,
                log_context=self._build_log_context(),
                degradation_source=self._pooled_degradation_source(),
                contingency=IN_RACE_CONTINGENCY,
            )
            if new_strategy_result is None or new_strategy_result.strategy is None:
                logger.info("Skipping in-progress strategy recalculation: insufficient lap time data")
                return
            new_strategy = new_strategy_result.strategy
            

            if len(new_strategy.stints) > 0:
                self._next_strategy_at_pit = new_strategy
                logger.info(f"Pre-calculated next strategy stored for pit exit: {new_strategy}")
            else:
                logger.warning("No stints in new strategy, cannot store for pit exit")
            
        except Exception:
            logger.exception("Failed to perform in-progress strategy check")
            raise

    def _recalculate_strategy_immediately(
        self,
        player: PlayerTelemetry
    ) -> None:
        """Recalculate strategy immediately for an unexpected serviced stop."""
        try:
            if not self.current_strategy or not self.current_strategy.stints:
                logger.info("No current strategy available, skipping immediate recalculation")
                return
            
            current_lap = player.lap_number
            
            records = self._get_lap_boundary_records()
            if not records:
                logger.warning("Cannot recalculate strategy: no lap boundary records available")
                return
            
            length = self._session_length()
            if not length.is_known:
                logger.warning("Cannot recalculate strategy: race length unavailable")
                return
            if length.total_laps is not None:
                total_laps = length.total_laps
                remaining_laps = total_laps - current_lap
                if remaining_laps <= 1:
                    logger.info("Less than one lap remaining, skipping strategy announcement")
                    return
            else:
                time_remaining = length.remaining_seconds
                avg_lap_time = self.current_strategy.stints[0].avg_lap_time_seconds
                if avg_lap_time <= 0:
                    logger.warning("Cannot estimate remaining laps: invalid average lap time")
                    return
                if time_remaining < avg_lap_time:
                    logger.info("Less than one lap worth of time remaining (%.1fs < %.1fs), skipping strategy announcement", time_remaining, avg_lap_time)
                    return
                total_laps = int(time_remaining / avg_lap_time) + current_lap
                remaining_laps = total_laps - current_lap

            if not total_laps:
                logger.warning("Cannot recalculate strategy: total laps not available")
                return
            
            if remaining_laps <= 0:
                logger.info("Race nearly complete, no strategy recalculation needed")
                return
            
            fuel_capacity = derive_fuel_capacity_liters(records)
            
            logger.info(
                "Recalculating strategy immediately from lap %d to %d (remaining_laps=%d)",
                current_lap,
                total_laps,
                remaining_laps
            )
            
            new_strategy_result = find_optimal_pit_strategy(
                records,
                remaining_laps,
                fuel_capacity,
                fuel_penalty_per_liter=DEFAULT_STRATEGY_PARAMETERS.FUEL_LAP_TIME_PENALTY_PER_LITER,
                fuel_saving_factor=self.fuel_saving_factor,
                lap_time_increase_factor=self.lap_time_increase_factor,
                fuel_multiplier=self.fuel_multiplier,
                tire_multiplier=self.tire_multiplier,
                log_context=self._build_log_context(),
                degradation_source=self._pooled_degradation_source(),
                contingency=IN_RACE_CONTINGENCY,
            )
            if new_strategy_result is None or new_strategy_result.strategy is None:
                logger.info("Skipping immediate strategy recalculation: insufficient lap time data")
                return
            new_strategy = new_strategy_result.strategy

            if len(new_strategy.stints) > 0:
                self._next_strategy_at_pit = new_strategy
                logger.info(f"Immediate strategy recalculation stored for pit exit: {new_strategy}")
            else:
                logger.warning("No stints in new strategy, cannot store for pit exit")
            
        except Exception:
            logger.exception("Failed to recalculate strategy immediately")
            raise

    def _check_fuel_consumption(
        self,
        player: PlayerTelemetry,
        current_lap: int,
        track_info: Optional[SegmentedTrack],
    ) -> None:
        """Check fuel deviation from the plan and give tiered lift-and-coast guidance.

        Each tier fires once per stint; warnings reset on pit entry.
        """
        if not self.session_info or self.session_info.status.session_type != SessionType.RACE:
            return
        
        actual_fuel = player.fuel_liters
        if actual_fuel is None:
            logger.warning("Cannot check fuel consumption: player fuel data unavailable")
            return
        
        if not self.current_strategy or not self.current_strategy.stints:
            logger.warning("Cannot check fuel consumption: no current strategy available")
            return

        # An immediate-stop plan's first stint start fuel is the post-refuel load.
        if _has_immediate_stop(self.current_strategy):
            logger.info("Skipping fuel consumption check: plan starts with an immediate stop")
            return

        current_stint = self._find_current_stint(current_lap)
        if current_stint is None:
            logger.warning("Cannot check fuel consumption: no current stint found")
            return
        
        start_fuel = current_stint.start_fuel_liters
        fuel_per_lap = current_stint.fuel_per_lap
        
        if start_fuel <= 0 or fuel_per_lap <= 0:
            logger.warning(f"Invalid strategy fuel values: start_fuel={start_fuel}, fuel_per_lap={fuel_per_lap}")
            return
        
        if self._current_stint_start_lap is None:
            raise RuntimeError(
                "Stint start lap tracking not initialized. "
                "This should have been set when the strategy was calculated."
            )
        laps_in_stint = current_lap - self._current_stint_start_lap
        
        if laps_in_stint < 0:
            raise RuntimeError(
                f"Invalid laps in stint calculation: current_lap={current_lap}, "
                f"stint_start_lap={self._current_stint_start_lap}, laps_in_stint={laps_in_stint}"
            )
        
        expected_fuel = start_fuel - fuel_per_lap * laps_in_stint
        
        if expected_fuel <= 0:
            logger.info("Expected fuel is zero or negative, skipping fuel consumption check")
            return
        
        deviation_percent = (expected_fuel - actual_fuel) / expected_fuel
        
        logger.info(
            "Fuel consumption check: actual=%.2fL expected=%.2fL deviation=%.2f%% "
            "current_lap=%d stint_start_lap=%d laps_in_stint=%d "
            "warning_2%%=%s warning_6%%=%s warning_10%%=%s warning_15%%=%s",
            actual_fuel,
            expected_fuel,
            deviation_percent * 100,
            current_lap,
            self._current_stint_start_lap,
            laps_in_stint,
            self._fuel_warning_2_percent_given,
            self._fuel_warning_6_percent_given,
            self._fuel_warning_10_percent_given,
            self._fuel_warning_15_percent_given
        )
        
        # Check thresholds in order of severity (highest deviation first).
        if actual_fuel < expected_fuel * 0.85:
            if not self._fuel_warning_15_percent_given:
                logger.info("Fuel level >15% below expected - announcing maximum lift and coast (first time)")
                self._fuel_warning_15_percent_given = True
                self._voice.speak(self._fuel_save_prompt(
                    fuel_per_lap * 0.1, "Maximum lift and coast, we are well down on fuel", track_info))
                current_stint.extra_fuel_saving_factor = 0.10
            else:
                logger.info("Fuel level >15% below expected - warning already given, skipping")
            return

        if actual_fuel < expected_fuel * 0.90:
            if not self._fuel_warning_10_percent_given:
                logger.info("Fuel level >10% below expected - announcing extreme lift and coast (first time)")
                self._fuel_warning_10_percent_given = True
                self._voice.speak(self._fuel_save_prompt(
                    fuel_per_lap * 0.1, "Extreme lift and coast to save fuel", track_info))
                current_stint.extra_fuel_saving_factor = 0.1
            else:
                logger.info("Fuel level >10% below expected - warning already given, skipping")
            return

        if actual_fuel < expected_fuel * 0.94:
            if not self._fuel_warning_6_percent_given:
                logger.info("Fuel level >6% below expected - announcing medium lift and coast (first time)")
                self._fuel_warning_6_percent_given = True
                self._voice.speak(self._fuel_save_prompt(
                    fuel_per_lap * 0.075, "Medium lift and coast to save fuel", track_info))
                current_stint.extra_fuel_saving_factor = 0.075
            else:
                logger.info("Fuel level >6% below expected - warning already given, skipping")
            return

        if actual_fuel < expected_fuel * 0.98:
            if not self._fuel_warning_2_percent_given:
                logger.info("Fuel level >2% below expected - announcing lift and coast (first time)")
                self._fuel_warning_2_percent_given = True
                self._voice.speak(self._fuel_save_prompt(
                    fuel_per_lap * 0.045, "Lift and coast to save fuel", track_info))
                current_stint.extra_fuel_saving_factor = 0.045
            else:
                logger.info("Fuel level >2% below expected - warning already given, skipping")
            return

        any_warning_given = (
            self._fuel_warning_2_percent_given or
            self._fuel_warning_6_percent_given or
            self._fuel_warning_10_percent_given or
            self._fuel_warning_15_percent_given
        )
        if any_warning_given and actual_fuel >= expected_fuel * 0.99:
            logger.info("Fuel consumption back on target - announcing recovery and resetting all warnings")
            self._reset_fuel_warnings()
            self._voice.speak("Fuel consumption back on target")
            current_stint.extra_fuel_saving_factor = 0.0
        
