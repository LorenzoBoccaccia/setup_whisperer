# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pure pre-session briefing rules: what to ask the driver for, and how to say it.

Decides what the race engineer says before a session: which tyres to run, how
many laps of each, and the exact words. No database handle, session object,
voice queue or back-reference to PitPlanner; every input arrives as a value and
every output is a passive dataclass or a finished string.

Spoken-number contract: no rendered string may contain an integer >= 1000.
Session lengths are rendered in minutes, never seconds.
"""
import math
from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, List, Optional, Sequence, Tuple

from coaching.strategy_config import (
    SLICK_CLASSES,
    WET_CLASSES,
    StrategyParameters,
    TyreChangeMode,
    admissible_compound_classes,
    calculate_pit_stop_time_with_mode,
)


class TyreFamily(Enum):
    """Tyre family for wetness gating; EITHER is an unclassifiable compound.

    EITHER is admissible in every condition so practice coaching is never
    silently deleted for cars with unrecognised compounds.
    """

    SLICK = "slick"
    WET = "wet"
    EITHER = "either"


# Tokens the renderer switches on; not prose.
RUN_REASON_SEED = "seed"
RUN_REASON_TOPUP = "topup"

_FAMILY_WORDS = {
    TyreFamily.WET: "wets",
    TyreFamily.SLICK: "slicks",
}


def tyre_family(compound_cls: Optional[str]) -> TyreFamily:
    """Place a compound class in a tyre family; raises on an unknown class."""
    if compound_cls is None:
        return TyreFamily.EITHER
    if compound_cls in WET_CLASSES:
        return TyreFamily.WET
    if compound_cls in SLICK_CLASSES:
        return TyreFamily.SLICK
    raise ValueError(
        f"Unknown compound class {compound_cls!r}: it belongs to neither "
        f"WET_CLASSES nor SLICK_CLASSES"
    )


def admissible_families(
    wetness_bucket: int, wetness_percent: Optional[float] = None
) -> FrozenSet[TyreFamily]:
    """Tyre families worth running in the current conditions.

    Derived from strategy_config.admissible_compound_classes so the family and
    class views cannot drift apart. EITHER is always admissible.
    """
    classes = admissible_compound_classes(wetness_bucket, wetness_percent)
    return frozenset({tyre_family(cls) for cls in classes} | {TyreFamily.EITHER})


@dataclass(frozen=True)
class TyreEvidence:
    """How much of a compound's wear model came from laps at this circuit.

    local_weight is the share (0..1) of blended severity from local laps;
    local_stints and local_laps count the stints and clean laps behind it.
    """

    local_weight: float
    local_stints: int
    local_laps: int

    def __post_init__(self) -> None:
        if self.local_stints < 0 or self.local_laps < 0:
            raise ValueError(
                f"local evidence counts cannot be negative, got "
                f"stints={self.local_stints} laps={self.local_laps}"
            )


@dataclass(frozen=True)
class TyreOption:
    """One compound the briefing may talk about, with everything known about it.

    base_lap_seconds is the fuel-free pace ceiling at tyre age 0; fuel_per_lap
    is litres per lap (None when unmeasured); cumulative_loss[n] is seconds lost
    from fresh to tyre age n laps, with index 0 defined as exactly 0.0.
    """

    compound: str
    compound_cls: Optional[str]
    base_lap_seconds: float
    fuel_per_lap: Optional[float]
    cumulative_loss: Tuple[float, ...]
    has_pace_curve: bool
    from_default_shape: bool
    shape_data_weight: float
    # None means nobody can answer (unclassifiable compound), never "no laps".
    local_evidence: Optional[TyreEvidence]

    def __post_init__(self) -> None:
        """Reject a contradictory option at construction; raises rather than clamping."""
        if not math.isfinite(self.base_lap_seconds) or self.base_lap_seconds <= 0:
            raise ValueError(
                f"base_lap_seconds must be a positive number of seconds, got "
                f"{self.base_lap_seconds}"
            )
        if self.fuel_per_lap is not None and self.fuel_per_lap <= 0:
            raise ValueError(
                f"fuel_per_lap must be positive litres or None, got {self.fuel_per_lap}"
            )
        if self.cumulative_loss:
            # Index 0 is no tyre age (zero loss); the planner indexes by lap.
            if self.cumulative_loss[0] != 0.0:
                raise ValueError(
                    f"cumulative_loss[0] must be 0.0 (no age, no loss), got "
                    f"{self.cumulative_loss[0]}"
                )
            for age in range(1, len(self.cumulative_loss)):
                if self.cumulative_loss[age] < self.cumulative_loss[age - 1]:
                    raise ValueError(
                        f"cumulative_loss must be non-decreasing; entry {age} "
                        f"({self.cumulative_loss[age]}) is below entry {age - 1} "
                        f"({self.cumulative_loss[age - 1]})"
                    )

    @property
    def family(self) -> TyreFamily:
        """Derived, never stored: a stored family could contradict the class."""
        return tyre_family(self.compound_cls)

    @property
    def is_prior_only(self) -> bool:
        """True when the shape carries no information from real laps.

        A fitted shape that shrank fully back to its class prior reports
        from_default_shape=False with shape_data_weight=0.0.
        """
        return self.from_default_shape or self.shape_data_weight == 0.0


@dataclass(frozen=True)
class PracticeRun:
    """One run to ask the driver for: this compound, this many laps, this reason."""

    compound: str
    laps: int
    reason: str


@dataclass(frozen=True)
class PracticeRunPlan:
    """Everything the practice briefing has to say, before it is put into words.

    unnamed_families are families worth running with no compound name in the
    history; the briefing names the family ("fit wets") and never invents one.

    length_known records whether the runs were fitted to a real session clock.

    dropped_for_time distinguishes an empty plan emptied by the budget from one
    that had nothing to ask for.
    """

    runs: Tuple[PracticeRun, ...]
    unnamed_families: Tuple[TyreFamily, ...]
    length_known: bool
    prior_only: bool
    dropped_for_time: bool


def plan_practice_runs(
    *,
    wetness_bucket: int,
    wetness_percent: Optional[float],
    options: Sequence[TyreOption],
    session_seconds: Optional[float],
    params: StrategyParameters,
    min_local_stints: int,
    min_local_weight: float,
) -> PracticeRunPlan:
    """Decide which tyres to run in practice, and for how many laps.

    Practice spends the driver's clock on the information the models lack.
    min_local_stints / min_local_weight are passed in to keep this module pure
    and the thresholds aligned with the in-session collection state.

    Args:
        wetness_bucket: 0-3 track wetness bucket.
        wetness_percent: raw 0-100 wetness, or None when unavailable.
        options: every compound with a curve for these conditions.
        session_seconds: practice session length in seconds, None if unknown.
        params: the run-sizing constants.
        min_local_stints: stints of local evidence below which a compound is
            still thin.
        min_local_weight: share of blended severity required from local laps.

    Returns:
        A PracticeRunPlan, possibly empty (a real answer, not a failure).
    """
    families = admissible_families(wetness_bucket, wetness_percent)
    admitted = [option for option in options if option.family in families]

    requested: List[Tuple[TyreOption, PracticeRun]] = []
    for option in admitted:
        run = _run_for_option(option, params, min_local_stints, min_local_weight)
        if run is not None:
            requested.append((option, run))

    requested.sort(key=lambda pair: _run_order_key(pair[0], pair[1], families))

    reference_lap_seconds = _reference_lap_seconds(admitted)
    dropped_for_time = False
    if session_seconds is not None and reference_lap_seconds is not None:
        # Trim before deriving prior_only/dropped_for_time from the plan.
        kept = _fit_runs_to_session(
            requested, session_seconds, reference_lap_seconds, params
        )
        dropped_for_time = len(kept) < len(requested)
        requested = kept
        length_known = True
    else:
        # No clock or no measurable lap: ask for the runs anyway.
        length_known = False

    return PracticeRunPlan(
        runs=tuple(run for _, run in requested),
        unnamed_families=_unnamed_families(admitted, families),
        length_known=length_known,
        prior_only=any(option.is_prior_only for option, _ in requested),
        dropped_for_time=dropped_for_time,
    )


def _run_for_option(
    option: TyreOption,
    params: StrategyParameters,
    min_local_stints: int,
    min_local_weight: float,
) -> Optional[PracticeRun]:
    """How many laps this compound is short of, in order of severity.

    A missing pace curve outranks thin evidence: a seed run buys a model where
    there was none, while a top-up sharpens one that already answers.
    Unclassifiable compounds (local_evidence None) are asked for nothing.
    """
    if not option.has_pace_curve:
        return PracticeRun(
            compound=option.compound,
            laps=params.PRACTICE_RUN_LAPS_SEED,
            reason=RUN_REASON_SEED,
        )

    evidence = option.local_evidence
    if evidence is None:
        return None

    thin = (
        evidence.local_stints < min_local_stints
        or evidence.local_weight < min_local_weight
        or option.is_prior_only
    )
    if not thin:
        return None

    # Too few laps to separate degradation from fuel burn: ask for a full seed.
    laps = (
        params.PRACTICE_RUN_LAPS_SEED
        if evidence.local_laps < params.PRACTICE_RUN_LAPS_SEED
        else params.PRACTICE_RUN_LAPS_TOPUP
    )
    return PracticeRun(compound=option.compound, laps=laps, reason=RUN_REASON_TOPUP)


def _run_order_key(
    option: TyreOption, run: PracticeRun, families: FrozenSet[TyreFamily]
) -> Tuple[int, int, float]:
    """Wet runs first, then the emptiest models, then the quickest tyre.

    Wets lead because a slick cannot be evaluated on a soaked track, while a
    wet run on a drying track still produces data nobody has.
    """
    wet_first = 0 if (TyreFamily.WET in families and option.family is TyreFamily.WET) else 1
    seed_first = 0 if run.reason == RUN_REASON_SEED else 1
    return (wet_first, seed_first, option.base_lap_seconds)


def _reference_lap_seconds(options: Sequence[TyreOption]) -> Optional[float]:
    """The quickest measured lap among the admissible tyres, or None.

    Only options with a pace curve have a measured time; the cold-start prior
    is never used to size the budget.
    """
    measured = [o.base_lap_seconds for o in options if o.has_pace_curve]
    return min(measured) if measured else None


def _fit_runs_to_session(
    requested: List[Tuple[TyreOption, PracticeRun]],
    session_seconds: float,
    reference_lap_seconds: float,
    params: StrategyParameters,
) -> List[Tuple[TyreOption, PracticeRun]]:
    """Trim the plan to the part of the session we are willing to spend.

    Keeps the (option, run) pairing so the briefing reads every fact off the
    runs actually in the plan. Each run pays its own out-lap and in-lap:
    (n + 2) * reference_lap_seconds. Runs are ordered by value; the first that
    overflows is truncated if still useful, and everything after it is dropped.
    """
    budget_seconds = session_seconds * params.PRACTICE_SESSION_USABLE_FRACTION
    kept: List[Tuple[TyreOption, PracticeRun]] = []
    used_seconds = 0.0

    for option, run in requested:
        cost_seconds = (run.laps + 2) * reference_lap_seconds
        if used_seconds + cost_seconds <= budget_seconds:
            kept.append((option, run))
            used_seconds += cost_seconds
            continue

        remaining_seconds = budget_seconds - used_seconds
        truncated_laps = int(math.floor(remaining_seconds / reference_lap_seconds)) - 2
        if truncated_laps >= params.PRACTICE_MIN_USEFUL_RUN_LAPS:
            kept.append(
                (
                    option,
                    PracticeRun(
                        compound=run.compound,
                        laps=truncated_laps,
                        reason=run.reason,
                    ),
                )
            )
        break

    return kept


def _unnamed_families(
    admitted: Sequence[TyreOption], families: FrozenSet[TyreFamily]
) -> Tuple[TyreFamily, ...]:
    """Admissible families for which no compound name exists at all.

    An EITHER-family option suppresses this for every family: an unclassifiable
    compound may be the slick or the wet.
    """
    if any(option.family is TyreFamily.EITHER for option in admitted):
        return ()

    present = {option.family for option in admitted}
    ordered = [TyreFamily.WET, TyreFamily.SLICK]
    return tuple(f for f in ordered if f in families and f not in present)


def render_practice_plan(plan: PracticeRunPlan, params: StrategyParameters) -> str:
    """Compose the whole practice briefing into one string.

    The voice queue is a plain FIFO that re-queues busy messages to the back,
    so a briefing must be a single speak() call. An empty plan is still spoken;
    a plan emptied by the budget says so rather than claiming data is complete.
    """
    sentences: List[str] = []

    if plan.runs:
        sentences.append(f"Practice plan. {_render_runs(plan.runs)}.")

    for family in plan.unnamed_families:
        sentences.append(
            f"We have no {'wet' if family is TyreFamily.WET else 'dry'} running "
            f"here at all. Fit {_FAMILY_WORDS[family]} and give me "
            f"{params.PRACTICE_RUN_LAPS_SEED} laps."
        )

    if not sentences:
        if plan.dropped_for_time:
            return (
                "There is not enough session time here for a useful tyre run. "
                "Practice is yours for setup."
            )
        return "Tyre data here is complete for these conditions. Practice is yours for setup."

    if plan.prior_only:
        sentences.append("That is off our default tyre model, not your data here.")

    return " ".join(sentences)


def _render_runs(runs: Tuple[PracticeRun, ...]) -> str:
    """"8 laps on Medium to seed the model, then 5 on Soft".

    Only the first run carries the full "N laps on X" form; the rest collapse
    to "then N on X".
    """
    first = runs[0]
    head = f"{first.laps} laps on {first.compound}"
    if first.reason == RUN_REASON_SEED:
        head += " to seed the model"
    else:
        head += " to firm up the data"

    tail = [f"then {run.laps} on {run.compound}" for run in runs[1:]]
    return ", ".join([head] + tail)


# --- Qualifying -----------------------------------------------------------
#
# Qualifying has one objective: the quickest single lap. Two shapes are compared:
# several short attempts on fresh rubber with stops between them, or one run to
# the flag; the lower predicted best lap wins.
#
# Units:
#   base_lap_seconds, cumulative_loss[n], every *_seconds  seconds
#   fuel_per_lap, every *_liters, tank_liters              litres
#   FUEL_LAP_TIME_PENALTY_PER_LITER                        per litre
#   flying_laps, flying_index, attempts, lap counts        laps / counts

QUALI_MODE_MULTI = "multi"
QUALI_MODE_FINISH = "finish"

# Integers at or above this are never spoken: see SPOKEN-NUMBER CONTRACT above.
_SPELLED_OUT_DIGIT_THRESHOLD = 1000


@dataclass(frozen=True)
class QualifyingPlan:
    """The qualifying session, decided, before it is put into words.

    mode is QUALI_MODE_MULTI (several short attempts, box between them) or
    QUALI_MODE_FINISH (one set to the flag). attempts is 1 in finish mode.
    best_lap_index is the expected quickest flying lap (1-based within a run).
    session_minutes is carried so the renderer needs no session clock.
    """

    mode: str
    compound: str
    flying_laps: int
    fuel_liters: int
    attempts: int
    best_lap_index: int
    session_minutes: int
    prior_only: bool

    def __post_init__(self) -> None:
        """Reject an incoherent plan at construction; every check is a producer bug."""
        if self.mode not in (QUALI_MODE_MULTI, QUALI_MODE_FINISH):
            raise ValueError(f"Unknown qualifying mode {self.mode!r}")
        if self.flying_laps < 1:
            raise ValueError(
                f"a qualifying plan must contain at least one flying lap, got "
                f"{self.flying_laps}"
            )
        if self.fuel_liters <= 0:
            raise ValueError(f"fuel_liters must be positive, got {self.fuel_liters}")
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {self.attempts}")
        if not 1 <= self.best_lap_index <= self.flying_laps:
            raise ValueError(
                f"best_lap_index {self.best_lap_index} is not one of the "
                f"{self.flying_laps} flying laps in the plan"
            )
        if self.session_minutes < 0:
            raise ValueError(
                f"session_minutes cannot be negative, got {self.session_minutes}"
            )


def plan_qualifying(
    *,
    wetness_bucket: int,
    wetness_percent: Optional[float],
    options: Sequence[TyreOption],
    session_seconds: Optional[float],
    tank_liters: float,
    params: StrategyParameters,
) -> Optional[QualifyingPlan]:
    """Choose the tyre, run length, fuel load and number of runs.

    Args:
        wetness_bucket: 0-3 track wetness bucket.
        wetness_percent: raw 0-100 wetness, or None when unavailable.
        options: every compound with a curve for these conditions.
        session_seconds: qualifying session length in seconds, or None.
        tank_liters: usable fuel capacity in litres.
        params: the run-sizing constants.

    Returns:
        A QualifyingPlan, or None when there is nothing honest to say (no
        session length, no admissible compound with known fuel burn, or a
        session too short for one lap). The caller stays silent on None.

    Raises:
        ValueError: session_seconds <= 0 or tank_liters <= 0.
    """
    if session_seconds is None:
        return None
    if session_seconds <= 0:
        raise ValueError(
            f"session_seconds must be positive seconds or None, got {session_seconds}"
        )
    if tank_liters <= 0:
        raise ValueError(f"tank_liters must be positive litres, got {tank_liters}")

    best = _quickest_admissible(options, wetness_bucket, wetness_percent)
    if best is None:
        return None

    # Fixed one-lap margin to be across the line before the flag.
    usable_seconds = (
        session_seconds - best.base_lap_seconds * params.QUALI_SESSION_END_MARGIN_LAPS
    )
    if usable_seconds <= 0:
        return None

    session_minutes = int(session_seconds // 60)
    multi = _multi_attempt_candidate(
        best, usable_seconds, tank_liters, session_minutes, params
    )
    finish = _run_to_finish_candidate(
        best, usable_seconds, tank_liters, session_minutes, params
    )

    # math.inf marks an unavailable session shape.
    multi_best_seconds = multi[1] if multi is not None else math.inf
    finish_best_seconds = finish[1] if finish is not None else math.inf
    if multi_best_seconds == math.inf and finish_best_seconds == math.inf:
        return None
    return multi[0] if multi_best_seconds < finish_best_seconds else finish[0]


def _quickest_admissible(
    options: Sequence[TyreOption],
    wetness_bucket: int,
    wetness_percent: Optional[float],
    require_fuel_burn: bool = True,
) -> Optional[TyreOption]:
    """The fastest tyre we are allowed to recommend for these conditions.

    Compares compounds on fuel-free pace at tyre age zero. With
    require_fuel_burn, excludes compounds whose fuel burn was never measured.
    """
    families = admissible_families(wetness_bucket, wetness_percent)
    candidates = [
        option
        for option in options
        if option.family in families
        and (option.fuel_per_lap is not None or not require_fuel_burn)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda option: option.base_lap_seconds)


def _fuel_attempt(
    fuel_per_lap: float, flying_laps: int, params: StrategyParameters
) -> int:
    """Litres to load for a run of `flying_laps` flying laps, out/in-lap included."""
    return (
        int(math.ceil(fuel_per_lap * (flying_laps + 2)))
        + params.QUALI_FUEL_RESERVE_LITERS
    )


def _fuel_mean(fuel_start: float, fuel_per_lap: float, flying_index: int) -> float:
    """Litres on board on average during flying lap `flying_index` (1-based).

    The out-lap burns one lap, so flying lap i runs from F - f*i to
    F - f*(i + 1); the mean is F - f*(i + 0.5), matching the fuel correction
    used to fit the pace curves. Raises ValueError if the run has gone dry.
    """
    mean_liters = fuel_start - fuel_per_lap * (flying_index + 0.5)
    if mean_liters < 0:
        raise ValueError(
            f"flying lap {flying_index} runs dry on {fuel_start} liters at "
            f"{fuel_per_lap} liters per lap"
        )
    return mean_liters


def _flying_laps_covered_by(fuel_start: float, fuel_per_lap: float) -> int:
    """How many flying laps a load covers, out-lap and in-lap charged.

    Matches the +2 basis of _fuel_attempt: floor(F/f) - 2.
    """
    return int(math.floor(fuel_start / fuel_per_lap)) - 2


def _lap_time(
    option: TyreOption,
    fuel_start: float,
    flying_index: int,
    params: StrategyParameters,
) -> float:
    """Seconds for flying lap `flying_index` (1-based) of a run started on
    `fuel_start` litres.

    Tyre age at the start of flying lap i is i laps (the out-lap consumed one).
    The warm-up penalty applies to lap 1 only.
    """
    warmup_seconds = (
        params.QUALI_TYRE_WARMUP_PENALTY_SECONDS if flying_index == 1 else 0.0
    )
    degraded_seconds = (
        option.base_lap_seconds + warmup_seconds + option.cumulative_loss[flying_index]
    )
    mean_liters = _fuel_mean(fuel_start, option.fuel_per_lap, flying_index)
    return degraded_seconds * (
        1.0 + params.FUEL_LAP_TIME_PENALTY_PER_LITER * mean_liters
    )


def _out_lap_seconds(
    option: TyreOption, fuel_start: float, params: StrategyParameters
) -> float:
    """Seconds from pit exit to the line, on a full load and cold tyres.

    A multiplicative fraction of the flying lap, not an additive constant.
    """
    mean_liters = fuel_start - option.fuel_per_lap * 0.5
    return (
        option.base_lap_seconds
        * params.QUALI_OUT_LAP_TIME_FRACTION
        * (1.0 + params.FUEL_LAP_TIME_PENALTY_PER_LITER * mean_liters)
    )


def _in_lap_seconds(
    option: TyreOption,
    fuel_start: float,
    flying_laps: int,
    params: StrategyParameters,
) -> float:
    """Seconds from the line to pit entry after `flying_laps` flying laps.

    Only the lift to pit entry; pit-lane transit and the stop are charged
    separately by calculate_pit_stop_time_with_mode.
    """
    mean_liters = fuel_start - option.fuel_per_lap * (flying_laps + 1.5)
    return (
        option.base_lap_seconds
        * params.QUALI_IN_LAP_TIME_FRACTION
        * (1.0 + params.FUEL_LAP_TIME_PENALTY_PER_LITER * mean_liters)
    )


def _attempt_seconds(
    option: TyreOption, flying_laps: int, params: StrategyParameters
) -> float:
    """SECONDS of session clock one whole attempt costs: out, flying, in."""
    fuel_start = _fuel_attempt(option.fuel_per_lap, flying_laps, params)
    return (
        _out_lap_seconds(option, fuel_start, params)
        + sum(
            _lap_time(option, fuel_start, flying_index, params)
            for flying_index in range(1, flying_laps + 1)
        )
        + _in_lap_seconds(option, fuel_start, flying_laps, params)
    )


def _best_flying_lap(
    option: TyreOption,
    fuel_start: float,
    flying_laps: int,
    params: StrategyParameters,
) -> Tuple[float, int]:
    """The quickest lap of a run, as (seconds, 1-based lap index).

    Scans every lap: fitted shapes are piecewise-linear-monotone, so a linear
    closed form would name the wrong lap.
    """
    times = [
        (_lap_time(option, fuel_start, flying_index, params), flying_index)
        for flying_index in range(1, flying_laps + 1)
    ]
    return min(times)


def _best_lap_attempt(
    option: TyreOption, flying_laps: int, params: StrategyParameters
) -> Tuple[float, int]:
    """The quickest lap of an attempt sized for `flying_laps`, and its index."""
    fuel_start = _fuel_attempt(option.fuel_per_lap, flying_laps, params)
    return _best_flying_lap(option, fuel_start, flying_laps, params)


def _feasible_attempts(
    option: TyreOption,
    flying_laps: int,
    usable_seconds: float,
    params: StrategyParameters,
) -> int:
    """How many attempts of this length fit in the session, stops included.

    A attempts need A - 1 stops: you leave the box on the first set and do not
    return after the last. Stop time comes from calculate_pit_stop_time_with_mode.
    """
    fuel_start = _fuel_attempt(option.fuel_per_lap, flying_laps, params)
    attempt_seconds = _attempt_seconds(option, flying_laps, params)
    service_seconds = calculate_pit_stop_time_with_mode(
        fuel_liters=fuel_start,
        tyre_change_mode=TyreChangeMode.FULL_CHANGE,
        is_change_stop=True,
        params=params,
    )

    fitting = 0
    for attempts in range(1, params.QUALI_MAX_ATTEMPTS + 1):
        if attempts * attempt_seconds + (attempts - 1) * service_seconds > usable_seconds:
            break
        fitting = attempts
    return fitting


def _multi_attempt_candidate(
    option: TyreOption,
    usable_seconds: float,
    tank_liters: float,
    session_minutes: int,
    params: StrategyParameters,
) -> Optional[Tuple[QualifyingPlan, float]]:
    """The best "several short runs" plan, with its predicted best lap.

    A run length qualifies only if QUALI_ATTEMPTS_REQUIRED attempts fit;
    otherwise it is a run-to-finish plan wearing a pit stop.
    """
    max_flying = min(
        params.QUALI_MAX_FLYING_LAPS, max(0, len(option.cumulative_loss) - 1)
    )

    best_plan: Optional[QualifyingPlan] = None
    best_seconds = math.inf
    for flying_laps in range(1, max_flying + 1):
        fuel_liters = _fuel_attempt(option.fuel_per_lap, flying_laps, params)
        if fuel_liters > tank_liters:
            continue

        attempts = _feasible_attempts(option, flying_laps, usable_seconds, params)
        if attempts < params.QUALI_ATTEMPTS_REQUIRED:
            continue

        lap_seconds, lap_index = _best_lap_attempt(option, flying_laps, params)
        # Strictly less, so a tie keeps the SHORTER run: same predicted lap,
        # less time on track, more margin against traffic and a red flag.
        if lap_seconds < best_seconds:
            best_seconds = lap_seconds
            best_plan = QualifyingPlan(
                mode=QUALI_MODE_MULTI,
                compound=option.compound,
                flying_laps=flying_laps,
                fuel_liters=fuel_liters,
                attempts=attempts,
                best_lap_index=lap_index,
                session_minutes=session_minutes,
                prior_only=option.is_prior_only,
            )

    return None if best_plan is None else (best_plan, best_seconds)


def _run_to_finish_candidate(
    option: TyreOption,
    usable_seconds: float,
    tank_liters: float,
    session_minutes: int,
    params: StrategyParameters,
) -> Optional[Tuple[QualifyingPlan, float]]:
    """The "one set, run it to the flag" plan, with its predicted best lap.

    Scans down from the longest feasible run and returns the first length whose
    load still completes it. A downward search rather than fixed-point iteration
    because fuel buys laps while costing lap time, so iteration can oscillate.
    """
    lap_cap = min(
        max(0, len(option.cumulative_loss) - 1),
        int(math.floor(usable_seconds / option.base_lap_seconds)),
    )

    for candidate_laps in range(lap_cap, 0, -1):
        fuel_liters = min(
            _fuel_attempt(option.fuel_per_lap, candidate_laps, params),
            int(math.floor(tank_liters)),
        )
        if (
            _laps_before_the_flag(
                option, fuel_liters, lap_cap, usable_seconds, params
            )
            >= candidate_laps
        ):
            flying_laps = candidate_laps
            break
    else:
        return None

    lap_seconds, lap_index = _best_flying_lap(
        option, fuel_liters, flying_laps, params
    )
    plan = QualifyingPlan(
        mode=QUALI_MODE_FINISH,
        compound=option.compound,
        flying_laps=flying_laps,
        fuel_liters=fuel_liters,
        attempts=1,
        best_lap_index=lap_index,
        session_minutes=session_minutes,
        prior_only=option.is_prior_only,
    )
    return plan, lap_seconds


def _laps_before_the_flag(
    option: TyreOption,
    fuel_liters: int,
    lap_cap: int,
    usable_seconds: float,
    params: StrategyParameters,
) -> int:
    """How many flying laps this load completes before the session ends.

    A lap counts only if the driver can still get back to the box after it.
    """
    elapsed_seconds = _out_lap_seconds(option, fuel_liters, params)
    completed = 0

    fuelled_laps = _flying_laps_covered_by(fuel_liters, option.fuel_per_lap)
    for flying_index in range(1, min(lap_cap, fuelled_laps) + 1):
        lap_seconds = _lap_time(option, fuel_liters, flying_index, params)
        in_lap_seconds = _in_lap_seconds(option, fuel_liters, flying_index, params)
        if elapsed_seconds + lap_seconds + in_lap_seconds > usable_seconds:
            break
        elapsed_seconds += lap_seconds
        completed = flying_index

    return completed


def render_qualifying_plan(plan: QualifyingPlan, params: StrategyParameters) -> str:
    """Compose the whole qualifying briefing into one string.

    One speak() call avoids the voice queue reordering halves of the briefing.
    Multi-attempt plans give garage instructions; finish plans name the lap to
    expect the best time on.
    """
    laps_word = "lap" if plan.flying_laps == 1 else "laps"

    if plan.mode == QUALI_MODE_MULTI:
        message = (
            f"Qualifying plan. Quickest tyre is {plan.compound}. "
            f"Run {plan.flying_laps} flying {laps_word} then box for new tyres "
            f"and a splash of fuel. Carry {plan.fuel_liters} liters each attempt. "
            f"{plan.attempts} runs fit {_spoken_session_length(plan)}; "
            f"we need {params.QUALI_ATTEMPTS_REQUIRED}."
        )
    else:
        message = (
            f"Qualifying plan. Quickest tyre is {plan.compound}. Run it to the flag "
            f"on one set: about {plan.flying_laps} flying {laps_word}, "
            f"load {plan.fuel_liters} liters. "
            f"Your best lap should come around lap {plan.best_lap_index}."
        )

    if plan.prior_only:
        message += " That is off our default tyre model, not your data here."
    return message


def render_unsized_qualifying_tyre(
    *,
    wetness_bucket: int,
    wetness_percent: Optional[float],
    options: Sequence[TyreOption],
) -> Optional[str]:
    """Name the tyre when the session length will not arrive, or None.

    The tyre choice is an argmin over fuel-free pace and needs no clock; the
    session length can stay None for a whole session if the REST server is off.
    Returns None only when no admissible compound has a pace curve.
    """
    best = _quickest_admissible(
        options, wetness_bucket, wetness_percent, require_fuel_burn=False
    )
    if best is None:
        return None
    message = (
        f"Qualifying plan. Quickest tyre is {best.compound}. "
        "Session length not known yet. I will size the run when I have it."
    )
    if best.is_prior_only:
        message += " That is off our default tyre model, not your data here."
    return message


def _spoken_session_length(plan: QualifyingPlan) -> str:
    """"the 30 minutes", or "the session" when the number is unspeakable.

    Keeps the module's spoken-number contract for any session_minutes.
    """
    if plan.session_minutes < _SPELLED_OUT_DIGIT_THRESHOLD:
        return f"the {plan.session_minutes} minutes"
    return "the session"


# --- Race-path wording -------------------------------------------------
#
# Covers the two moments the optimiser's grid instruction cannot be given: no
# lap history survives the weather filter, or the weather moves mid-plan.


def render_no_race_data(
    *, wetness_bucket: int, wetness_percent: Optional[float]
) -> str:
    """What to start on when no stored lap matches today's conditions.

    Names the tyre family and fuel posture, never a compound (no sim API
    enumerates the car's tyre menu). The damp band renders "wets": the
    survivable error.
    """
    families = admissible_families(wetness_bucket, wetness_percent)
    word = _FAMILY_WORDS[TyreFamily.WET if TyreFamily.WET in families else TyreFamily.SLICK]
    return (
        f"No race data for these conditions. Start on {word}, minimum fuel for "
        "a short first stint, and I will build the plan from live laps."
    )


def render_unknown_degradation(
    *, fuel_liters: int, compound: str, race_laps: int
) -> str:
    """The grid call when fuel is known but the stop count is not.

    Gives the full-race load and refuses the stop count out loud, rather than
    quoting a short first stint the driver was never told when to end.
    """
    if fuel_liters <= 0:
        raise ValueError(f"fuel_liters must be > 0, got {fuel_liters}")
    if race_laps <= 0:
        raise ValueError(f"race_laps must be > 0, got {race_laps}")
    return (
        f"LOAD {fuel_liters} LITER OF FUEL AND START WITH {compound} TIRES. "
        f"That is {race_laps} laps, the full race. Unable to estimate stops: "
        "not enough tyre wear data. Watch your pace and call your own stop."
    )


def render_conditions_change(*, current_family: TyreFamily) -> str:
    """The one mid-race instruction a weather change produces: box for the other tyre.

    Derived from the tyre on the car after it failed the weather gate.
    Raises ValueError for TyreFamily.EITHER, which always passes the gate.
    """
    if current_family is TyreFamily.SLICK:
        return "Conditions changed. Box for wet tyres."
    if current_family is TyreFamily.WET:
        return "Conditions changed. Box for dry tyres."
    raise ValueError(
        "render_conditions_change called for an unclassifiable compound, which "
        "is admissible in every condition and can never fail the weather gate"
    )


# --- The box call ------------------------------------------------------
#
# The two-lap warning stays bare; the this-lap call carries the service list
# because it is the last moment the driver can still change it.

BOX_THIS_LAP = "Box box this lap."
BOX_IN_TWO_LAPS = "Box in two laps."


@dataclass(frozen=True)
class PitService:
    """What the crew is being asked to do at the stop the driver is boxing for.

    Raises ValueError on a negative fuel figure or a non-positive target.
    """

    change_tyres: bool
    add_liters: int
    target_liters: int

    def __post_init__(self) -> None:
        if self.add_liters < 0:
            raise ValueError(f"add_liters must be >= 0, got {self.add_liters}")
        if self.target_liters <= 0:
            raise ValueError(
                f"target_liters must be > 0, got {self.target_liters}"
            )


def render_box_call(service: Optional[PitService]) -> str:
    """The box-this-lap call, with the service reminder when one can be built.

    One speak() call avoids the voice queue reordering halves. A four-figure
    fuel load is dropped under the spoken-number contract.
    """
    if service is None:
        return BOX_THIS_LAP
    tyres = "New tyres." if service.change_tyres else "Stay on these tyres."
    if (
        service.add_liters >= _SPELLED_OUT_DIGIT_THRESHOLD
        or service.target_liters >= _SPELLED_OUT_DIGIT_THRESHOLD
    ):
        return f"{BOX_THIS_LAP} {tyres}"
    if service.add_liters == 0:
        return f"{BOX_THIS_LAP} {tyres} No fuel."
    return (
        f"{BOX_THIS_LAP} {tyres} "
        f"Load {service.add_liters} liters, to {service.target_liters}."
    )
