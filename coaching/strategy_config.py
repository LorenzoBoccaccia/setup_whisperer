# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Strategy parameters for pit planning and race strategy."""
from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, Optional


class TyreChangeMode(str, Enum):
    """Tyre change strategy modes for pit stops."""
    FULL_CHANGE = "full_change"  # Change all 4 tyres every pit stop
    EVERY_OTHER_STOP = "every_other_stop"  # Change all 4 tyres every other pit stop


@dataclass(frozen=True)
class StrategyParameters:
    """Configuration parameters for race strategy planning."""
    
    FUEL_LAP_TIME_PENALTY_PER_LITER: float = 0.0001

    PIT_STOP_LANE_SECONDS: float = 55.0

    PIT_STOP_TYRE_CHANGE_SECONDS: float = 20.0
    
    # Fueling rate: liters per second (time = fuel_liters / rate)
    PIT_STOP_FUEL_RATE_LITERS_PER_SECOND: float = 2.6
    
    # Tyre performance threshold for "good" performance (98% = 2% slower than best)
    TYRE_PERFORMANCE_TARGET_GOOD: float = 0.98
    
    # Tyre performance threshold for "risk" performance (95% = 5% slower than best)
    TYRE_PERFORMANCE_TARGET_RISK: float = 0.95

    # Qualifying fractions below are assumptions, not measurements: pit-lane laps
    # are not stored in lap models. Tune here.

    # Out-lap costs 135% of a flying lap (pit exit plus tyre and brake warm-up).
    QUALI_OUT_LAP_TIME_FRACTION: float = 1.35

    # In-lap costs 120% of a flying lap (lift to pit entry only; pit-lane transit
    # is charged separately by calculate_pit_stop_time_with_mode).
    QUALI_IN_LAP_TIME_FRACTION: float = 1.20

    # Lap-one tyre warm-up penalty; without it the model always picks one flying lap.
    QUALI_TYRE_WARMUP_PENALTY_SECONDS: float = 0.60

    # Fixed one-lap margin to be across the line before the flag.
    QUALI_SESSION_END_MARGIN_LAPS: float = 1.0

    QUALI_MAX_FLYING_LAPS: int = 5
    QUALI_ATTEMPTS_REQUIRED: int = 3
    QUALI_MAX_ATTEMPTS: int = 4
    QUALI_FUEL_RESERVE_LITERS: int = 1

    # A compound with no pace curve at all needs a run long enough to fit one.
    PRACTICE_RUN_LAPS_SEED: int = 8
    # A compound that has a curve but thin evidence only needs a top-up.
    PRACTICE_RUN_LAPS_TOPUP: int = 5
    # Shorter than this and the run cannot produce a fit at all, so asking for
    # it wastes the driver's session. Kept equal to frontier_fit.MIN_LAPS_FOR_FIT.
    PRACTICE_MIN_USEFUL_RUN_LAPS: int = 4
    # Practice is also setup time. We plan against 80% of the clock so the
    # briefing never fills the session with our own data-collection errands.
    PRACTICE_SESSION_USABLE_FRACTION: float = 0.8

    # Formation lap and return to the box burn fuel counted in no lap; fraction is measured.
    CONTINGENCY_LAP_FUEL_FRACTION: float = 0.5


def calculate_pit_stop_time_with_mode(
    fuel_liters: float,
    tyre_change_mode: TyreChangeMode,
    is_change_stop: bool,
    params: StrategyParameters
) -> float:
    """Pit stop time in seconds: fuel time + tyre time + pit-lane time.

    FULL_CHANGE charges tyre time every stop; EVERY_OTHER_STOP charges it only on
    ``is_change_stop``. Raises ValueError on negative fuel or unknown mode.
    """
    if fuel_liters < 0:
        raise ValueError(f"fuel_liters must be >= 0, got {fuel_liters}")
    
    fuel_time = fuel_liters / params.PIT_STOP_FUEL_RATE_LITERS_PER_SECOND
    
    if tyre_change_mode == TyreChangeMode.FULL_CHANGE:
        tyre_time = params.PIT_STOP_TYRE_CHANGE_SECONDS
    elif tyre_change_mode == TyreChangeMode.EVERY_OTHER_STOP:
        tyre_time = params.PIT_STOP_TYRE_CHANGE_SECONDS if is_change_stop else 0.0
    else:
        raise ValueError(f"Unknown tyre_change_mode: {tyre_change_mode}")
    
    pit_lane_time = params.PIT_STOP_LANE_SECONDS
    return fuel_time + tyre_time + pit_lane_time


@dataclass(frozen=True)
class FuelContingency:
    """Laps a race plan must fuel for but will never race (formation and return to box)."""

    formation_laps: float = 0.0
    return_to_box_laps: float = 0.0

    def __post_init__(self) -> None:
        if self.formation_laps < 0:
            raise ValueError(f"formation_laps must be >= 0, got {self.formation_laps}")
        if self.return_to_box_laps < 0:
            raise ValueError(
                f"return_to_box_laps must be >= 0, got {self.return_to_box_laps}"
            )

    def liters(
        self, fuel_per_lap: float, contingency_laps: float, params: StrategyParameters
    ) -> float:
        """LITRES for `contingency_laps` of this contingency at `fuel_per_lap`."""
        if fuel_per_lap < 0:
            raise ValueError(f"fuel_per_lap must be >= 0, got {fuel_per_lap}")
        return fuel_per_lap * contingency_laps * params.CONTINGENCY_LAP_FUEL_FRACTION


# On the grid both laps are still ahead of the driver.
GRID_CONTINGENCY = FuelContingency(formation_laps=1.0, return_to_box_laps=1.0)

# Under way, the formation lap is already burned; the return to box is still ahead.
IN_RACE_CONTINGENCY = FuelContingency(formation_laps=0.0, return_to_box_laps=1.0)

# Offline what-if analysis (app.py) plans no real out-lap or in-lap.
NO_CONTINGENCY = FuelContingency()


# Partition of canonical.compound_class() output: wet-weather vs slick classes.
# Their union must equal compound_class()'s full range (pinned by test).
WET_CLASSES: FrozenSet[str] = frozenset({"wet", "inter"})
SLICK_CLASSES: FrozenSet[str] = frozenset({"soft", "medium", "hard", "dry"})


# Elapsed session-clock grace (seconds) still counted as "the start" for the grid
# setup instruction. Covers a formation lap while distinguishing a mid-race join.
SESSION_START_GRACE_SECONDS: float = 120.0

# Wetness bucket 0 is too coarse for damp conditions (e.g. 25-30% reads as dry).
# Within the damp band the gate admits both wet and slick families for a back-to-back
# test. Upper edge matches the top of WETNESS_BUCKETS[1] (pinned by test).
DAMP_BAND_MIN_PERCENT: float = 15.0
DAMP_BAND_MAX_PERCENT: float = 50.0


def admissible_compound_classes(
    wetness_bucket: int, wetness_percent: Optional[float] = None
) -> FrozenSet[str]:
    """Compound classes admissible in the current conditions; single weather gate.

    ``wetness_percent`` (0-100) is preferred and resolves the damp band; when None,
    falls back to the wetness bucket alone. Raises ValueError on out-of-range input.
    """
    if wetness_bucket < 0 or wetness_bucket > 3:
        raise ValueError(f"wetness_bucket must be in range 0-3, got {wetness_bucket}")

    if wetness_percent is not None:
        if wetness_percent < 0 or wetness_percent > 100:
            raise ValueError(
                f"wetness_percent must be in range 0-100, got {wetness_percent}"
            )
        if wetness_percent < DAMP_BAND_MIN_PERCENT:
            return SLICK_CLASSES
        if wetness_percent <= DAMP_BAND_MAX_PERCENT:
            return SLICK_CLASSES | WET_CLASSES
        return WET_CLASSES

    if wetness_bucket == 0:
        return SLICK_CLASSES
    if wetness_bucket == 1:
        return SLICK_CLASSES | WET_CLASSES
    return WET_CLASSES


DEFAULT_STRATEGY_PARAMETERS = StrategyParameters()
