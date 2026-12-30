# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where the car's aero stalls over a lap, estimated per the sim's available data.

From loads (AC, LMU): fit whole-car load against weight, g-forces and speed^2 * aero
over front ride height and rake on calm stretches. From compression (ACC): assume a
stall past the class's suspension-travel marks. Per lap; kerbs and bumps excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np

from models.core.aero_stall_source import AeroStallFromCompression, AeroStallFromLoads, AeroStallSource
from models.telemetry import PlayerTelemetryLap

MIN_SPEED_KPH = 100.0
SMOOTHING_S = 0.25
CALM_BIN_M = 10.0
CALM_ROUGH = 3.0
CALM_RATE_WINDOW_S = 0.1
MIN_FIT_FRAMES = 500
# Edges (g of weight shift) of bands over which unexplained load is measured.
SHIFT_BANDS_G = (0.3, 0.6, 0.9, 1.2, 1.6)
MIN_BAND_FRAMES = 50
# An axle under this share of its lap-median load is off the ground.
OFF_GROUND_LOAD_SHARE = 0.1
# Aero map over front ride height and rake: Gaussian bumps (step, width in mm),
# kept where supported; map read on MAP_STEP_MM nodes.
MAP_BUMP_STEP_MM = (4.0, 6.0)
MAP_BUMP_WIDTH_MM = (4.0, 6.0)
MIN_BUMP_SUPPORT_S = 0.25
MAP_STEP_MM = 2.0
MIN_MAP_SUPPORT_S = 0.5
# A stall: air takes more than STALL_LOAD_SHARE of car load off against normal,
# STALL_SIGMAS of map error clear.
STALL_LOAD_SHARE = 0.02
STALL_SIGMAS = 3.0

FRONT_WHEELS, REAR_WHEELS = [0, 1], [2, 3]


@dataclass(frozen=True)
class LapMotion:
    """One lap's moments: seconds, m/s, g, road climb sine (+ uphill), pitch rad
    (+ nose up), distance/travel m, corner loads N (NaN if unpublished), ride height mm.

    ``frame_moment`` maps each frame to its moment (repeated timestamps share one).
    """

    time_s: np.ndarray
    speed_ms: np.ndarray
    longitudinal_g: np.ndarray
    lateral_g: np.ndarray
    vertical_g: np.ndarray
    climb: np.ndarray
    pitch_rad: np.ndarray
    distance_m: np.ndarray
    travel_m: np.ndarray
    load_n: np.ndarray
    ride_height_mm: np.ndarray
    frame_moment: np.ndarray

    @classmethod
    def of(cls, lap: PlayerTelemetryLap) -> Optional["LapMotion"]:
        """The lap's motion, or None when its frames carry no vertical g, as a lap from storage does not."""
        columns = lap.frame_columns()
        if np.isnan(columns["vertical_g"]).all():
            return None
        motion = {
            "time_s": columns["session_time_s"],
            "speed_ms": columns["speed_kph"] / 3.6,
            "longitudinal_g": columns["longitudinal_g"],
            "lateral_g": columns["lateral_g"],
            "vertical_g": columns["vertical_g"],
            "climb": path_climb(np.column_stack([columns["velocity_x"], columns["velocity_y"], columns["velocity_z"]])),
            "pitch_rad": columns["pitch_rad"],
            "distance_m": columns["lap_distance_meters"],
            "travel_m": columns["wheels.suspension_travel_mm"] / 1000.0,
            "ride_height_mm": np.column_stack([columns["ride_height_front_mm"], columns["ride_height_rear_mm"]]),
        }
        for name, values in motion.items():
            if np.isnan(values).any():
                raise ValueError(f"{name} is missing from some frames of lap {lap.lap_number}")
        moves_on = np.concatenate([[True], np.diff(motion["time_s"]) > 0])
        return cls(
            **{name: values[moves_on] for name, values in motion.items()},
            load_n=columns["wheels.load_n"][moves_on],
            frame_moment=np.cumsum(moves_on) - 1,
        )

    @property
    def at_speed(self) -> np.ndarray:
        return self.speed_ms * 3.6 >= MIN_SPEED_KPH

    @property
    def rake_mm(self) -> np.ndarray:
        """Rear minus front ride height, + nose down."""
        return self.ride_height_mm[:, 1] - self.ride_height_mm[:, 0]

    @property
    def road_vertical_g(self) -> np.ndarray:
        """Vertical g along the road's normal, correcting body-pitch lean from vertical g."""
        return self.vertical_g + self.longitudinal_g * (self.pitch_rad - np.arcsin(self.climb))

    @property
    def weight_shift_g(self) -> np.ndarray:
        """Weight shift between axles in g (+ rearward), smoothed: longitudinal g + climb."""
        return self.smoothed(self.longitudinal_g + self.climb)

    @property
    def off_ground(self) -> np.ndarray:
        """Per moment (n x 2): above MIN_SPEED_KPH, axle load under OFF_GROUND_LOAD_SHARE of lap median."""
        axles = np.column_stack([self.load_n[:, FRONT_WHEELS].sum(1), self.load_n[:, REAR_WHEELS].sum(1)])
        return self.at_speed[:, None] & (axles < OFF_GROUND_LOAD_SHARE * np.median(axles, axis=0))

    @property
    def moment_s(self) -> np.ndarray:
        """How long each moment lasts: until the next one, the last as long as the one before it."""
        return np.diff(self.time_s, append=2 * self.time_s[-1] - self.time_s[-2])

    @property
    def calm(self) -> np.ndarray:
        """Moments where wheel motion stays below CALM_ROUGH times the lap median (no kerb/bump)."""
        rate = _time_mean(self.time_s, np.abs(np.gradient(self.travel_m, self.time_s, axis=0)).sum(1), CALM_RATE_WINDOW_S)
        stretch = ((self.distance_m - self.distance_m.min()) // CALM_BIN_M).astype(int)
        peak = np.zeros(stretch.max() + 1)
        np.maximum.at(peak, stretch, rate)
        return ~(peak > CALM_ROUGH * np.median(peak))[stretch]

    def smoothed(self, values: np.ndarray) -> np.ndarray:
        return _time_mean(self.time_s, values, SMOOTHING_S)


def path_climb(velocity: np.ndarray) -> np.ndarray:
    """The sine of the path's slope, + uphill, from world velocity (n x 3, y up); 0 at a standstill."""
    speed = np.linalg.norm(velocity, axis=1)
    return np.divide(velocity[:, 1], speed, out=np.zeros(len(velocity)), where=speed > 0)


def _time_mean(time_s: np.ndarray, values: np.ndarray, window_s: float) -> np.ndarray:
    total = np.concatenate([[0.0], np.cumsum(values)])
    first = np.searchsorted(time_s, time_s - window_s / 2, side="left")
    last = np.searchsorted(time_s, time_s + window_s / 2, side="right")
    return (total[last] - total[first]) / (last - first)


def _nodes(values: np.ndarray, step_mm: float) -> np.ndarray:
    """`step_mm` apart across all the values."""
    return np.arange(np.floor(values.min() / step_mm) * step_mm, values.max() + step_mm, step_mm)


def _closeness(front_mm: np.ndarray, rake_mm: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Per point and centre (n x k): Gaussian exponent, MAP_BUMP_WIDTH_MM wide in front/rake."""
    return -0.5 * (
        ((front_mm[:, None] - centres[:, 0]) / MAP_BUMP_WIDTH_MM[0]) ** 2
        + ((rake_mm[:, None] - centres[:, 1]) / MAP_BUMP_WIDTH_MM[1]) ** 2
    )


def _blurred(counts: np.ndarray, axis: int, width_mm: float) -> np.ndarray:
    """Spread counts along one axis by an unscaled Gaussian ``width_mm`` wide."""
    reach = int(np.ceil(3 * width_mm / MAP_STEP_MM))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) * MAP_STEP_MM / width_mm) ** 2)
    return np.apply_along_axis(lambda line: np.convolve(line, kernel)[reach : reach + line.size], axis, counts)


@dataclass(frozen=True)
class _Support:
    """Seconds near each MAP_STEP_MM node of front ride height and rake (rows by rake)."""

    front_mm: np.ndarray
    rake_mm: np.ndarray
    seconds: np.ndarray

    @classmethod
    def of(cls, front_mm: np.ndarray, rake_mm: np.ndarray, frame_s: float) -> "_Support":
        front_nodes, rake_nodes = _nodes(front_mm, MAP_STEP_MM), _nodes(rake_mm, MAP_STEP_MM)
        edges = [np.append(nodes, nodes[-1] + MAP_STEP_MM) - MAP_STEP_MM / 2 for nodes in (rake_nodes, front_nodes)]
        counts, _, _ = np.histogram2d(rake_mm, front_mm, bins=edges)
        spread = _blurred(_blurred(counts, 1, MAP_BUMP_WIDTH_MM[0]), 0, MAP_BUMP_WIDTH_MM[1])
        return cls(front_mm=front_nodes, rake_mm=rake_nodes, seconds=spread * frame_s)

    def at(self, front_mm: np.ndarray, rake_mm: np.ndarray) -> np.ndarray:
        """The seconds at each point's nearest node; none beyond the nodes."""
        column = np.rint((front_mm - self.front_mm[0]) / MAP_STEP_MM).astype(int)
        row = np.rint((rake_mm - self.rake_mm[0]) / MAP_STEP_MM).astype(int)
        inside = (column >= 0) & (column < self.front_mm.size) & (row >= 0) & (row < self.rake_mm.size)
        seconds = self.seconds[np.clip(row, 0, self.rake_mm.size - 1), np.clip(column, 0, self.front_mm.size - 1)]
        return np.where(inside, seconds, 0.0)


@dataclass(frozen=True)
class _Bumps:
    """Gaussian bumps over front ride height and rake, scaled to sum to one at every point."""

    centres: np.ndarray

    @classmethod
    def over(cls, support: _Support) -> "_Bumps":
        """MAP_BUMP_STEP_MM apart across the supported span, keeping those with MIN_BUMP_SUPPORT_S of frames near."""
        grid = np.array([
            (front, rake)
            for rake in _nodes(support.rake_mm, MAP_BUMP_STEP_MM[1])
            for front in _nodes(support.front_mm, MAP_BUMP_STEP_MM[0])
        ])
        return cls(centres=grid[support.at(grid[:, 0], grid[:, 1]) >= MIN_BUMP_SUPPORT_S])

    def at(self, front_mm: np.ndarray, rake_mm: np.ndarray) -> np.ndarray:
        """Each bump's share of each point (n x k)."""
        exponent = _closeness(front_mm, rake_mm, self.centres)
        near = np.exp(exponent - exponent.max(1, keepdims=True))
        return near / near.sum(1, keepdims=True)


@dataclass(frozen=True)
class _MapFit:
    """What the fit found: the car's weight at 1 g (N), each bump's aero per speed^2, and their covariance."""

    weight_n: float
    value: np.ndarray
    covariance: np.ndarray


@dataclass(frozen=True)
class AeroMap:
    """The car's aero over front ride height and rake for one lap.

    Per node (rows by rake): aero per speed^2 and standard error (NaN unsupported),
    plus the normal coefficient (lap median at speed) and weight. Negative = lift.
    """

    front_mm: np.ndarray
    rake_mm: np.ndarray
    coefficient: np.ndarray
    error: np.ndarray
    normal: float
    weight_n: float

    @classmethod
    def of(cls, fit: _MapFit, bumps: _Bumps, support: _Support, mapped_shares: np.ndarray) -> "AeroMap":
        """Map the fitted bumps on supported nodes (MIN_MAP_SUPPORT_S); normal is mapped-frame median."""
        node_front, node_rake = (grid.ravel() for grid in np.meshgrid(support.front_mm, support.rake_mm))
        shares = bumps.at(node_front, node_rake)
        supported = support.seconds.ravel() >= MIN_MAP_SUPPORT_S
        spread = np.einsum("ij,jk,ik->i", shares, fit.covariance, shares)
        shape = support.seconds.shape
        return cls(
            front_mm=support.front_mm,
            rake_mm=support.rake_mm,
            coefficient=np.where(supported, shares @ fit.value, np.nan).reshape(shape),
            error=np.where(supported, np.sqrt(np.maximum(spread, 0.0)), np.nan).reshape(shape),
            normal=float(np.median(mapped_shares @ fit.value)),
            weight_n=fit.weight_n,
        )

    def downforce_lost(self, front_mm: np.ndarray, rake_mm: np.ndarray) -> np.ndarray:
        """Per moment: share of normal downforce lost (+ lost, - gained), NaN off map."""
        return (self.normal - self._at(self.coefficient, front_mm, rake_mm)) / abs(self.normal)

    def stalled(self, front_mm: np.ndarray, rake_mm: np.ndarray, speed_ms: np.ndarray) -> np.ndarray:
        """Per moment: load lost exceeds STALL_LOAD_SHARE and STALL_SIGMAS of node error."""
        lost = self.normal - self._at(self.coefficient, front_mm, rake_mm)
        clear = lost > STALL_SIGMAS * self._at(self.error, front_mm, rake_mm)
        load_share = lost * speed_ms**2 / (self.weight_n + self.normal * speed_ms**2)
        return clear & (load_share > STALL_LOAD_SHARE)

    def _at(self, grid: np.ndarray, front_mm: np.ndarray, rake_mm: np.ndarray) -> np.ndarray:
        """The grid's value at each moment's nearest node; NaN off the map."""
        column = np.rint((front_mm - self.front_mm[0]) / MAP_STEP_MM).astype(int)
        row = np.rint((rake_mm - self.rake_mm[0]) / MAP_STEP_MM).astype(int)
        inside = (column >= 0) & (column < self.front_mm.size) & (row >= 0) & (row < self.rake_mm.size)
        values = grid[np.clip(row, 0, self.rake_mm.size - 1), np.clip(column, 0, self.front_mm.size - 1)]
        return np.where(inside, values, np.nan)


def _aero_loss_lines(seconds: float, how: str) -> List[str]:
    """The sector's aero loss line, none for a loss too short to show at the line's tenth of a second."""
    shown = f"{seconds:.1f}"
    return [] if float(shown) == 0.0 else [f"Aero loss: for {shown}s the car {how}"]


def _seconds_per_frame(seconds: np.ndarray, frame_moment: np.ndarray) -> np.ndarray:
    """Each moment's seconds on the lap's frames; a moment the lap read more than once splits them between its frames."""
    return seconds[frame_moment] / np.bincount(frame_moment)[frame_moment]


@dataclass(frozen=True)
class MappedStalls:
    """Per frame: downforce lost (NaN off map), stalled flag, axle off-ground (n x 2), seconds per frame."""

    load_name: str
    downforce_lost: np.ndarray
    stalled: np.ndarray
    off_ground: np.ndarray
    seconds: np.ndarray

    @property
    def legend(self) -> str:
        return (
            f"  Aero loss: seconds in the sector above {MIN_SPEED_KPH:.0f} km/h the car spent where this lap's aero map "
            f"shows the air taking more than {STALL_LOAD_SHARE:.0%} of the car's load (its weight plus its normal "
            "downforce at that speed) - downforce falling, or lift growing, against its normal - clear of the map's "
            "noise; with the most it lost there, as a share of its normal downforce (for a car the air lifts, the lift "
            "gained as a share of its normal lift). The map is this lap's aero over front ride height and rake (rear "
            f"minus front ride height, + nose down): the car's {self.load_name} beyond what its weight, g-forces and the "
            "road's slope account for, per speed squared, fitted on the stretches without kerbs or bumps; a stall "
            "region counts wherever the car goes there, kerbs and bumps included. How it splits between the axles is "
            "not read. A sector without the line had none.\n"
            "  Front / Rear Axle Off The Ground: seconds in the sector above "
            f"{MIN_SPEED_KPH:.0f} km/h that axle's {self.load_name} was under {OFF_GROUND_LOAD_SHARE:.0%} of its usual "
            "over the lap - the axle in the air, which no aero is read for."
        )

    def sector_lines(self, positions: Sequence[int]) -> List[str]:
        """Aero-loss lines for these frames: stall duration/max loss, then off-ground durations."""
        positions = np.asarray(positions, dtype=int)
        lines = []
        stalled = positions[self.stalled[positions]]
        if stalled.size:
            lines.extend(_aero_loss_lines(
                self.seconds[stalled].sum(), f"was losing up to {self.downforce_lost[stalled].max():.0%} of its downforce"
            ))
        for column, label in enumerate(("Front", "Rear")):
            lifted = positions[self.off_ground[positions, column]]
            if lifted.size:
                lines.append(f"{label} Axle Off The Ground: {self.seconds[lifted].sum():.2f} s")
        return lines

    def on_frames(self, frame_moment: np.ndarray) -> "MappedStalls":
        return MappedStalls(
            load_name=self.load_name,
            downforce_lost=self.downforce_lost[frame_moment],
            stalled=self.stalled[frame_moment],
            off_ground=self.off_ground[frame_moment],
            seconds=_seconds_per_frame(self.seconds, frame_moment),
        )


@dataclass(frozen=True)
class CompressionStalls:
    """Per frame: assumed stalled, seconds per frame, and the class's travel marks (mm)."""

    stalled: np.ndarray
    seconds: np.ndarray
    front_mm: float
    rear_mm: float

    @property
    def legend(self) -> str:
        return (
            f"  Aero loss: seconds in the sector above {MIN_SPEED_KPH:.0f} km/h the car is assumed to have lost its aero, "
            f"not measured: an axle's mean suspension travel was past {self.front_mm:.0f} mm front or "
            f"{self.rear_mm:.0f} mm rear, the marks for this car's class. A sector without the line had none."
        )

    def sector_lines(self, positions: Sequence[int]) -> List[str]:
        stalled = np.asarray(positions, dtype=int)[self.stalled[list(positions)]]
        return _aero_loss_lines(self.seconds[stalled].sum(), "rode past its stall marks")

    def on_frames(self, frame_moment: np.ndarray) -> "CompressionStalls":
        return CompressionStalls(
            stalled=self.stalled[frame_moment], seconds=_seconds_per_frame(self.seconds, frame_moment),
            front_mm=self.front_mm, rear_mm=self.rear_mm,
        )


AeroEstimate = Union[MappedStalls, CompressionStalls]


@dataclass(frozen=True)
class _FlatFit:
    """One-aero-coefficient lap fit: aero beyond mechanical terms and unexplained load (N)."""

    aero_n: np.ndarray
    unexplained_n: np.ndarray

    @classmethod
    def of(cls, load_n: np.ndarray, mechanical: np.ndarray, speed_ms: np.ndarray, fitted: np.ndarray) -> "_FlatFit":
        """The load fitted on the `fitted` frames as the mechanical terms plus speed^2 times one aero coefficient."""
        design = np.column_stack([mechanical, speed_ms**2])
        coefficients, *_ = np.linalg.lstsq(design[fitted], load_n[fitted], rcond=None)
        return cls(aero_n=load_n - mechanical @ coefficients[:-1], unexplained_n=load_n - design @ coefficients)

    def prior_spread(self, speed_ms: np.ndarray, mapped: np.ndarray) -> float:
        """Allowed aero/speed^2 deviation over the map: |lap median| plus its standard error."""
        per_speed_squared = (self.aero_n / speed_ms**2)[mapped]
        return float(abs(np.median(per_speed_squared)) + np.std(per_speed_squared) / np.sqrt(per_speed_squared.size))


def _map_fit(
    load_n: np.ndarray, mechanical: np.ndarray, noise_n: np.ndarray, aero_rows: np.ndarray, fitted: np.ndarray,
    prior_spread: float, frame_s: float,
) -> _MapFit:
    """Solve load = mechanical terms + aero_rows . bumps with noise weighting and prior ties.

    Bumps are tied to their mean by ``prior_spread``; returns weight, values, covariance."""
    reading = np.sqrt(max(1.0, SMOOTHING_S / frame_s))
    rows = aero_rows[fitted]
    terms, bumps = mechanical.shape[1], rows.shape[1]
    ties = np.hstack([np.zeros((bumps, terms)), (np.eye(bumps) - 1.0 / bumps) / prior_spread])
    design = np.vstack([np.hstack([mechanical[fitted], rows]) / (noise_n[fitted, None] * reading), ties])
    target = np.concatenate([load_n[fitted] / (noise_n[fitted] * reading), np.zeros(bumps)])
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    covariance = np.linalg.pinv(design.T @ design)
    return _MapFit(weight_n=float(solution[0]), value=solution[terms:], covariance=covariance[terms:, terms:])


def _unexplained_at_shift(unexplained_n: np.ndarray, shift_g: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    """Unexplained-load spread per frame in its SHIFT_BANDS_G band (monotone from lighter bands)."""
    band = np.searchsorted(SHIFT_BANDS_G, np.abs(shift_g))
    spread = np.zeros(len(SHIFT_BANDS_G) + 1)
    for index in range(spread.size):
        within = unexplained_n[fitted & (band == index)]
        if within.size >= MIN_BAND_FRAMES:
            spread[index] = np.std(within)
    return np.maximum.accumulate(spread)[band]


@dataclass(frozen=True)
class LapAero:
    """One lap's aero map, smoothed speed, grounded mask, and off-ground flags."""

    map: AeroMap
    speed_ms: np.ndarray
    grounded: np.ndarray
    off_ground: np.ndarray


def lap_aero(motion: LapMotion, source: AeroStallFromLoads) -> Optional[LapAero]:
    """Fit the car's aero map from lap loads; None with too few calm, grounded frames."""
    if np.isnan(motion.load_n).any():
        raise ValueError("a load-based aero estimate needs every corner's load on every frame")
    off_ground = motion.off_ground
    grounded = motion.smoothed(off_ground.any(1).astype(float)) == 0.0
    fitted = motion.calm & grounded & (motion.speed_ms > 10.0)
    mapped = fitted & motion.at_speed
    if fitted.sum() < MIN_FIT_FRAMES or not mapped.any():
        return None
    speed = motion.smoothed(motion.speed_ms)
    weight = 1.0 + motion.smoothed(motion.road_vertical_g)
    lateral = motion.smoothed(motion.lateral_g) ** 2
    shift = motion.weight_shift_g
    load = motion.smoothed(motion.load_n.sum(1))
    mechanical = np.column_stack([weight, lateral] if source.whole_contact_force else [weight, shift, lateral])
    flat = _FlatFit.of(load, mechanical, speed, fitted)
    frame_s = float(np.median(np.diff(motion.time_s)))
    front_mm, rake_mm = motion.ride_height_mm[:, 0], motion.rake_mm
    support = _Support.of(front_mm[mapped], rake_mm[mapped], frame_s)
    bumps = _Bumps.over(support)
    shares = bumps.at(front_mm, rake_mm)
    fit = _map_fit(
        load, mechanical, _unexplained_at_shift(flat.unexplained_n, shift, fitted), shares * speed[:, None] ** 2, fitted,
        flat.prior_spread(speed, mapped), frame_s,
    )
    return LapAero(map=AeroMap.of(fit, bumps, support, shares[mapped]), speed_ms=speed, grounded=grounded, off_ground=off_ground)


def mapped_stalls(motion: LapMotion, source: AeroStallFromLoads) -> Optional[MappedStalls]:
    """The lap's stalls from its aero map; None when it cannot be mapped."""
    aero = lap_aero(motion, source)
    return None if aero is None else stalls_on_map(motion, aero, source.load_name)


def stalls_on_map(motion: LapMotion, aero: LapAero, load_name: str) -> MappedStalls:
    """Per moment: downforce lost and stalled (above MIN_SPEED_KPH, both axles grounded)."""
    front, rake = motion.ride_height_mm[:, 0], motion.rake_mm
    return MappedStalls(
        load_name=load_name,
        downforce_lost=aero.map.downforce_lost(front, rake),
        stalled=motion.at_speed & aero.grounded & aero.map.stalled(front, rake, aero.speed_ms),
        off_ground=aero.off_ground,
        seconds=motion.moment_s,
    )


def stalls_from_compression(motion: LapMotion, front_mm: float, rear_mm: float) -> CompressionStalls:
    """Either axle's mean suspension travel past its mark, at speed."""
    past = [
        motion.travel_m[:, wheels].mean(1) * 1000.0 >= mark
        for wheels, mark in ((FRONT_WHEELS, front_mm), (REAR_WHEELS, rear_mm))
    ]
    return CompressionStalls(
        stalled=motion.at_speed & (past[0] | past[1]), seconds=motion.moment_s, front_mm=front_mm, rear_mm=rear_mm
    )


def estimate(lap: PlayerTelemetryLap, source: Optional[AeroStallSource]) -> Optional[AeroEstimate]:
    """Per frame, the lap's aero estimate as its sim allows; None when unavailable."""
    if source is None:
        return None
    motion = LapMotion.of(lap)
    if motion is None:
        return None
    if isinstance(source, AeroStallFromLoads):
        estimated = mapped_stalls(motion, source)
    elif isinstance(source, AeroStallFromCompression):
        marks = source.marks_for(lap.frames[0].class_label)
        estimated = None if marks is None else stalls_from_compression(motion, *marks)
    else:
        raise TypeError(f"unknown aero stall source {type(source).__name__}")
    return None if estimated is None else estimated.on_frames(motion.frame_moment)
