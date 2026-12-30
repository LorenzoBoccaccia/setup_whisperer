# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Accounts for the footer strip's lap delta: measured corner runs versus forecast straights.

Records each sequence as shown and, at lap end, splits the delta by what measured
it and checks each straight forecast against what its stretch actually cost.
"""

import logging
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from models.track.constants import SEGMENT_LENGTH
from ui.segment_delta_report import SegmentDeltaReport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StraightCheck:
    """A projection held against what the stretch it spoke for really cost."""

    first_segment: int
    last_segment: int
    projected_s: float
    measured_s: Optional[float]

    @property
    def error_s(self) -> Optional[float]:
        if self.measured_s is None:
            return None
        return self.projected_s - self.measured_s


@dataclass(frozen=True)
class LapDeltaAccount:
    """A lap's delta split into measured runs, projected straights, and uncovered time."""

    measured_s: float
    projected_s: float
    uncovered_s: float
    lap_delta_s: float
    sequences: int
    segments_measured: int
    segments_projected: int
    segments_total: int
    straights: Tuple[StraightCheck, ...]

    @property
    def segments_uncovered(self) -> int:
        return self.segments_total - self.segments_measured - self.segments_projected

    @property
    def projection_error_s(self) -> float:
        """Time the forecasts missed, over the stretches that can be checked."""
        return sum(
            check.error_s for check in self.straights if check.error_s is not None
        )


class LapDeltaLedger:
    """The record of what the strip showed over one lap; a fresh ledger is minted per lap."""

    def __init__(
        self,
        segment_count: int,
        cumulative_delta: Callable[[int], Optional[float]],
    ):
        if segment_count < 0:
            raise ValueError(f"Invalid segment count: {segment_count}")
        self._segment_count = segment_count
        self._cumulative_delta = cumulative_delta
        self._sequences: List[SegmentDeltaReport] = []

    def record(self, report: SegmentDeltaReport) -> None:
        """Log a sequence at the moment the strip starts showing it."""
        self._sequences.append(report)
        logger.info(
            "Delta strip: segments %d-%d shown %+.3fs [%s]%s, running delta %+.3fs",
            report.sector_start_segment,
            report.last_segment,
            report.runs_delta_s,
            ", ".join(f"{run.mark} {run.delta_s:+.3f}" for run in report.runs),
            (
                f", straight {report.straight.first_segment}-"
                f"{report.straight.last_segment} projected "
                f"{report.straight.delta_s:+.3f}"
                if report.straight
                else ""
            ),
            report.end_delta_s,
        )

    def account(self, lap_delta_s: float) -> Optional[LapDeltaAccount]:
        """Split the finished lap's delta by what accounted for each stretch; None when nothing was shown."""
        if not self._sequences:
            return None

        last = self._sequences[-1]
        straights = tuple(
            self._check(report, lap_delta_s if report is last else None)
            for report in self._sequences
            if report.straight
        )
        measured_s = sum(report.runs_delta_s for report in self._sequences)
        projected_s = sum(check.projected_s for check in straights)
        account = LapDeltaAccount(
            measured_s=measured_s,
            projected_s=projected_s,
            uncovered_s=lap_delta_s - measured_s - self._covered_by_straights(straights),
            lap_delta_s=lap_delta_s,
            sequences=len(self._sequences),
            segments_measured=sum(
                report.last_segment - report.sector_start_segment + 1
                for report in self._sequences
            ),
            segments_projected=sum(self._span_length(check) for check in straights),
            segments_total=self._segment_count,
            straights=straights,
        )
        self._log(account)
        return account

    def _check(
        self, report: SegmentDeltaReport, lap_delta_s: Optional[float]
    ) -> StraightCheck:
        """One projection against the running delta over the same stretch.

        ``lap_delta_s`` is passed for the lap's last sequence only, whose straight
        runs to the line however far ahead it was projected.
        """
        straight = report.straight
        end_delta = self._cumulative_delta(straight.last_segment)
        if end_delta is None or straight.last_segment < straight.first_segment:
            end_delta = lap_delta_s
        measured = None if end_delta is None else end_delta - report.end_delta_s
        return StraightCheck(
            first_segment=straight.first_segment,
            last_segment=straight.last_segment,
            projected_s=straight.delta_s,
            measured_s=measured,
        )

    def _covered_by_straights(self, straights: Tuple[StraightCheck, ...]) -> float:
        """What the projected stretches really cost; unmeasurable ones are credited their forecast."""
        return sum(
            check.measured_s if check.measured_s is not None else check.projected_s
            for check in straights
        )

    def _span_length(self, check: StraightCheck) -> int:
        """Segments of this lap the straight covers, clipped at the line."""
        if check.last_segment < check.first_segment:
            return self._segment_count - check.first_segment
        return check.last_segment - check.first_segment + 1

    def _log(self, account: LapDeltaAccount) -> None:
        for check in account.straights:
            logger.info(
                "Straight check: segments %d-%d projected %+.3fs, measured %s, off %s",
                check.first_segment,
                check.last_segment,
                check.projected_s,
                f"{check.measured_s:+.3f}s" if check.measured_s is not None else "n/a",
                f"{check.error_s:+.3f}s" if check.error_s is not None else "n/a",
            )
        logger.info(
            "Lap delta accounting: measured %+.3fs over %d sequences (%d segments, %dm); "
            "projected %+.3fs over %d straights (%d segments, %dm), off %+.3fs; "
            "uncovered %+.3fs over %d segments (%dm); lap delta %+.3fs",
            account.measured_s,
            account.sequences,
            account.segments_measured,
            account.segments_measured * SEGMENT_LENGTH,
            account.projected_s,
            len(account.straights),
            account.segments_projected,
            account.segments_projected * SEGMENT_LENGTH,
            account.projection_error_s,
            account.uncovered_s,
            account.segments_uncovered,
            account.segments_uncovered * SEGMENT_LENGTH,
            account.lap_delta_s,
        )
