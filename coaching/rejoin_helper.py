# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
import math
import logging
from enum import Enum
from typing import Optional, Tuple, TYPE_CHECKING
from models.session import TelemetrySession
from models.telemetry import PlayerTelemetry
from models.track import SegmentedTrack, SegmentedLap, SegmentSample
from coaching.coach_base import ICoachBase, CoachLapSnapshot
from models.events import TyreChangeInfo
from voice.voice_client import VoiceClient

if TYPE_CHECKING:
    from models.track import SectorBenchmark, PlayerTelemetryLap
    from game_monitor.tracking.driver_registry import DriverRegistry

logger = logging.getLogger(__name__)


class RejoinState(Enum):
    """Where the driver is in a rejoin. Only the transitions in
    ``RejoinHelper._advance`` are legal; nothing else moves between states."""

    ROLLING = "rolling"   # initial: up to pace, nothing to coach
    CRASHED = "crashed"   # off pace and pointing the wrong way, but nobody near
    HOLD = "hold"         # traffic closing; the driver was told to wait
    GO = "go"             # window open; the driver was told to launch


class RejoinHelper(ICoachBase):
    """Rejoin traffic calls as a four-state machine: ROLLING -> CRASHED -> HOLD -> GO.

    "Go go go!" releases a preceding hold; CRASHED requires off pace and not
    aligned with the track direction.
    """

    CRASH_ANGLE_THRESHOLD_RAD = math.radians(30)
    SPEED_DIFF_THRESHOLD_KPH = 35.0
    # Traffic inside this window is a threat: it is what puts the driver on
    # hold, and the hold is released once the nearest car is further out.
    CLEAR_GAP_SECONDS = 4.0
    # Re-holding an already-launching driver uses a tighter window than the
    # release, so a car sitting near the boundary cannot ping-pong the driver
    # between "Go" and "Hold" once per monitor tick.
    REHOLD_GAP_SECONDS = 3.0
    # Cars slower than this are not closing the gap; ignore them as threats.
    APPROACH_MIN_SPEED_KPH = 5.0
    REJOIN_MONITOR_THRESHOLD_SECONDS = 1.0

    HOLD_MESSAGE = "Hold, hold!"
    GO_MESSAGE = "Go go go!"
    REHOLD_MESSAGE = "Wait! Car coming!"

    def __init__(self, voice_client: VoiceClient):
        self.voice = voice_client
        self.state = RejoinState.ROLLING
        self.last_gap_check_time = 0.0

    def on_session_change(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        self._reset_state()

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        pass

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        pass

    def before_graphic_update(
        self,
        track_info: SegmentedTrack,
        laps: CoachLapSnapshot,
        drivers: DriverRegistry,
        player: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: Optional[PlayerTelemetryLap],
        current_session: TelemetrySession,
    ) -> None:
        pass

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:

        if not track_info.reference_lap:
            return

        if player.is_in_pit:
            self._reset_state()
            return

        if not drivers.player_has_reached_timed_track():
            return

        off_pace = self._is_off_pace(track_info, player)
        if off_pace is None:
            # No reference speed here: nothing can be judged, so hold the
            # current state rather than guess the driver back up to pace.
            return

        if not off_pace:
            self._reset_state()
            return

        now = player.session_time_s
        if (
            self.state is not RejoinState.ROLLING
            and now - self.last_gap_check_time < self.REJOIN_MONITOR_THRESHOLD_SECONDS
        ):
            return
        self.last_gap_check_time = now

        self._advance(track_info, player, drivers)

    def on_sector_change(
        self,
        track_info: SegmentedTrack,
        benchmark: SectorBenchmark,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        return

    def on_player_lap_completed(
        self,
        track_info: SegmentedTrack,
        last_lap: SegmentedLap,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        last_lap_telemetry: PlayerTelemetryLap,
        current_session: TelemetrySession,
    ) -> None:
        pass

    def on_pit_entry(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        is_teleport: bool,
    ) -> None:
        self._reset_state()

    def on_pit_exit(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
    ) -> None:
        self._reset_state()

    def on_session_end(self, session_info: TelemetrySession, track_info: SegmentedTrack, previous_session_info: Optional[TelemetrySession] = None) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        """Back to the initial state. Silent: the driver is up to speed (or has
        gone to the pits), which needs no call."""
        if self.state is not RejoinState.ROLLING:
            logger.info("RejoinHelper: %s -> ROLLING (rejoin over).", self.state.name)
        self.state = RejoinState.ROLLING

    def _advance(self, track_info: SegmentedTrack, player: PlayerTelemetry, drivers: DriverRegistry) -> None:
        """One tick of the machine, with the driver known to be off the pace.

        Transitions cascade within the tick; HOLD and GO cannot chain."""
        while self._step(track_info, player, drivers):
            pass

    def _step(self, track_info: SegmentedTrack, player: PlayerTelemetry, drivers: DriverRegistry) -> bool:
        """Apply at most one legal transition. True when the state moved."""
        before = self.state
        eta = self._nearest_approaching_eta(track_info, player, drivers)

        if self.state is RejoinState.ROLLING:
            # Slow *and* not pointing down the road: a crash, not a bad lap.
            if not self._is_aligned_with_track(track_info, player):
                self._enter(RejoinState.CRASHED, eta)

        elif self.state is RejoinState.CRASHED:
            if eta is not None and eta <= self.CLEAR_GAP_SECONDS:
                self._enter(RejoinState.HOLD, eta, self.HOLD_MESSAGE)

        elif self.state is RejoinState.HOLD:
            if eta is None or eta > self.CLEAR_GAP_SECONDS:
                self._enter(RejoinState.GO, eta, self.GO_MESSAGE)

        elif self.state is RejoinState.GO:
            # Still off the pace with fresh traffic arriving: the launch never
            # happened, so put the driver back on hold before it is collected.
            if eta is not None and eta <= self.REHOLD_GAP_SECONDS:
                self._enter(RejoinState.HOLD, eta, self.REHOLD_MESSAGE)

        return self.state is not before

    def _enter(self, state: RejoinState, eta: Optional[float], message: Optional[str] = None) -> None:
        logger.info(
            "RejoinHelper: %s -> %s (nearest approaching eta=%s s).",
            self.state.name,
            state.name,
            "none" if eta is None else f"{eta:.1f}",
        )
        self.state = state
        if message:
            self.voice.speak(message)

    def _is_off_pace(self, track_info: SegmentedTrack, player: PlayerTelemetry) -> Optional[bool]:
        """True when more than SPEED_DIFF_THRESHOLD_KPH below reference; None if no reference."""
        reference_lap = track_info.reference_lap
        if not reference_lap:
            return None
        segment = reference_lap.get_segment(player)
        if not segment or segment.speed is None:
            return None
        return player.speed_kph < (segment.speed - self.SPEED_DIFF_THRESHOLD_KPH)

    def _is_aligned_with_track(self, track_info: SegmentedTrack, player: PlayerTelemetry) -> bool:
        """True when heading is within CRASH_ANGLE_THRESHOLD_RAD of local track direction.

        Unknown geometry or heading resolves to False (treat as crashed)."""
        reference_lap = track_info.reference_lap
        if not reference_lap:
            return False
        segment = reference_lap.get_segment(player)
        if not segment:
            return False
        seg_dir = self._segment_direction_xz(segment)
        if seg_dir is None:
            return False
        sx, sz = seg_dir
        hx, hz = player.heading_x, player.heading_z
        if hx is None or hz is None:  # frame without heading telemetry
            return False
        h_mag = math.hypot(hx, hz)
        if h_mag <= 0.0:
            return False
        cos_theta = (hx * sx + hz * sz) / (h_mag * math.hypot(sx, sz))
        cos_theta = max(-1.0, min(1.0, cos_theta))
        return math.acos(cos_theta) <= self.CRASH_ANGLE_THRESHOLD_RAD

    def _nearest_approaching_eta(
        self, track_info: SegmentedTrack, player: PlayerTelemetry, drivers: DriverRegistry
    ) -> Optional[float]:
        """Seconds until the closest approaching car reaches the player, or None.

        Cars slower than APPROACH_MIN_SPEED_KPH are ignored."""
        layout_length = track_info.layoutLength
        player_dist = player.lap_distance_meters
        nearest_eta: Optional[float] = None
        for driver in drivers.values():
            if driver.is_player or driver.speed_kph < self.APPROACH_MIN_SPEED_KPH:
                continue
            gap_m = player_dist - driver.lap_distance_meters
            if gap_m < 0:
                gap_m += layout_length
            eta = gap_m / (driver.speed_kph / 3.6)
            if nearest_eta is None or eta < nearest_eta:
                nearest_eta = eta
        return nearest_eta

    @staticmethod
    def _segment_direction_xz(segment: SegmentSample) -> Optional[Tuple[float, float]]:
        """Local track direction (dx, dz) to the next segment, or None if unavailable."""
        next_seg = segment.next_segment
        if not next_seg or not segment.position or not next_seg.position:
            return None
        sx = next_seg.position.x - segment.position.x
        sz = next_seg.position.z - segment.position.z
        if math.hypot(sx, sz) <= 0.0:
            return None
        return sx, sz
