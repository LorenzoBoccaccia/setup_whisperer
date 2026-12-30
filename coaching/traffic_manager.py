# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
import dataclasses
import json
import logging
import math
import time
from typing import Dict, List, Optional, TYPE_CHECKING
from models.session import TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap
from models.events import TyreChangeInfo
from models.track import SectorBenchmark, SegmentedLap, SegmentedTrack
from voice.voice_client import VoiceClient
from coaching.coach_base import ICoachBase, CoachLapSnapshot
from coaching.traffic_manager_helpers import (
    _announce_incidents,
    _announce_transitions,
    _distance_delta_m,
    _lane_from_offset,
    _lap_time_seconds,
    _lateral_offset_m,
    _predict_intercept,
    _prune_announced_behind_player,
    _prune_announced_incidents,
    _segment_elapsed_seconds,
    _velocity_alignment_deg,
)

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

logger = logging.getLogger(__name__)


class TrafficCoach(ICoachBase):
    LANE_SIDE_THRESHOLD_METERS = 3.0
    LANE_HYSTERESIS_METERS = 1.0
    KPH_TO_MPS = 1.0 / 3.6
    ZERO_SPEED_KPH = 0.5
    ZERO_VELOCITY_ALIGNMENT_DEG = 180.0
    CRASH_SPEED_DELTA_KPH = 30.0
    CRASH_ALIGNMENT_THRESHOLD_DEG = 30.0
    CRASH_ANNOUNCEMENT_MAX_SECONDS = 3.0
    THREAT_WINDOW_MIN_SECONDS = 1.0
    CRASH_THREAT_WINDOW_SECONDS = 5.0
    MAX_INTERCEPT_WINDOW_SECONDS = 5.0
    TRAFFIC_GOOD = "good"
    TRAFFIC_CRASHED = "crashed"
    INCIDENT_SEPARATION_SECONDS = 1.0
    CRASH_ALERT_COOLDOWN_SECONDS = 10.0
    CRASH_REPEAT_COOLDOWN_SECONDS = 10.0
    CRASH_SPACING_COOLDOWN_SECONDS = 2.0
    STILL_THERE_GUARD_COOLDOWN_SECONDS = 4.0
    STILL_THERE_WINDOW_SECONDS = 6.0

    def __init__(self, voice: VoiceClient):
        self._voice = voice
        self.last_alert = ""
        self.last_alert_time = 0
        self.alert_history = {}
        self.crashed_cars: List[dict] = []
        # Per-id debounce state: {driver_id: classification}; ids only.
        self._announced_state: Dict[str, str] = {}
        # Last spoken plan, one entry per incident (driver_ids, recommendation);
        # matching a rebuilt plan against it turns a moved hazard into a correction.
        self._announced_incidents: List[dict] = []
        # Per-id lane classification carried between frames, so the hysteresis
        # in _lane_from_offset has a previous lane to hold on to.
        self._lane_state: Dict[str, str] = {}
        self._current_compound: Optional[str] = None

    def on_session_change(
        self,
        session_info: TelemetrySession,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[TelemetrySession] = None,
    ) -> None:
        self.clear_caches()
        self._current_compound = None

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        return

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        if not change.compound:
            raise ValueError("TrafficCoach: tyre compound missing")
        self._current_compound = change.compound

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
        if not drivers:
            return
        if player is None:
            return
        self.analyze_traffic(
            laps.reference_lap,
            laps.reference_lap,
            drivers,
            player,
            current_session,
        )

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        return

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
        if not last_lap_telemetry.is_valid:
            return
        return

    def clear_caches(self) -> None:
        self.last_alert = ""
        self.last_alert_time = 0
        self.alert_history.clear()
        self.crashed_cars = []
        self._announced_state.clear()
        self._announced_incidents.clear()
        self._lane_state.clear()

    def _log_telemetry(
        self,
        context: str,
        player: DriverTelemetry,
        drivers: DriverRegistry,
    ) -> None:
        payload = {
            "player": dataclasses.asdict(player),
            "drivers": [dataclasses.asdict(driver) for driver in drivers.values()],
        }
        logger.info(
            "traffic_telemetry context=%s data=%s",
            context,
            json.dumps(payload, sort_keys=True, default=str),
        )

    def _pos(self, obj: DriverTelemetry):
        if obj.position_x is not None and obj.position_z is not None:
            return obj.position_x, obj.position_z
        raise AttributeError(f"Missing position data on driver telemetry driver={obj.driver_id}")

    def _segment_vectors(self, segment) -> tuple[float, float, float, float]:
        nx = segment.normal_dx
        nz = segment.normal_dz
        normal_len = math.hypot(nx, nz)
        if normal_len == 0:
            raise ValueError(f"Missing track normal data segment={segment.index}")
        nx /= normal_len
        nz /= normal_len
        return -nz, nx, nx, nz

    def _side_label(self, side: str, use_inside_outside: bool, turn_direction: int) -> str:
        return "left" if side == "left" else "right"
        
    def _turn_direction_from_benchmark(self, benchmark: SectorBenchmark) -> int:
        if benchmark.first_max_rot is None or benchmark.first_max_rot.angle is None:
            return 0
        if benchmark.first_max_rot.angle > 0:
            return 1
        if benchmark.first_max_rot.angle < 0:
            return -1
        return 0

    def analyze_traffic(
        self,
        track: Optional[SegmentedLap],
        reference_lap: Optional[SegmentedLap],
        drivers: DriverRegistry,
        pd: DriverTelemetry,
        session_info=None,
    ):
        if not drivers:
            return
        if not pd:
            return
        if not drivers.player_has_reached_timed_track():
            return
        if track and track.populated:
            self.crash_warning(track, reference_lap, drivers, pd, session_info)

    def debounced_alert(
        self,
        message: str,
        cache: bool = False,
        context: Optional[str] = None,
        driver_id: Optional[str] = None,
        urgent: bool = False,
    ) -> bool:
        """Speak unless a cooldown says otherwise.

        An urgent call skips the repeat cooldowns but still respects the
        spacing cooldown.
        """
        timestamp = time.time()
        last_message_time = self.alert_history.get(message)
        if last_message_time is not None and not urgent:
            if (timestamp - last_message_time) < self.CRASH_ALERT_COOLDOWN_SECONDS:
                logger.debug(
                    "traffic_decision suppressed reason=cooldown driver_id=%s message=%s elapsed=%.2f",
                    driver_id,
                    message,
                    timestamp - last_message_time,
                )
                return False
        if self.last_alert == message and not urgent:
            if (timestamp - self.last_alert_time) < self.CRASH_REPEAT_COOLDOWN_SECONDS:
                logger.debug(
                    "traffic_decision suppressed reason=crash_repeat driver_id=%s message=%s elapsed=%.2f",
                    driver_id,
                    message,
                    timestamp - self.last_alert_time,
                )
                return False
        else:
            if (timestamp - self.last_alert_time) < self.CRASH_SPACING_COOLDOWN_SECONDS:
                logger.debug(
                    "traffic_decision suppressed reason=crash_spacing driver_id=%s message=%s elapsed=%.2f",
                    driver_id,
                    message,
                    timestamp - self.last_alert_time,
                )
                return False
        text = self._get_alert_text(message, timestamp, driver_id)
        if text is None:
            return False
        self.last_alert = message
        self.last_alert_time = timestamp
        self.alert_history[message] = timestamp
        if context:
            logger.info("traffic_decision %s driver_id=%s message=%s", context, driver_id, message)
        logger.info("traffic_utterance driver_id=%s text=%s", driver_id, text)
        self._voice.alert(text, cacheable=cache)
        return True

    def _get_alert_text(self, message: str, timestamp: float, driver_id: Optional[str]) -> Optional[str]:
        """Determine the text to speak, using 'Still there.' for repeated side warnings."""
        is_side_warning = message in ["Car left.", "Car right."]
        is_same_message = message == self.last_alert
        elapsed = timestamp - self.last_alert_time
        
        if is_side_warning and is_same_message and elapsed < self.STILL_THERE_WINDOW_SECONDS:
            if elapsed < self.STILL_THERE_GUARD_COOLDOWN_SECONDS:
                logger.debug(
                    "traffic_decision suppressed reason=still_there_guard driver_id=%s message=%s elapsed=%.2f",
                    driver_id,
                    message,
                    elapsed,
                )
                return None
            return "Still there."
        return message

    def crash_warning(
        self,
        track: SegmentedLap,
        reference_lap: Optional[SegmentedLap],
        drivers: DriverRegistry,
        pd: DriverTelemetry,
        session_info=None,
    ):
        if pd.is_in_pit:
            return

        if not track or not track.populated:
            return
        if reference_lap is None or not reference_lap.populated:
            raise ValueError("TrafficCoach: reference lap required for traffic warning")

        self._update_traffic_threats(track, reference_lap, drivers, pd)

    def _update_traffic_threats(
        self,
        track: SegmentedLap,
        reference_lap: SegmentedLap,
        drivers: DriverRegistry,
        pd: DriverTelemetry,
    ) -> None:
        """Time-windowed traffic detection and callouts based on reference lap timing."""
        player_segment_index = drivers.get_driver_segment(pd.driver_id)
        if player_segment_index >= len(reference_lap.segments):
            raise ValueError(
                f"Missing player segment for traffic warning driver={pd.driver_id} "
                f"segment_index={player_segment_index}"
            )
        player_segment = reference_lap.segments[player_segment_index]
        lap_time = _lap_time_seconds(reference_lap)
        player_time = _segment_elapsed_seconds(player_segment)
        if player_segment.speed is None:
            raise ValueError(f"Missing reference segment speed for player driver={pd.driver_id}")
        if pd.speed_kph is None:
            raise ValueError(f"Missing player speed for traffic warning driver={pd.driver_id}")
        time_by_segment = {}
        crash_threat_segments = []
        segment = player_segment
        visited = 0
        while visited < len(reference_lap.segments):
            delta = _segment_elapsed_seconds(segment) - player_time
            if delta < 0:
                delta += lap_time
            if delta > self.CRASH_THREAT_WINDOW_SECONDS:
                break
            time_by_segment[segment.index] = delta
            if self.THREAT_WINDOW_MIN_SECONDS < delta <= self.CRASH_THREAT_WINDOW_SECONDS:
                crash_threat_segments.append(segment.index)
            segment = segment.next_segment
            if segment is None:
                raise ValueError(
                    f"Missing segment link for traffic window segment={player_segment.index}"
                )
            visited += 1

        candidate_drivers = []
        candidate_segments = {}
        if crash_threat_segments:
            lookahead_segments = max(10, int((pd.speed_kph * self.KPH_TO_MPS) * 4.0 / 10.0))
            segment_count = len(reference_lap.segments)
            if lookahead_segments >= segment_count:
                lookahead_segments = segment_count - 1
            if lookahead_segments > 0:
                start_index = player_segment_index
                end_index = (player_segment_index + lookahead_segments) % segment_count
                crash_threat_set = set(crash_threat_segments)
                for dd in drivers.get_between_segments(start_index, end_index):
                    if dd.is_player:
                        continue
                    segment_index = drivers.get_driver_segment(dd.driver_id)
                    if crash_threat_set and segment_index not in crash_threat_set:
                        continue
                    if dd.driver_id in candidate_segments:
                        continue
                    candidate_segments[dd.driver_id] = reference_lap.segments[segment_index]
                    candidate_drivers.append(dd)

        self.crashed_cars = []

        crash_candidates = []
        # Rebuilt from this frame's candidates, so a car that leaves the window
        # forgets its held lane instead of accumulating in the coach forever.
        lane_state: Dict[str, str] = {}
        for dd in candidate_drivers:
            dd_segment = candidate_segments.get(dd.driver_id)
            if dd_segment is None:
                raise ValueError(f"Missing segment data for traffic warning driver={dd.driver_id}")
            if _distance_delta_m(track.layoutLength, dd.lap_distance_meters, pd.lap_distance_meters) <= 0:
                continue
            if dd.is_in_pit:
                continue
            if dd_segment.speed is None:
                raise ValueError(
                    f"Missing reference segment speed for traffic warning driver={dd.driver_id} "
                    f"segment={dd_segment.index}"
                )
            if dd.speed_kph is None:
                raise ValueError(f"Missing driver speed for traffic warning driver={dd.driver_id}")

            alignment_deg = _velocity_alignment_deg(
                dd_segment,
                dd,
                self._segment_vectors,
                self.ZERO_VELOCITY_ALIGNMENT_DEG,
            )
            offset_m = _lateral_offset_m(dd_segment, dd, self._pos, self._segment_vectors)
            lane = _lane_from_offset(
                offset_m,
                self.LANE_SIDE_THRESHOLD_METERS,
                self._lane_state.get(dd.driver_id),
                self.LANE_HYSTERESIS_METERS,
            )
            lane_state[dd.driver_id] = lane

            speed_delta_kph = dd_segment.speed - dd.speed_kph
            is_crashed = (
                speed_delta_kph >= self.CRASH_SPEED_DELTA_KPH
                or alignment_deg > self.CRASH_ALIGNMENT_THRESHOLD_DEG
            )

            if is_crashed:
                classification = self.TRAFFIC_CRASHED
            else:
                classification = self.TRAFFIC_GOOD

            entry = {
                "driver": dd,
                "driver_id": dd.driver_id,
                "segment": dd_segment,
                "lane": lane,
                "alignment_deg": alignment_deg,
                "speed_delta": speed_delta_kph,
                "offset_m": offset_m,
                "classification": classification,
                "is_crashed": is_crashed,
            }
            if classification == self.TRAFFIC_CRASHED:
                crash_candidates.append(entry)

        for entry in crash_candidates:
            intercept = _predict_intercept(
                entry,
                reference_lap,
                time_by_segment,
                player_time,
                lap_time,
                self.MAX_INTERCEPT_WINDOW_SECONDS,
                self.ZERO_SPEED_KPH,
                self.KPH_TO_MPS,
                self.CRASH_ALIGNMENT_THRESHOLD_DEG,
                SegmentedTrack.SEGMENT_LENGTH,
                self._segment_vectors,
                self.ZERO_VELOCITY_ALIGNMENT_DEG,
            )
            if not intercept:
                continue
            if intercept["time"] > self.CRASH_ANNOUNCEMENT_MAX_SECONDS:
                continue
            entry["intercept_segment"] = intercept["segment"]
            entry["intercept_time"] = intercept["time"]
            self.crashed_cars.append(entry)

        self._lane_state = lane_state

        _prune_announced_behind_player(
            self._announced_state,
            drivers,
            track.layoutLength,
            pd.lap_distance_meters,
        )
        current_state_by_id = {
            entry["driver_id"]: entry["classification"] for entry in self.crashed_cars
        }
        _announce_transitions(
            self._announced_state,
            current_state_by_id,
            self.TRAFFIC_CRASHED,
            self.debounced_alert,
        )
        _prune_announced_incidents(self._announced_incidents, self._announced_state)
        _announce_incidents(
            self.crashed_cars,
            reference_lap,
            self._turn_direction_from_benchmark,
            self._side_label,
            self.debounced_alert,
            self._announced_state,
            self._announced_incidents,
            self.TRAFFIC_CRASHED,
            SegmentedTrack.SEGMENT_LENGTH,
            self.INCIDENT_SEPARATION_SECONDS,
        )
    def on_pit_entry(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry, is_teleport: bool) -> None:
        pass

    def on_pit_exit(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry) -> None:
        pass
    
    def on_session_end(self, session_info: TelemetrySession, track_info: SegmentedTrack, previous_session_info: Optional[TelemetrySession] = None) -> None:
        pass
