# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations
from models.session import TelemetrySession
import dataclasses
import json
import logging
import math
import time
from typing import List, Optional, TYPE_CHECKING
from coaching.coach_base import ICoachBase
from coaching.rear_end_model import predict_rear_contact_time, reference_decel_mps2_at
from models.session import TelemetrySession as SessionState
from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap
from models.events import TyreChangeInfo
from models.track import SegmentedLap, SegmentedTrack
from voice.voice_client import VoiceClient
from utils.constants import CAR_LENGTH_METERS, CAR_WIDTH_METERS

if TYPE_CHECKING:
    from game_monitor.tracking.driver_registry import DriverRegistry

logger = logging.getLogger(__name__)


class AwarenessCoach(ICoachBase):
    SIDE_LONGITUDINAL_EXIT_METERS = 7.0
    SIDE_SCAN_LIMIT_METERS = 20.0
    REAR_SCAN_LIMIT_METERS = 350.0
    # Rear-end contact geometry: bumper-to-bumper when the centre separation of
    # two 4 m cars reaches one car length. Warn when that is predicted within the
    # horizon while both cars brake along the reference deceleration profile.
    REAR_END_CAR_LENGTH_METERS = 4.0
    REAR_CONTACT_HORIZON_S = 2.5

    def __init__(self, voice: VoiceClient):
        self._voice = voice
        self.last_alert = ""
        self.last_alert_time = 0
        self.alert_history = {}
        self._side_state = (frozenset(), frozenset())

    def on_session_change(
        self,
        session_info: SessionState,
        track_info: SegmentedTrack,
        reason: str,
        previous_session_info: Optional[SessionState] = None,
    ) -> None:
        self.clear_caches()

    def on_weather_change(self, temperature_bucket: int, wetness_bucket: int, current_session: TelemetrySession) -> None:
        return

    def on_tyre_changed(self, change: TyreChangeInfo, current_session: TelemetrySession) -> None:
        if not change.compound:
            raise ValueError("AwarenessCoach: tyre compound missing")

    def before_graphic_update(
        self,
        track_info,
        laps,
        drivers: DriverRegistry,
        player: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: Optional[PlayerTelemetryLap],
        current_session: TelemetrySession,
    ) -> None:
        return

    def on_player_telemetry_update(
        self,
        track_info: SegmentedTrack,
        player: PlayerTelemetry,
        drivers: DriverRegistry,
        current_session: TelemetrySession,
    ) -> None:
        if not drivers:
            return
        if not drivers.player_has_reached_timed_track():
            return
        self.side_warning(drivers.get_within_distance(player, self.SIDE_SCAN_LIMIT_METERS), player, current_session)
        self.rear_end_warning(drivers.get_within_distance(player, self.REAR_SCAN_LIMIT_METERS), player, track_info, current_session)

    def on_sector_change(self, track_info: SegmentedTrack, benchmark, player: PlayerTelemetry, drivers: DriverRegistry, current_session: TelemetrySession) -> None:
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
        return

    def clear_caches(self) -> None:
        self.last_alert = ""
        self.last_alert_time = 0
        self.alert_history.clear()
        self._side_state = (frozenset(), frozenset())

    def _log_telemetry(
        self,
        context: str,
        player: DriverTelemetry,
        drivers: List[DriverTelemetry],
    ) -> None:
        payload = {
            "player": dataclasses.asdict(player),
            "drivers": [dataclasses.asdict(driver) for driver in drivers],
        }
        logger.info(
            "awareness_telemetry context=%s data=%s",
            context,
            json.dumps(payload, sort_keys=True, default=str),
        )

    def debounced_alert(
        self,
        message: str,
        cache: bool = False,
        is_crash: bool = False,
        context: Optional[str] = None,
    ) -> bool:
        timestamp = time.time()
        last_message_time = self.alert_history.get(message)
        if last_message_time is not None:
            cooldown = 10.0 if is_crash else 1.5
            if (timestamp - last_message_time) < cooldown:
                logger.debug(
                    "awareness_decision suppressed reason=cooldown message=%s elapsed=%.2f",
                    message,
                    timestamp - last_message_time,
                )
                return False
        if is_crash:
            if self.last_alert == message:
                if (timestamp - self.last_alert_time) < 10.0:
                    logger.debug(
                        "awareness_decision suppressed reason=crash_repeat message=%s elapsed=%.2f",
                        message,
                        timestamp - self.last_alert_time,
                    )
                    return False
            else:
                if (timestamp - self.last_alert_time) < 2.0:
                    logger.debug(
                        "awareness_decision suppressed reason=crash_spacing message=%s elapsed=%.2f",
                        message,
                        timestamp - self.last_alert_time,
                    )
                    return False
        else:
            if self.last_alert == message and (timestamp - self.last_alert_time) < 1.5:
                logger.debug(
                    "awareness_decision suppressed reason=repeat message=%s elapsed=%.2f",
                    message,
                    timestamp - self.last_alert_time,
                )
                return False

        if message == self.last_alert and self.last_alert in ["Car left.", "Car right."] and (timestamp - self.last_alert_time) < 6:
            if self.last_alert == message and (timestamp - self.last_alert_time) < 4:
                logger.debug(
                    "awareness_decision suppressed reason=still_there_guard message=%s elapsed=%.2f",
                    message,
                    timestamp - self.last_alert_time,
                )
                return False
            text = "Still there."
        else:
            text = message
        self.last_alert = message
        self.last_alert_time = timestamp
        self.alert_history[message] = timestamp
        if context:
            logger.info("awareness_decision %s message=%s", context, message)
        logger.info("awareness_utterance text=%s", text)
        self._voice.alert(text, cacheable=cache)
        return True

    def _pos(self, obj: DriverTelemetry):
        if obj.position_x is not None and obj.position_z is not None:
            return obj.position_x, obj.position_z
        raise AttributeError("Missing position data on driver telemetry")

    def rear_end_warning(self, drivers: List[DriverTelemetry], pd: DriverTelemetry, track_info: SegmentedTrack, session_info=None):
        if pd.is_in_pit:
            return

        if pd.velocity_x is None or pd.velocity_z is None:
            raise ValueError("Missing player velocity for rear-end warning")
        pd_speed = math.hypot(pd.velocity_x, pd.velocity_z)
        if pd_speed < 0.1:
            return

        if session_info is None:
            raise ValueError("session_info required for rear-end warning spline scan")
        if pd.speed_kph is None:
            raise ValueError("Missing player speed for rear-end warning")
        track_length = session_info.track_length_meters
        pd_speed_mps = pd.speed_kph / 3.6
        pd_lap_distance = pd.lap_distance_meters

        # Contact prediction needs the reference braking profile; stay silent without it.
        reference_lap = track_info.reference_lap if track_info is not None else None
        if reference_lap is None or not reference_lap.populated:
            return

        def ref_decel_at(distance_m: float) -> Optional[float]:
            return reference_decel_mps2_at(reference_lap, distance_m)

        # Use the reference track tangent (stable through corners), not player velocity.
        left_x, left_z = self._reference_left_normal(reference_lap, pd)
        lateral_clearance = CAR_WIDTH_METERS + 1.0

        for dd in drivers:
            if dd.is_in_pit or dd.is_player:
                continue

            if dd.velocity_x is None or dd.velocity_z is None:
                raise ValueError("Missing driver velocity for rear-end warning")
            if dd.speed_kph is None:
                raise ValueError("Missing driver speed for rear-end warning")

            dd_lap_distance = dd.lap_distance_meters

            delta = dd_lap_distance - pd_lap_distance
            if delta > track_length / 2:
                delta -= track_length
            elif delta < -track_length / 2:
                delta += track_length

            if delta >= 0 or delta < -self.REAR_SCAN_LIMIT_METERS:
                continue

            x2, z2 = self._pos(dd)
            x1, z1 = self._pos(pd)
            rel_x = x2 - x1
            rel_z = z2 - z1
            world_distance = math.hypot(rel_x, rel_z)
            if world_distance <= 0.0:
                continue

            # In-lane check against the reference tangent.
            lateral = rel_x * left_x + rel_z * left_z
            if abs(lateral) > lateral_clearance:
                continue

            dd_speed_mps = dd.speed_kph / 3.6

            # De-wrapped spline positions: trailer sits `delta` (< 0) behind the player.
            contact_ttc = predict_rear_contact_time(
                lead_distance_m=pd_lap_distance,
                lead_speed_mps=pd_speed_mps,
                trail_distance_m=pd_lap_distance + delta,
                trail_speed_mps=dd_speed_mps,
                reference_decel_at=ref_decel_at,
                car_length_m=self.REAR_END_CAR_LENGTH_METERS,
                horizon_s=self.REAR_CONTACT_HORIZON_S,
            )

            logger.debug(
                "awareness_diag rear_end candidate driver=%s world_dist=%.2f spline_delta=%.2f "
                "lat=%.2f pd_speed=%.2f dd_speed=%.2f contact_ttc=%s",
                dd.driver_id,
                world_distance,
                delta,
                lateral,
                pd_speed_mps,
                dd_speed_mps,
                f"{contact_ttc:.2f}" if contact_ttc is not None else "None",
            )

            # Trigger when contact is predicted within the horizon.
            if contact_ttc is not None:
                self._log_telemetry(
                    "rear_end_ttc",
                    pd,
                    [dd],
                )
                self.debounced_alert(
                    "Watch back!",
                    context=(
                        f"rear_end driver={dd.driver_id} contact_ttc={contact_ttc:.2f} "
                        f"world_dist={world_distance:.2f} spline_delta={delta:.2f} "
                        f"lat={lateral:.2f} pd_speed={pd_speed_mps:.2f} dd_speed={dd_speed_mps:.2f}"
                    ),
                )

    def _reference_left_normal(self, reference_lap, pd: DriverTelemetry) -> tuple[float, float]:
        """Left-hand unit normal of the reference track direction at the player.

        Raises ValueError if reference segment geometry is missing.
        """
        segment = reference_lap.get_segment(pd)
        if segment is not None and segment.position is not None:
            nxt = segment.next_segment
            if nxt is not None and nxt.position is not None:
                tx = nxt.position.x - segment.position.x
                tz = nxt.position.z - segment.position.z
                norm = math.hypot(tx, tz)
                if norm > 0.0:
                    return tz / norm, -tx / norm
        raise ValueError("AwarenessCoach: reference segment geometry missing for left normal")

    def side_warning(self, drivers: List[DriverTelemetry], pd: DriverTelemetry, session_info=None):
        if pd.is_in_pit:
            return

        if pd.velocity_x is None or pd.velocity_z is None:
            raise ValueError("Missing player velocity for side warning")

        pd_speed = math.hypot(pd.velocity_x, pd.velocity_z)
        
        if pd_speed < 0.1:
            return

        fwd_x = pd.velocity_x / pd_speed
        fwd_z = pd.velocity_z / pd_speed
        left_x = fwd_z
        left_z = -fwd_x

        logger.debug(
            "awareness_diag side basis pd_speed=%.2f fwd=(%.3f,%.3f) left=(%.3f,%.3f)",
            pd_speed,
            fwd_x,
            fwd_z,
            left_x,
            left_z,
        )

        # Keep overlap detection generous enough for side-by-side lanes.
        lateral_limit = CAR_WIDTH_METERS + 3.0
        longitudinal_rear_limit = -CAR_LENGTH_METERS
        longitudinal_front_limit = CAR_LENGTH_METERS

        left_ids = set()
        right_ids = set()
        drivers_by_id = {}
        candidates = {}
        prev_left_ids, prev_right_ids = self._side_state

        x1, z1 = self._pos(pd)
        pd_lap_distance = pd.lap_distance_meters

        for dd in drivers:
            if dd.is_in_pit or dd.is_player:
                continue
            drivers_by_id[dd.driver_id] = dd

            x2, z2 = self._pos(dd)
            rel_x = x2 - x1
            rel_z = z2 - z1
            world_distance = math.hypot(rel_x, rel_z)
            
            if world_distance > self.SIDE_SCAN_LIMIT_METERS:
                continue

            dd_lap_distance = dd.lap_distance_meters
            if session_info is None:
                raise ValueError("session_info required for side warning spline overlap")
            track_length = session_info.track_length_meters
            delta = dd_lap_distance - pd_lap_distance
            if delta > track_length / 2:
                delta -= track_length
            elif delta < -track_length / 2:
                delta += track_length
            if delta > 0:
                continue
            longitudinal = delta
            lateral = rel_x * left_x + rel_z * left_z

            if abs(lateral) > lateral_limit:
                continue
            if dd.driver_id in prev_left_ids or dd.driver_id in prev_right_ids:
                longitudinal_front_limit = self.SIDE_LONGITUDINAL_EXIT_METERS
                longitudinal_rear_limit = -self.SIDE_LONGITUDINAL_EXIT_METERS
            else:
                longitudinal_front_limit = CAR_LENGTH_METERS
                longitudinal_rear_limit = -CAR_LENGTH_METERS
            if longitudinal > longitudinal_front_limit:
                continue
            if longitudinal < longitudinal_rear_limit:
                continue

            logger.debug(
                "awareness_diag side candidate driver=%s long=%.2f lat=%.2f",
                dd.driver_id,
                longitudinal,
                lateral,
            )
            candidates[dd.driver_id] = {
                "rel_x": rel_x,
                "rel_z": rel_z,
                "longitudinal": longitudinal,
                "lateral": lateral,
            }

            if lateral >= 0:
                left_ids.add(dd.driver_id)
            else:
                right_ids.add(dd.driver_id)

        state = (frozenset(left_ids), frozenset(right_ids))
        if state == self._side_state:
            logger.debug("awareness_decision suppressed reason=state_unchanged")
            return

        self._side_state = state
        if not left_ids and not right_ids:
            self._log_telemetry("side_clear", pd, [])
            self.debounced_alert("Clear.", context="side_overlap left=0 right=0")
            return
        if left_ids and right_ids:
            said = self.debounced_alert(
                "Car left and right.",
                context=f"side_overlap left={sorted(left_ids)} right={sorted(right_ids)}",
            )
            if said:
                self._log_side_decision(
                    "side_both",
                    pd,
                    [drivers_by_id[driver_id] for driver_id in left_ids | right_ids],
                    left_ids,
                    right_ids,
                    candidates,
                    fwd_x,
                    fwd_z,
                    left_x,
                    left_z,
                )
        elif left_ids:
            said = self.debounced_alert(
                "Car left.",
                context=f"side_overlap left={sorted(left_ids)} right=0",
            )
            if said:
                self._log_side_decision(
                    "side_left",
                    pd,
                    [drivers_by_id[driver_id] for driver_id in left_ids],
                    left_ids,
                    right_ids,
                    candidates,
                    fwd_x,
                    fwd_z,
                    left_x,
                    left_z,
                )
        else:
            said = self.debounced_alert(
                "Car right.",
                context=f"side_overlap left=0 right={sorted(right_ids)}",
            )
            if said:
                self._log_side_decision(
                    "side_right",
                    pd,
                    [drivers_by_id[driver_id] for driver_id in right_ids],
                    left_ids,
                    right_ids,
                    candidates,
                    fwd_x,
                    fwd_z,
                    left_x,
                    left_z,
                )

    def _log_side_decision(
        self,
        context: str,
        player: DriverTelemetry,
        drivers: List[DriverTelemetry],
        left_ids: set[str],
        right_ids: set[str],
        candidates: dict[str, dict],
        fwd_x: float,
        fwd_z: float,
        left_x: float,
        left_z: float,
    ) -> None:
        payload = {
            "context": context,
            "player_telemetry": dataclasses.asdict(player),
            "driver_telemetry": [dataclasses.asdict(driver) for driver in drivers],
            "player": {
                "pos_x": player.position_x,
                "pos_z": player.position_z,
                "vel_x": player.velocity_x,
                "vel_z": player.velocity_z,
                "fwd_x": fwd_x,
                "fwd_z": fwd_z,
                "left_x": left_x,
                "left_z": left_z,
            },
            "left_ids": sorted(left_ids),
            "right_ids": sorted(right_ids),
            "candidates": candidates,
        }
        logger.info(
            "awareness_side_decision data=%s",
            json.dumps(payload, sort_keys=True, default=str),
        )
    def on_pit_entry(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry, is_teleport: bool) -> None:
        pass

    def on_pit_exit(self, session_info: TelemetrySession, track_info: SegmentedTrack, player: PlayerTelemetry) -> None:
        pass
    
    def on_session_end(self, session_info: SessionState, track_info: SegmentedTrack, previous_session_info: Optional[SessionState] = None) -> None:
        pass
