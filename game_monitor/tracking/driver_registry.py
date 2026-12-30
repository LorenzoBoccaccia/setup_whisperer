# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Iterator
from itertools import chain
from typing import Dict, List, Optional, Tuple, FrozenSet, Protocol, TypeVar, Generic
from uuid import UUID

from models.session import SessionType, TelemetrySession
from models.telemetry import DriverTelemetry, PlayerTelemetry, PlayerTelemetryLap, TelemetryLap
from game_monitor.events.driver_performance import DriverPerformance, DriverLapStats
from models.core.controller_data_access import LapDataSnapshot
from models.track import SegmentedTrack
from models.core import GameState
from models.session import SessionStatus
from models.core.tick_with_driver import DriverInfo
from models.events import (
    SessionStateChange,
    SegmentData,
    PlayerCarInfo,
    PitEntryData,
    PitExitData,
)
from utils.constants import SEGMENT_LENGTH_M

logger = logging.getLogger(__name__)

T = TypeVar('T')

class AtomicRef(Generic[T]):
    """Lock-free atomic reference holder; relies on GIL single-pointer atomicity."""
    __slots__ = ('_value',)
    
    def __init__(self, initial: T) -> None:
        self._value = initial
    
    def get(self) -> T:
        return self._value
    
    def set(self, new_value: T) -> None:
        self._value = new_value
    
    def swap(self, new_value: T) -> T:
        old = self._value
        self._value = new_value
        return old


class RegistryEventListener(Protocol):
    def on_session_change(self, current_session: TelemetrySession, reason: str,
                          previous_session: Optional[TelemetrySession] = None) -> None: ...
    def on_session_end(self, current_session: TelemetrySession,
                       previous_session: Optional[TelemetrySession] = None) -> None: ...
    def on_weather_changed(self, session_change: SessionStateChange) -> None: ...
    def on_tyre_changed(self, session_change: SessionStateChange) -> None: ...
    def on_lap_recorded(self, driver: PlayerTelemetry | DriverTelemetry, drivers: DriverInfo,
                        completed_lap: PlayerTelemetryLap | TelemetryLap,
                        session: TelemetrySession) -> None: ...
    def on_segment_completed(self, data: SegmentData, session: TelemetrySession) -> None: ...
    def on_pit_entry(self, data: PitEntryData, session: TelemetrySession) -> None: ...
    def on_pit_exit(self, data: PitExitData, session: TelemetrySession) -> None: ...
    def on_player_car_changed(self, player_car: PlayerCarInfo, session: TelemetrySession) -> None: ...
    def on_player_frame_update(self, drivers: DriverInfo, player: PlayerTelemetry,
                               player_current_lap: PlayerTelemetryLap,
                               player_previous_lap: Optional[PlayerTelemetryLap],
                               session: TelemetrySession) -> None: ...


class DriverRegistry(Mapping[str, DriverTelemetry]):
    """Lock-free central storage for driver data: direct dict mutation for
    telemetry, copy-on-write atomic swaps for buckets, eventually consistent
    reads."""

    def __init__(self, track_length_m: float) -> None:
        self._segment_length_m = SEGMENT_LENGTH_M
        self._track_length_m = track_length_m
        self._segment_count = max(1, int(math.ceil(track_length_m / self._segment_length_m)))

        self._drivers_by_id: Dict[str, DriverTelemetry] = {}

        self._driver_performance: Dict[str, DriverPerformance] = {}
        
        self._driver_segment: AtomicRef[Dict[str, int]] = AtomicRef({})
        self._segment_buckets: AtomicRef[Tuple[FrozenSet[str], ...]] = AtomicRef(
            tuple(frozenset() for _ in range(self._segment_count))
        )

        self._driver_class: AtomicRef[Dict[str, UUID]] = AtomicRef({})
        self._class_buckets: AtomicRef[Dict[UUID, FrozenSet[str]]] = AtomicRef({})

        self._track_info: AtomicRef[Optional[SegmentedTrack]] = AtomicRef(None)
        self._session_info: AtomicRef[Optional[TelemetrySession]] = AtomicRef(None)
        self._session_status: AtomicRef[SessionStatus] = AtomicRef(SessionStatus.NO_SESSION)
        # Independent axes: status is where the session is, game_state is what
        # data the connector has validated.
        self._game_state: AtomicRef[GameState] = AtomicRef(GameState.DISCONNECTED)
        self._last_lap_data: AtomicRef[LapDataSnapshot] = AtomicRef(LapDataSnapshot())
        # Monotonic within a session (reset only on session boundaries).
        self._player_reached_timed_track = False

        self._event_listeners: AtomicRef[List[RegistryEventListener]] = AtomicRef([])

    def __len__(self) -> int:
        return len(self._drivers_by_id)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._drivers_by_id.keys()))

    def __getitem__(self, driver_id: str) -> DriverTelemetry:
        return self._drivers_by_id[driver_id]

    def __contains__(self, driver_id: object) -> bool:
        return driver_id in self._drivers_by_id

    def get(self, driver_id: str, default: Optional[DriverTelemetry] = None) -> Optional[DriverTelemetry]:
        return self._drivers_by_id.get(driver_id, default)

    def keys(self):
        return self._drivers_by_id.keys()

    def values(self):
        return [self._drivers_by_id[k] for k in list(self._drivers_by_id.keys()) if k in self._drivers_by_id]

    def items(self):
        return [(k, self._drivers_by_id[k]) for k in list(self._drivers_by_id.keys()) if k in self._drivers_by_id]

    def get_session_info(self) -> Optional[TelemetrySession]:
        return self._session_info.get()

    def get_track_info(self) -> Optional[SegmentedTrack]:
        return self._track_info.get()

    def get_session_status(self) -> SessionStatus:
        return self._session_status.get()

    def get_game_state(self) -> GameState:
        return self._game_state.get()

    def get_last_lap_data(self) -> LapDataSnapshot:
        return self._last_lap_data.get()

    def player_has_reached_timed_track(self) -> bool:
        return self._player_reached_timed_track

    def get_driver_segment(self, driver_id: str) -> int:
        segment = self._driver_segment.get().get(driver_id)
        if segment is None:
            raise ValueError(f"Driver segment missing for driver={driver_id}")
        return segment

    def get_by_segment(
        self,
        segment_index: int,
        *,
        class_uuid: Optional[UUID] = None,
    ) -> List[DriverTelemetry]:
        self._require_segment_index(segment_index)

        buckets = self._segment_buckets.get()
        bucket = buckets[segment_index]
        class_ids = self._class_buckets.get().get(class_uuid) if class_uuid else None

        drivers = []
        for driver_id in bucket:
            if class_ids is not None and driver_id not in class_ids:
                continue
            driver = self._drivers_by_id.get(driver_id)
            if driver:
                drivers.append(driver)
        return drivers

    def get_between_segments(
        self,
        start_index: int,
        end_index: int,
        *,
        class_uuid: Optional[UUID] = None,
    ) -> List[DriverTelemetry]:
        segment_count = self._segment_count

        if start_index < 0 or start_index >= segment_count:
            start_index %= segment_count
        if end_index < 0 or end_index >= segment_count:
            end_index %= segment_count
        
        if start_index <= end_index:
            segments = range(start_index, end_index + 1)
        else:
            segments = chain(
                range(start_index, segment_count),
                range(0, end_index + 1)
            )

        buckets = self._segment_buckets.get()
        class_ids = self._class_buckets.get().get(class_uuid) if class_uuid else None

        drivers = []
        seen = set()
        for segment_index in segments:
            for driver_id in buckets[segment_index]:
                if driver_id in seen:
                    continue
                if class_ids is not None and driver_id not in class_ids:
                    continue
                driver = self._drivers_by_id.get(driver_id)
                if driver:
                    drivers.append(driver)
                    seen.add(driver_id)
        return drivers

    def get_within_distance(
        self,
        player: DriverTelemetry,
        distance_m: float,
        *,
        include_player: bool = False,
        class_uuid: Optional[UUID] = None,
    ) -> List[DriverTelemetry]:
        track_length = self._track_length_m

        if distance_m <= 0:
            raise ValueError("distance_m must be positive")
        if distance_m > track_length:
            raise ValueError(f"distance_m exceeds track length")

        window_start = player.lap_distance_meters - distance_m
        window_end = player.lap_distance_meters + distance_m
        wraps = window_start < 0.0 or window_end >= track_length
        start_dist = window_start % track_length
        end_dist = window_end % track_length

        start_index = min(int(start_dist // self._segment_length_m), self._segment_count - 1)
        end_index = min(int(end_dist // self._segment_length_m), self._segment_count - 1)

        # A wrapped window whose rounded ends meet or cross covers the whole
        # track; wrapping is read off the unreduced ends.
        covers_all_segments = distance_m * 2 >= track_length or (wraps and start_index <= end_index)
        if covers_all_segments:
            candidates = list(self._drivers_by_id.values())
            if class_uuid:
                class_ids = self._class_buckets.get().get(class_uuid, frozenset())
                candidates = [d for d in candidates if d.driver_id in class_ids]
        else:
            candidates = self.get_between_segments(start_index, end_index, class_uuid=class_uuid)

        drivers = []
        for driver in candidates:
            if not include_player and driver.driver_id == player.driver_id:
                continue
            delta = abs(driver.lap_distance_meters - player.lap_distance_meters)
            wrapped = min(delta, track_length - delta)
            if wrapped <= distance_m:
                drivers.append(driver)
        return drivers

    def set_session_info(self, session: Optional[TelemetrySession]) -> None:
        self._session_info.set(session)

    def set_track_info(self, track_info: SegmentedTrack) -> None:
        old_track = self._track_info.swap(track_info)

        if old_track is None or old_track.layoutLength != track_info.layoutLength:
            self._rebuild_for_new_track(track_info.layoutLength)

    def set_session_status(self, state: SessionStatus) -> None:
        self._session_status.set(state)

    def set_game_state(self, state: GameState) -> None:
        self._game_state.set(state)

    def set_last_lap_data(self, snapshot: LapDataSnapshot) -> None:
        self._last_lap_data.set(snapshot)

    def update(self, telemetry: DriverTelemetry, *, session: Optional[TelemetrySession] = None) -> None:
        """Update driver telemetry; CoW buckets only when segment or class changes."""
        driver_id = telemetry.driver_id
        
        new_segment = min(
            int(telemetry.lap_distance_meters // self._segment_length_m),
            self._segment_count - 1
        )
        new_class = telemetry.class_uuid
        
        old_segment = self._driver_segment.get().get(driver_id)
        old_class = self._driver_class.get().get(driver_id)

        if old_segment != new_segment:
            self._cow_update_segment(driver_id, old_segment, new_segment)

        if old_class != new_class:
            self._cow_update_class(driver_id, old_class, new_class)

        self._populate_lap_times(telemetry, session)

        self._drivers_by_id[driver_id] = telemetry

        if driver_id not in self._driver_performance:
            self._driver_performance[driver_id] = DriverPerformance()

    def _cow_update_segment(self, driver_id: str, old_segment: Optional[int], new_segment: int) -> None:
        current_segments = self._driver_segment.get()
        new_segments = {**current_segments, driver_id: new_segment}
        self._driver_segment.set(new_segments)

        current_buckets = self._segment_buckets.get()
        new_buckets = list(current_buckets)

        if old_segment is not None:
            new_buckets[old_segment] = current_buckets[old_segment] - {driver_id}
        new_buckets[new_segment] = current_buckets[new_segment] | {driver_id}

        self._segment_buckets.set(tuple(new_buckets))

    def _cow_update_class(self, driver_id: str, old_class: Optional[UUID], new_class: UUID) -> None:
        current_classes = self._driver_class.get()
        new_classes = {**current_classes, driver_id: new_class}
        self._driver_class.set(new_classes)

        current_buckets = self._class_buckets.get()
        new_buckets = dict(current_buckets)

        if old_class is not None:
            old_bucket = new_buckets.get(old_class, frozenset())
            new_buckets[old_class] = old_bucket - {driver_id}

        existing = new_buckets.get(new_class, frozenset())
        new_buckets[new_class] = existing | {driver_id}

        self._class_buckets.set(new_buckets)

    def _populate_lap_times(self, telemetry: DriverTelemetry, session: Optional[TelemetrySession]) -> None:
        performance = self._driver_performance.get(telemetry.driver_id)
        if performance is None or not performance.laps:
            return
        
        is_race = session is not None and session.session_type == SessionType.RACE

        telemetry.last_lap_time = None
        for lap in reversed(performance.laps):
            if is_race:
                if lap.is_counted_race_lap:
                    telemetry.last_lap_time = lap.lap_time_seconds
                    break
            else:
                if lap.is_valid and not lap.pit_entry and not lap.pit_exit and not lap.teleport_to_pit:
                    telemetry.last_lap_time = lap.lap_time_seconds
                    break

        telemetry.best_lap_time = performance.best_race_lap() if is_race else performance.best_valid_lap()

    def record_lap(self, driver_id: str, lap_stats: DriverLapStats) -> None:
        performance = self._driver_performance.get(driver_id)
        if performance is None:
            performance = DriverPerformance()
            self._driver_performance[driver_id] = performance
        
        performance.record_lap(lap_stats)

    def remove_driver(self, driver_id: str) -> None:
        if driver_id not in self._drivers_by_id:
            return
        
        old_segment = self._driver_segment.get().get(driver_id)
        old_class = self._driver_class.get().get(driver_id)

        if old_segment is not None:
            segments = self._driver_segment.get()
            self._driver_segment.set({k: v for k, v in segments.items() if k != driver_id})
            
            buckets = self._segment_buckets.get()
            new_buckets = list(buckets)
            new_buckets[old_segment] = buckets[old_segment] - {driver_id}
            self._segment_buckets.set(tuple(new_buckets))

        if old_class is not None:
            classes = self._driver_class.get()
            self._driver_class.set({k: v for k, v in classes.items() if k != driver_id})
            
            class_buckets = self._class_buckets.get()
            new_class_buckets = dict(class_buckets)
            old_bucket = new_class_buckets.get(old_class, frozenset())
            new_class_buckets[old_class] = old_bucket - {driver_id}
            self._class_buckets.set(new_class_buckets)

        self._drivers_by_id.pop(driver_id, None)
        self._driver_performance.pop(driver_id, None)

    def _rebuild_for_new_track(self, track_length_m: float) -> None:
        self._track_length_m = track_length_m
        self._segment_count = max(1, int(math.ceil(track_length_m / self._segment_length_m)))

        self._driver_segment.set({})
        self._segment_buckets.set(tuple(frozenset() for _ in range(self._segment_count)))

    def add_listener(self, listener: RegistryEventListener) -> None:
        current = self._event_listeners.get()
        if listener not in current:
            self._event_listeners.set(current + [listener])

    def _observe_player_progress(
        self, player: DriverTelemetry, segment_index: Optional[int] = None
    ) -> None:
        """Latch once the player has reached the timed part of the track, either
        via the first sector marker or by joining past lap 1."""
        if self._player_reached_timed_track:
            return
        if player.lap_number > 1:
            self._player_reached_timed_track = True
            return
        if segment_index is None:
            return
        track_info = self._track_info.get()
        if track_info is None or track_info.reference_lap is None:
            return
        if segment_index == track_info.reference_lap.first_sector_start_index:
            self._player_reached_timed_track = True

    def emit_session_change(
        self, current_session: TelemetrySession, reason: str,
        previous_session: Optional[TelemetrySession] = None
    ) -> None:
        self._player_reached_timed_track = False
        for listener in self._event_listeners.get():
            listener.on_session_change(current_session, reason, previous_session)

    def emit_session_end(
        self, current_session: TelemetrySession,
        previous_session: Optional[TelemetrySession] = None
    ) -> None:
        self._player_reached_timed_track = False
        for listener in self._event_listeners.get():
            listener.on_session_end(current_session, previous_session)

    def emit_weather_changed(self, session_change: SessionStateChange) -> None:
        for listener in self._event_listeners.get():
            listener.on_weather_changed(session_change)

    def emit_tyre_changed(self, session_change: SessionStateChange) -> None:
        for listener in self._event_listeners.get():
            listener.on_tyre_changed(session_change)

    def emit_lap_recorded(
        self, driver: PlayerTelemetry | DriverTelemetry, drivers: DriverInfo,
        completed_lap: PlayerTelemetryLap | TelemetryLap, session: TelemetrySession
    ) -> None:
        for listener in self._event_listeners.get():
            listener.on_lap_recorded(driver, drivers, completed_lap, session)

    def emit_segment_completed(self, data: SegmentData, session: TelemetrySession) -> None:
        self._observe_player_progress(data.player, data.segment_index)
        for listener in self._event_listeners.get():
            listener.on_segment_completed(data, session)

    def emit_pit_entry(self, data: PitEntryData, session: TelemetrySession) -> None:
        for listener in self._event_listeners.get():
            listener.on_pit_entry(data, session)

    def emit_pit_exit(self, data: PitExitData, session: TelemetrySession) -> None:
        for listener in self._event_listeners.get():
            listener.on_pit_exit(data, session)

    def emit_player_car_changed(self, player_car: PlayerCarInfo, session: TelemetrySession) -> None:
        for listener in self._event_listeners.get():
            listener.on_player_car_changed(player_car, session)

    def emit_player_frame_update(
        self, drivers: DriverInfo, player: PlayerTelemetry,
        player_current_lap: PlayerTelemetryLap,
        player_previous_lap: Optional[PlayerTelemetryLap],
        session: TelemetrySession
    ) -> None:
        self._observe_player_progress(player)
        for listener in self._event_listeners.get():
            listener.on_player_frame_update(
                drivers, player, player_current_lap, player_previous_lap, session
            )

    def _require_segment_index(self, segment_index: int) -> None:
        if segment_index < 0 or segment_index >= self._segment_count:
            raise ValueError(
                f"segment_index out of bounds index={segment_index} max={self._segment_count - 1}"
            )
