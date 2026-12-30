# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""SegmentSample class and phase constants for track segmentation."""

import math
import logging

from models.telemetry.car_axes import angle_off_nose, left_of

from .point import Point
from .constants import SEGMENT_LENGTH

logger = logging.getLogger(__name__)

PHASE_ACCELERATION = 1
PHASE_BRAKING = 2
PHASE_ENTRY = 3
PHASE_EXIT = 4
PHASE_MAX_ROT = 5
PHASE_TRANSITION = 6
PHASE_END = 7

PHASE_UNKNOWN = -1

KPH_TO_MS = 0.27778


def calculate_lat_lon_acceleration(
    v_current_kph: float,
    v_prev_kph: float,
    prev_angle: float,
    segment_length_m: float,
) -> tuple[float, float, float]:
    v_current_ms = v_current_kph * KPH_TO_MS
    v_prev_ms = v_prev_kph * KPH_TO_MS
    d_v = v_current_kph - v_prev_kph

    avg_speed_ms = (v_current_ms + v_prev_ms) / 2
    if avg_speed_ms <= 0:
        return d_v, 0.0, 0.0

    dt = segment_length_m / avg_speed_ms
    accel_lon = (v_current_ms - v_prev_ms) / dt
    accel_lat = (v_current_ms**2) * (prev_angle) / segment_length_m
    return d_v, accel_lon, accel_lat


class SegmentSample:

    TURN_HEURISTIC_ACCELERATION_FACTOR = 1.41
    TURN_HEURISTIC_MIN_ANGLE = 0.0349066
    def __init__(self, index):
        self._index = index
        #each segment is about 10 meter of track
        self._samples: int = 0
        #moving average of position centroid and speed based on up to 1000 valid samples
        self._position: Point = None
        self._speed: float = None
        self._elapsed_time: float = None
        self._next_segment: "SegmentSample" = None
        self._prev_segment: "SegmentSample" = None
        self._samples = 0
        self._normal_dx = 0
        self._normal_dz = 0
        self._angle = 0
        self._phase = PHASE_UNKNOWN
        self._is_interpolated = False
        self._accel_data_lat = None
        self._accel_data_lon = None
        self._d_v = None
        self._throttle = 0.0
        self._brake = 0.0

    @property
    def index(self) -> int:
        return self._index

    @property
    def samples(self) -> int:
        return self._samples
    
    @samples.setter
    def samples(self, value: int):
        self._samples = value

    @property
    def position(self) -> Point:
        return self._position
    
    @position.setter
    def position(self, value: Point):
        self._position = value

    @property
    def speed(self) -> float:
        return self._speed
    
    @speed.setter
    def speed(self, value: float):
        self._speed = value

    @property
    def elapsed_time(self) -> float:
        return self._elapsed_time
    
    @elapsed_time.setter
    def elapsed_time(self, value: float):
        self._elapsed_time = value

    @property
    def next_segment(self) -> "SegmentSample":
        return self._next_segment
    
    @next_segment.setter
    def next_segment(self, value: "SegmentSample"):
        self._next_segment = value

    @property
    def prev_segment(self) -> "SegmentSample":
        return self._prev_segment
    
    @prev_segment.setter
    def prev_segment(self, value: "SegmentSample"):
        self._prev_segment = value

    @property
    def normal_dx(self) -> float:
        return self._normal_dx

    @property
    def normal_dz(self) -> float:
        return self._normal_dz

    @property
    def angle(self) -> float:
        return self._angle

    @property
    def phase(self) -> int:
        return self._phase
    
    @phase.setter
    def phase(self, value: int):
        self._phase = value

    @property
    def is_interpolated(self) -> bool:
        return self._is_interpolated
    
    @is_interpolated.setter
    def is_interpolated(self, value: bool):
        self._is_interpolated = value

    @property
    def accel_data_lat(self) -> float:
        return self._accel_data_lat
    
    @accel_data_lat.setter
    def accel_data_lat(self, value: float):
        self._accel_data_lat = value

    @property
    def accel_data_lon(self) -> float:
        return self._accel_data_lon
    
    @accel_data_lon.setter
    def accel_data_lon(self, value: float):
        self._accel_data_lon = value

    @property
    def d_v(self) -> float:
        return self._d_v
    
    @d_v.setter
    def d_v(self, value: float):
        self._d_v = value

    @property
    def throttle(self) -> float:
        return self._throttle
    
    @throttle.setter
    def throttle(self, value: float):
        self._throttle = value

    @property
    def brake(self) -> float:
        return self._brake
    
    @brake.setter
    def brake(self, value: float):
        self._brake = value

    def add_sample(
        self,
        position_x: float,
        position_y: float,
        position_z: float,
        speed_kph: float,
        time_from_lap_start_ms: float,
    ):
        self._is_interpolated = False

        if speed_kph is None or speed_kph < 0:
            return
        if time_from_lap_start_ms is None or time_from_lap_start_ms < 0:
            return
        if self._samples == 0:
            self._position = Point()
            self._position.x = position_x
            self._position.y = position_y
            self._position.z = position_z
            self._speed = speed_kph
            self._elapsed_time = time_from_lap_start_ms
            self._samples = 1
        else:
            if self._speed:
                s_factor = speed_kph/self._speed
            else:
                s_factor = 0.5
            if s_factor < 0.5:
                s_factor = 0.5
            elif s_factor > 1.5:
                s_factor = 1.5
            total_weight = self._samples + s_factor
            inv_weight = 1.0 / total_weight
            
            self._position.x = (self._position.x * self._samples + position_x * s_factor) * inv_weight
            self._position.y = (self._position.y * self._samples + position_y * s_factor) * inv_weight
            self._position.z = (self._position.z * self._samples + position_z * s_factor) * inv_weight
            self._speed = (self._speed * self._samples + speed_kph * s_factor) * inv_weight
            if self._elapsed_time is not None and time_from_lap_start_ms is not None:
                self._elapsed_time = (self._elapsed_time * self._samples + time_from_lap_start_ms * s_factor) * inv_weight
            elif self._elapsed_time is None:
                self._elapsed_time = time_from_lap_start_ms
            

            if self._samples<1000:
                self._samples += 1
            else:
                self._samples = 1000
    
    def recalculate(self):
        if self._samples == 0:
            if not self._fix_gap():
                return
        if  self._prev_segment.samples == 0:
            if not self._prev_segment._fix_gap():
                return
        if self._prev_segment.prev_segment.samples == 0:
            if not self._prev_segment.prev_segment._fix_gap():
                return
        self._prev_segment._calculate_angle()
        self._prev_segment._calc_lat_lon_acc()
        self._prev_segment._assign_phase()
        

    def __str__(self):
        pos_str =f"({self._position.x:.2f}, {self._position.y:.2f}, {self._position.z:.2f})" if self._position else "None"
        speed_str = f"{self._speed:.1f}" if self._speed is not None else "None"
        angle_str = f"{math.degrees(self._angle):.1f}°" if self._angle is not None else "None"
        lat_accel_str = f"{self._accel_data_lat:.2f}" if self._accel_data_lat is not None else "None"
        lon_accel_str = f"{self._accel_data_lon:.2f}" if self._accel_data_lon is not None else "None"

        return (f"SegmentSample(Index: {self._index}, Phase: {self._phase}, Samples: {self._samples}, "
                f"Speed: {speed_str} kph, Angle: {angle_str}, "
                f"AccelLat: {lat_accel_str}, AccelLon: {lon_accel_str}, "
                f"Throttle: {self._throttle:.2f}, Brake: {self._brake:.2f}, "
                f"Interpolated: {self._is_interpolated}, Position: {pos_str})")

    def _assign_phase(self):
        if (self._next_segment and self._next_segment.index == 0) or self._index == 0:
            self._phase = PHASE_ACCELERATION
            return
        if self._accel_data_lon > 0:
            self._phase = PHASE_ACCELERATION
        if self._accel_data_lon < 0:
            self._phase = PHASE_BRAKING
        
        if self._next_segment.speed > self._speed:
            self._phase = PHASE_ACCELERATION
        else:
            self._phase = PHASE_BRAKING


        if self._accel_data_lon < 0 and abs(self._accel_data_lat) > - SegmentSample.TURN_HEURISTIC_ACCELERATION_FACTOR * self._accel_data_lon and abs(self._angle) > SegmentSample.TURN_HEURISTIC_MIN_ANGLE:
            self._phase = PHASE_ENTRY
        
        if self._accel_data_lon > 0 and abs(self._accel_data_lat) > SegmentSample.TURN_HEURISTIC_ACCELERATION_FACTOR * self._accel_data_lon and self._prev_segment.phase != PHASE_ACCELERATION and self._prev_segment.phase != PHASE_END and self._prev_segment.prev_segment.phase != PHASE_TRANSITION  and abs(self._angle) > SegmentSample.TURN_HEURISTIC_MIN_ANGLE:
            self._phase = PHASE_EXIT
        
        if self._phase == PHASE_EXIT and self._prev_segment.phase == PHASE_ENTRY:
            self._phase = PHASE_MAX_ROT
        
        if (self._phase == PHASE_ACCELERATION or self._phase == PHASE_BRAKING) and self._prev_segment.phase in (PHASE_ENTRY, PHASE_EXIT, PHASE_MAX_ROT):
                self._phase = PHASE_END

        if self._prev_segment.accel_data_lat and self._prev_segment.phase in [PHASE_MAX_ROT, PHASE_ENTRY, PHASE_EXIT]:
            if self._accel_data_lat * self._prev_segment.accel_data_lat < 0 :
                next_seg = self._next_segment
                lookahead_steps = 0
                wrapped_lap_start = False
                lookahead_trace = []
                sim_prev_phase = self._phase
                sim_prev_prev_phase = self._prev_segment.phase

                while True:
                    if next_seg.accel_data_lon is None or next_seg.accel_data_lat is None:
                        next_seg._calculate_angle()
                        next_seg._calc_lat_lon_acc()
                    accel_lon = next_seg.accel_data_lon
                    accel_lat = next_seg.accel_data_lat

                    angle = abs(next_seg.angle)
                    prev_phase_ok = (
                        sim_prev_phase not in (PHASE_ACCELERATION, PHASE_END)
                        and sim_prev_prev_phase != PHASE_TRANSITION
                    )
                    is_exit_like = (
                        accel_lon > 0
                        and abs(accel_lat) > SegmentSample.TURN_HEURISTIC_ACCELERATION_FACTOR * accel_lon
                        and prev_phase_ok
                        and angle > SegmentSample.TURN_HEURISTIC_MIN_ANGLE
                    )
                    is_accel_like = accel_lon > 0
                    if next_seg.index == 0 or (next_seg.next_segment and next_seg.next_segment.index == 0):
                        sim_phase = PHASE_ACCELERATION
                    else:
                        if accel_lon > 0:
                            sim_phase = PHASE_ACCELERATION
                        if accel_lon < 0:
                            sim_phase = PHASE_BRAKING

                        if next_seg.next_segment.speed > next_seg.speed:
                            sim_phase = PHASE_ACCELERATION
                        else:
                            sim_phase = PHASE_BRAKING

                        if accel_lon < 0 and abs(accel_lat) > - SegmentSample.TURN_HEURISTIC_ACCELERATION_FACTOR * accel_lon and angle > SegmentSample.TURN_HEURISTIC_MIN_ANGLE:
                            sim_phase = PHASE_ENTRY

                        if accel_lon > 0 and abs(accel_lat) > SegmentSample.TURN_HEURISTIC_ACCELERATION_FACTOR * accel_lon and prev_phase_ok and angle > SegmentSample.TURN_HEURISTIC_MIN_ANGLE:
                            sim_phase = PHASE_EXIT

                        if sim_phase == PHASE_EXIT and sim_prev_phase == PHASE_ENTRY:
                            sim_phase = PHASE_MAX_ROT

                        if (sim_phase == PHASE_ACCELERATION or sim_phase == PHASE_BRAKING) and sim_prev_phase in (PHASE_ENTRY, PHASE_EXIT, PHASE_MAX_ROT):
                            sim_phase = PHASE_END
                    lookahead_steps += 1
                    if next_seg.index == 0:
                        wrapped_lap_start = True
                    lookahead_trace.append(
                        f"idx={next_seg.index} accel_lon={accel_lon:.4f} accel_lat={accel_lat:.4f} "
                        f"angle={angle:.6f} exit_like={is_exit_like} accel_like={is_accel_like} "
                        f"prev_phase_ok={prev_phase_ok} sim_prev_phase={sim_prev_phase} "
                        f"sim_prev_prev_phase={sim_prev_prev_phase} sim_phase={sim_phase}"
                    )
                    sim_prev_prev_phase = sim_prev_phase
                    sim_prev_phase = sim_phase
                    if is_exit_like:
                        next_seg = next_seg.next_segment
                        continue
                    if is_accel_like:
                        return
                    logger.info(
                        "LOOKAHEAD INVESTIGATION transition-assigned: idx=%s prev_idx=%s prev_phase=%s "
                        "lookahead_steps=%s last_idx=%s accel_lon=%.4f accel_lat=%.4f angle=%.6f "
                        "exit_like=%s accel_like=%s wrapped_lap_start=%s stop_reason=exit_like_false_accel_like_false trace=[%s]",
                        self._index,
                        self._prev_segment.index,
                        self._prev_segment.phase,
                        lookahead_steps,
                        next_seg.index,
                        accel_lon,
                        accel_lat,
                        angle,
                        is_exit_like,
                        is_accel_like,
                        wrapped_lap_start,
                        " | ".join(lookahead_trace),
                    )
                    self._phase = PHASE_TRANSITION
                    break


    def _calculate_angle(self) -> float:

        prev = self._prev_segment
        nxt  = self._next_segment

        if (not prev or not nxt or
            prev.samples == 0 or nxt.samples == 0):
            self._angle = 0.0
            self._normal_dx = 0.0 # Reset normals if angle can't be calculated
            self._normal_dz = 0.0
            return 0.0

        v_in_x = self._position.x - prev.position.x
        v_in_z = self._position.z - prev.position.z

        v_out_x = nxt.position.x - self._position.x
        v_out_z = nxt.position.z - self._position.z

        len_in  = math.hypot(v_in_x,  v_in_z)
        len_out = math.hypot(v_out_x, v_out_z)
        if len_in == 0 or len_out == 0:        # degenerate vectors
            self._angle = 0.0
            self._normal_dx = 0.0 # Reset normals
            self._normal_dz = 0.0
            return 0.0

        tx = v_in_x / len_in
        tz = v_in_z / len_in

        # A left turn swings the heading towards the driver's left: clockwise
        # circuits add up to -360 degrees over a lap.
        self._normal_dx, self._normal_dz = left_of(tx, tz)
        angle = angle_off_nose(tx, tz, v_out_x, v_out_z)  # (-pi, pi], positive turning left

        self._angle = angle
        return angle

    def _calc_lat_lon_acc(self):

        d_v, accel_lon, accel_lat = calculate_lat_lon_acceleration(
            self._speed,
            self._prev_segment.speed,
            self._prev_segment.angle,
            SEGMENT_LENGTH,
        )
        self._d_v = d_v
        self._accel_data_lon = accel_lon
        self._accel_data_lat = accel_lat


    def valid(self):
        return self._samples > 0 and not self._is_interpolated

    def _interpolate_midpoint(self, target: "SegmentSample", anchor: "SegmentSample") -> None:
        target.position = Point()
        target.position.x = (anchor.position.x + self._position.x) * 0.5
        target.position.y = (anchor.position.y + self._position.y) * 0.5
        target.position.z = (anchor.position.z + self._position.z) * 0.5

        target.speed = (anchor.speed + self._speed) * 0.5
        target.samples = (anchor.samples + self._samples) * 0.5
        target.elapsed_time = (anchor.elapsed_time + self._elapsed_time) * 0.5
        target.is_interpolated = True
        target._calculate_angle()
        target._calc_lat_lon_acc()
        target._assign_phase()

    def _fix_gap(self) -> bool:
       

        prev, prev_gap = None, 0
        next, next_gap = None, 0

        if not self._prev_segment.valid():
            if  self._prev_segment.prev_segment.valid():
                prev, prev_gap = self._prev_segment.prev_segment, 2
        elif  self._prev_segment.valid():
            prev, prev_gap = self._prev_segment, 1

        if not self._next_segment.valid():
            if  self._next_segment.next_segment.valid():
                next, next_gap = self._next_segment.next_segment, 2
        elif  self._next_segment.valid():
            next, next_gap = self._next_segment, 1

        if not prev or not next:
            return False

        # inverse‑distance weights
        weight_prev = 1.0 / prev_gap
        weight_next = 1.0 / next_gap
        total = weight_prev + weight_next
        if total == 0:
            return False     # shouldn't occur, but prevents divide‑by‑0

        self._position = Point()
        self._position.x = (prev.position.x * weight_prev + next.position.x * weight_next) / total
        self._position.y = (prev.position.y * weight_prev + next.position.y * weight_next) / total
        self._position.z = (prev.position.z * weight_prev + next.position.z * weight_next) / total
        self._speed      = (prev.speed      * weight_prev + next.speed      * weight_next) / total
        self._samples    = (prev.samples    * weight_prev + next.samples    * weight_next) / total
        self._elapsed_time = (prev.elapsed_time * weight_prev + next.elapsed_time * weight_next) / total
        self._is_interpolated = True
        if prev_gap == 2:
            self._interpolate_midpoint(self._prev_segment, prev)
            
        if next_gap == 2:
            self._interpolate_midpoint(self._next_segment, next)
            
        return True
        
