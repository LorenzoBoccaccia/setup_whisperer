# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""SectorBenchmark class for analyzing track sectors."""

import logging
from typing import Dict, List

from .segment_sample import (
    SegmentSample,
    PHASE_ACCELERATION,
    PHASE_BRAKING,
    PHASE_ENTRY,
    PHASE_END,
    PHASE_EXIT,
    PHASE_MAX_ROT,
    PHASE_TRANSITION,
    PHASE_UNKNOWN,
)

logger = logging.getLogger(__name__)

PHASE_NAMES = {
    PHASE_ACCELERATION: "ACCELERATION",
    PHASE_BRAKING: "BRAKING",
    PHASE_ENTRY: "ENTRY",
    PHASE_EXIT: "EXIT",
    PHASE_MAX_ROT: "MAX_ROT",
    PHASE_TRANSITION: "TRANSITION",
    PHASE_END: "END",
    PHASE_UNKNOWN: "UNKNOWN",
}


def _phase_name(phase: int) -> str:
    return PHASE_NAMES.get(phase, f"UNKNOWN({phase})")


class SectorBenchmark:
    def __init__(self, segments: List[SegmentSample]):

        self.segments = segments
        self.sector_start = segments[0]
        self.sector_end = segments[-1]

        self.corner_stack_start = None
        self.corner_stack_end = None
        self.corner_stack_start_idx = None
        self.corner_stack_end_idx = None
        self.braking_start_idx = None

        self.min_speed = 9999
        self.min_speed_segment = None
        min_speed_idx = None

        corner_has_max_rot = False
        corner_count_max_rot = 0
        corner_rot_segments : Dict[int, SegmentSample]= {}
        self.first_max_rot = None
        
        rotation_centroid = 0
        total_angle = 0.0
        weighted_distance = 0.0
        for idx, cs in enumerate(segments):
            if cs.phase == PHASE_BRAKING or cs.phase == PHASE_ENTRY:
                if self.braking_start_idx is None:
                    self.braking_start_idx = idx
                if self.corner_stack_start is None:
                    self.corner_stack_start = cs
                    self.corner_stack_start_idx = idx
            if self.corner_stack_start and (cs.phase == PHASE_END or cs.phase == PHASE_TRANSITION):
                if self.corner_stack_end is None and idx > self.corner_stack_start_idx:
                    self.corner_stack_end = cs
                    self.corner_stack_end_idx = idx

            if cs.samples and cs.speed is not None and cs.speed < self.min_speed:
                self.min_speed = cs.speed
                self.min_speed_segment = cs
                min_speed_idx = idx

            if not self.corner_stack_start:
                continue

   
            distance = (idx - self.corner_stack_start_idx) * 10  # meters
            angle_weight = abs(cs.angle)
            total_angle += angle_weight
            weighted_distance += distance * angle_weight                    

            if cs.phase == PHASE_MAX_ROT:  
                corner_has_max_rot = True
                corner_count_max_rot = corner_count_max_rot + 1
                corner_rot_segments[cs.index] = cs
                if not self.first_max_rot:
                    self.first_max_rot = cs

        def _format_phase_list(seq: list[SegmentSample]) -> str:
            return ", ".join(f"{seg.index}:{_phase_name(seg.phase)}" for seg in seq)

        def _walk_to_boundary(start: SegmentSample, step_attr: str) -> SegmentSample:
            seg = getattr(start, step_attr)
            if seg is None:
                raise ValueError("Sector benchmark boundary scan missing segment linkage")
            visited = 0
            while seg.phase not in (PHASE_END, PHASE_TRANSITION):
                seg = getattr(seg, step_attr)
                if seg is None:
                    raise ValueError("Sector benchmark boundary scan missing segment linkage")
                visited += 1
                if visited > 20000:
                    raise ValueError("Sector benchmark boundary scan overflow")
            return seg

        def _range_between(start: SegmentSample, end: SegmentSample) -> list[SegmentSample]:
            seq = [start]
            seg = start
            visited = 0
            while seg is not end:
                seg = seg.next_segment
                if seg is None:
                    raise ValueError("Sector benchmark range scan missing next_segment")
                seq.append(seg)
                visited += 1
                if visited > 20000:
                    raise ValueError("Sector benchmark range scan overflow")
            return seq

        def _log_sector_window(reason: str) -> None:
            prev_boundary = _walk_to_boundary(self.sector_start, "prev_segment")
            next_boundary = _walk_to_boundary(self.sector_end, "next_segment")
            prev_sector = _range_between(prev_boundary, self.sector_start)
            next_sector = _range_between(self.sector_end, next_boundary)
            logger.error(
                "%s; prev_sector_phases=[%s] sector_phases=[%s] next_sector_phases=[%s]",
                reason,
                _format_phase_list(prev_sector),
                _format_phase_list(segments),
                _format_phase_list(next_sector),
            )

        if self.corner_stack_start is None:
            _log_sector_window(
                "corner stack start not found for sector benchmark"
            )
            raise ValueError(
                f"corner stack start not found for sector benchmark "
                f"(start={self.sector_start.index} end={self.sector_end.index})"
            )
        if self.corner_stack_end is None:
            _log_sector_window(
                "corner stack end not found for sector benchmark"
            )
            raise ValueError(
                f"corner stack end not found for sector benchmark "
                f"(start={self.sector_start.index} end={self.sector_end.index})"
            )

        if not corner_has_max_rot:
            max_angle = -1000
            max_corner_segment = None
    
            for corner in segments:
                if abs(corner.angle)  > max_angle:
                    max_angle = abs(corner.angle)
                    max_corner_segment = corner
          
            corner_count_max_rot += 1
            if max_corner_segment  : 
                corner_rot_segments[max_corner_segment.index] = max_corner_segment
                if not self.first_max_rot:
                    corner_has_max_rot = True
                    self.first_max_rot = max_corner_segment
        
        if total_angle > 0:
            centroid_distance = weighted_distance / total_angle
            # Total length of the corner in meters (using the last segment's index).
            total_length = (self.corner_stack_end_idx - self.corner_stack_start_idx) * 10
            # Normalize the centroid distance to a 0-1 scale.
            if total_length > 0:               
               rotation_centroid = centroid_distance / total_length
        else:
            rotation_centroid = 0

        self.corner_count_max_rot = corner_count_max_rot
        self.rotation_centroid = rotation_centroid

        start_idx = self.sector_start.index
        end_idx = self.sector_end.index
        total_time = 0.0
        cs = self.sector_start
        visited = 0
        while True:
            if cs.samples > 0:
                speed_kph = cs.speed
                speed_ms = speed_kph * 1000 / 3600
                if speed_ms <= 0:
                    raise ValueError(f"Invalid speed for sector time: {speed_kph}")
                time_segment = 10.0 / speed_ms
                total_time += time_segment
            if cs.index == end_idx:
                break
            cs = cs.next_segment
            visited += 1
            if visited > len(self.segments):
                raise ValueError("Sector benchmark time loop overflow")
        self.sector_time = total_time
        

    def __str__(self):
        start_idx = self.sector_start.index
        end_idx = self.sector_end.index
        first_max_rot_idx = self.first_max_rot.index if self.first_max_rot else "N/A"
        end_phase = self.corner_stack_end.phase if self.corner_stack_end else None
        return (f"SectorBenchmark(Start: {start_idx}, End: {end_idx}, "
                f"Time: {self.sector_time:.3f}s, MinSpeed: {self.min_speed:.1f} kph, "
                f"RotationCentroid: {self.rotation_centroid:.3f}, MaxRotCount: {self.corner_count_max_rot}, "
                f"FirstMaxRotIdx: {first_max_rot_idx}, CornerEndPhase: {end_phase})"
                f"BrakingStart: {self.braking_start_idx}, CornerStackStart: {self.corner_stack_start_idx}, CornerStackEnd: {self.corner_stack_end_idx}")
