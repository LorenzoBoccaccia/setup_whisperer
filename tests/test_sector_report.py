# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The sector report accounts for every metre and millisecond of the lap.

Driven by a synthetic two-corner circuit whose first corner's braking zone straddles the start/finish line, and by the frame quirks real sims publish there."""

import dataclasses
import pickle
import re
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from coaching.aero_stall import CompressionStalls, MappedStalls
from coaching.telemetry_report import _plateau, build_telemetry_report, phase_runs
from models.core.aero_stall_source import AeroStallFromLoads
from models.core.game_quirks import GameContext
from models.session import SessionFlag, SessionStatus, TelemetrySession
from models.telemetry import LapFrames, PlayerTelemetry
from models.track import PHASE_END, PHASE_TRANSITION, PHASE_UNKNOWN, SegmentedLap, SegmentedTrack
from synthetic_circuit import PATH_LENGTH_M, WHEELBASE_M, Driver, Quirks, drive_lap

# The way an LMU AI reference lap arrives: first frame late with its distance
# reset, closing frames stuck just past the lap length.
REFERENCE_QUIRKS = Quirks(first_frame_time_s=0.18, tail_m=1.6, stuck_frames=3)
SLOWER = Driver(lateral_grip=14.0, braking=7.0)


def _reference(lap=None) -> SegmentedLap:
    reference = SegmentedLap(PATH_LENGTH_M, tyre_compound="Medium")
    reference.put_data(lap or drive_lap(quirks=REFERENCE_QUIRKS))
    return reference


def _report(reference: SegmentedLap, player, game_context=None) -> list:
    track = SegmentedTrack("Synthetic", "Stadium", PATH_LENGTH_M)
    track.reference_lap = reference
    session = TelemetrySession(
        session_id=uuid4(),
        simulator_name="Synthetic",
        track_name="Stadium",
        track_length_meters=PATH_LENGTH_M,
        status=SessionStatus.PRACTICE,
        flag=SessionFlag.GREEN,
        session_time_seconds=0.0,
        track_wetness_bucket=0,
        track_temp_bucket=1,
        player_car_name=player.car_name,
        player_car_class="GT3",
        player_name="tester",
        player_compound='{"fl": "Medium", "fr": "Medium", "rl": "Medium", "rr": "Medium"}',
    )
    return build_telemetry_report(
        segmented_lap=reference,
        telemetry_lap=player,
        track_info=track,
        session_info=session,
        wetness_bucket=0,
        temp_bucket=1,
        game_context=game_context,
    )


def _delta_ms(line: str) -> int:
    if "matches reference" in line:
        return 0
    match = re.search(r"Player (slower|faster) than reference by (\d+) ms", line)
    return int(match.group(2)) * (1 if match.group(1) == "slower" else -1)


def _line(block: str, prefix: str) -> str:
    return next(line for line in block.splitlines() if line.startswith(prefix))


def _sector_deltas(blocks) -> list:
    return [_delta_ms(_line(block, "Segment Delta:")) for block in blocks]


class TestSectorSpans(unittest.TestCase):
    def setUp(self):
        self.reference = _reference()
        self.spans = self.reference.sector_spans()

    def test_spans_tile_the_lap_exactly_once(self):
        self.assertGreaterEqual(len(self.spans), 2)
        for span, following in zip(self.spans, self.spans[1:] + self.spans[:1]):
            self.assertAlmostEqual(span.end_m % PATH_LENGTH_M, following.start_m)
        self.assertAlmostEqual(sum(span.end_m - span.start_m for span in self.spans), PATH_LENGTH_M)

    def test_the_first_span_holds_the_line(self):
        self.assertGreater(self.spans[0].end_m, PATH_LENGTH_M)
        self.assertTrue(all(span.end_m <= PATH_LENGTH_M for span in self.spans[1:]))

    def test_benchmark_lookup_agrees_with_the_spans(self):
        for span in self.spans:
            distance = span.start_m
            while distance < span.end_m:
                lap_distance = distance % PATH_LENGTH_M
                self.assertIs(self.reference.get_sector_benchmark_at_distance(lap_distance), span.benchmark)
                distance += 5.0

    def test_phase_runs_tile_their_span(self):
        for span in self.spans:
            runs = phase_runs(span)
            self.assertEqual(runs[0].start_m, span.start_m)
            self.assertEqual(runs[-1].end_m, span.end_m)
            for run, following in zip(runs, runs[1:]):
                self.assertEqual(run.end_m, following.start_m)
                self.assertNotEqual(run.phase, following.phase)
            self.assertFalse({run.phase for run in runs} & {PHASE_END, PHASE_TRANSITION, PHASE_UNKNOWN})


class TestSectorReportAccountsForTheWholeLap(unittest.TestCase):
    def setUp(self):
        self.reference = _reference()

    def test_sector_deltas_add_up_to_the_lap_delta(self):
        blocks = _report(self.reference, drive_lap(SLOWER))
        lap_delta = _delta_ms(_line(blocks[0], "Lap Delta:"))
        deltas = _sector_deltas(blocks)
        self.assertGreater(lap_delta, 100)
        # Each sector is rounded to the millisecond on its own.
        self.assertLessEqual(abs(sum(deltas) - lap_delta), len(deltas))

    def test_phase_deltas_add_up_to_their_sector(self):
        for block in _report(self.reference, drive_lap(SLOWER)):
            phases = [
                _delta_ms(line)
                for line in block.splitlines()
                if re.match(r"(Acceleration|Braking|Entry|Max Rotation|Exit) Delta:", line)
            ]
            self.assertTrue(phases)
            self.assertLessEqual(abs(sum(phases) - _delta_ms(_line(block, "Segment Delta:"))), len(phases))

    def test_the_sector_across_the_line_is_reported_whatever_the_player_frames(self):
        # One lap's frames stop half a metre short of the lap length, the other's
        # run two metres past it, so only one of them ever reaches the 10 m bin
        # the lap length rounds up into. That bin must not decide the sectors.
        short = _report(self.reference, drive_lap(SLOWER, Quirks(tail_m=-0.5)))
        long = _report(self.reference, drive_lap(SLOWER, Quirks(tail_m=2.0)))
        self.assertEqual(len(short), len(self.reference.sector_spans()))
        self.assertEqual(len(long), len(short))

    def test_a_reference_whose_line_bins_mix_both_ends_of_the_lap_stays_within_a_lap(self):
        # Closing frames wrapped to distance zero must not put end-of-lap times
        # into the first bin.
        reference = _reference(drive_lap(quirks=Quirks(first_frame_time_s=0.18, tail_m=2.0, wrapped_frames=3)))
        self.assertGreater(reference.segments[0].elapsed_time, 1000.0)
        player = drive_lap(SLOWER, Quirks(tail_m=2.0, glitch_back_m=6.0))
        blocks = _report(reference, player)
        lap_delta = _delta_ms(_line(blocks[0], "Lap Delta:"))
        deltas = _sector_deltas(blocks)
        shorter_lap_ms = min(player.lap_time_seconds, reference.lap_time) * 1000.0
        self.assertTrue(all(abs(delta) < shorter_lap_ms for delta in deltas))
        self.assertLessEqual(abs(sum(deltas) - lap_delta), len(deltas))

    def test_a_lap_against_itself_is_level_everywhere(self):
        lap = drive_lap(quirks=REFERENCE_QUIRKS)
        for block in _report(_reference(lap), lap):
            self.assertEqual(_delta_ms(_line(block, "Segment Delta:")), 0)
            self.assertTrue(_line(block, "Sector Min Speed Kph:").endswith("(+0.0)"))

    def test_the_minimum_speed_names_both_laps(self):
        for block in _report(self.reference, drive_lap(SLOWER)):
            line = _line(block, "Sector Min Speed Kph:")
            match = re.fullmatch(r"Sector Min Speed Kph: Ref ([\d.]+) / Player ([\d.]+) \(([+-][\d.]+)\)", line)
            self.assertIsNotNone(match, line)
            reference, player, delta = (float(group) for group in match.groups())
            self.assertAlmostEqual(player - reference, delta, delta=0.11)
            self.assertLess(player, reference)

    def test_corners_are_named_by_the_way_the_circuit_turns(self):
        # The synthetic circuit is clockwise: both hairpins are right-handers.
        for block in _report(self.reference, drive_lap(SLOWER)):
            usage = [line for line in block.splitlines() if line.startswith("Track Usage")]
            self.assertTrue(usage)
            for line in usage:
                self.assertIn("right corner", line)

    def test_transition_times_are_never_negative(self):
        for block in _report(self.reference, drive_lap(SLOWER)):
            for seconds in re.findall(r" in (-?[\d.]+)s", block):
                self.assertGreaterEqual(float(seconds), 0.0)

    def test_a_lap_time_belonging_to_another_lap_is_refused(self):
        with self.assertRaises(ValueError):
            _report(self.reference, drive_lap(SLOWER, lap_time_scale=1.02))

    def test_a_small_clock_disagreement_is_shown_and_still_adds_up(self):
        player = drive_lap(SLOWER, lap_time_scale=1.005)
        blocks = _report(self.reference, player)
        self.assertIn("Player frames", _line(blocks[0], "Lap Clock:"))
        lap_delta = _delta_ms(_line(blocks[0], "Lap Delta:"))
        self.assertEqual(lap_delta, round((player.lap_time_seconds - self.reference.lap_time) * 1000.0))
        self.assertLessEqual(abs(sum(_sector_deltas(blocks)) - lap_delta), len(blocks))


def _stat_block(block: str, header: str) -> dict:
    """{label: average} of the stats block that starts with `header`."""
    lines = block.splitlines()
    start = lines.index(f"{header}:")
    averages = {}
    for line in lines[start + 1 :]:
        match = re.match(r"  (\w+) Avg\w+: (-?[\d.]+)", line)
        if not match:
            break
        averages[match.group(1)] = float(match.group(2))
    return averages


def _with_wheels(lap, **wheel_fields):
    """The lap with every wheel of every frame carrying `wheel_fields`."""
    frames = [
        dataclasses.replace(frame, wheels=[dataclasses.replace(w, **wheel_fields) for w in frame.wheels])
        for frame in lap.frames
    ]
    return dataclasses.replace(lap, frames=LapFrames.of(PlayerTelemetry, frames))


class TestChassisChannels(unittest.TestCase):
    """G-forces, wheel load and front wheel angle, per phase, for the copy report only."""

    def setUp(self):
        self.reference = _reference()
        self.blocks = _report(self.reference, drive_lap(SLOWER))

    def test_every_phase_is_characterised_on_every_channel(self):
        for block in self.blocks:
            phases = re.findall(r"^Suspension Compression Stats (.+):$", block, re.MULTILINE)
            self.assertTrue(phases)
            for phase in phases:
                self.assertEqual(set(_stat_block(block, f"G-Force Stats {phase}")), {"Longitudinal", "Lateral"})
                self.assertEqual(set(_stat_block(block, f"Front Wheel Angle Stats {phase}")), {"FL", "FR"})
                self.assertEqual(set(_stat_block(block, f"Yaw Rate Stats {phase}")), {"Yaw"})

    def test_a_right_hander_reads_right_on_every_channel(self):
        # Both hairpins turn right: the car is pulled right and the fronts point right.
        for block in self.blocks:
            self.assertIn("right corner", block)
            g_force = _stat_block(block, "G-Force Stats Max Rotation")
            wheel_angle = _stat_block(block, "Front Wheel Angle Stats Max Rotation")
            self.assertLess(g_force["Lateral"], -1.0)
            self.assertLess(wheel_angle["FL"], 0.0)
            self.assertLess(wheel_angle["FR"], 0.0)
            self.assertLess(_stat_block(block, "Yaw Rate Stats Max Rotation")["Yaw"], 0.0)

    def test_a_car_turning_as_its_wheels_point_has_a_gain_of_one_over_its_wheelbase(self):
        # The synthetic car follows its path exactly: yaw rate = speed * curvature
        # and front wheel angle = atan(wheelbase * curvature).
        for block in self.blocks:
            for phase in ("Entry", "Max Rotation", "Exit"):
                if f"Yaw Gain Stats {phase}:" in block:
                    gain = _stat_block(block, f"Yaw Gain Stats {phase}")["Gain"]
                    self.assertAlmostEqual(gain, 1.0 / WHEELBASE_M, delta=0.005)

    def test_the_gain_leaves_out_frames_with_the_fronts_straight(self):
        # Straights carry no yaw gain block: the fronts are never turned there.
        for block in self.blocks:
            if "Yaw Rate Stats Acceleration:" in block:
                self.assertNotIn("Yaw Gain Stats Acceleration:", block)

    def test_braking_reads_negative_and_acceleration_positive(self):
        for block in self.blocks:
            self.assertLess(_stat_block(block, "G-Force Stats Braking")["Longitudinal"], -0.5)
            if "G-Force Stats Acceleration:" in block:
                self.assertGreater(_stat_block(block, "G-Force Stats Acceleration")["Longitudinal"], 0.0)

    def test_the_header_defines_every_figure_it_reports(self):
        header = self.blocks[0].split("Sector: 1")[0]
        for term in ("Report Legend:", "NormTotalVar", "Longitudinal G", "Front Wheel Angle", "Yaw Rate",
                     "Yaw Gain: yaw rate / (speed x mean front wheel angle)", "Slip Angle", "Dynamic Rake"):
            self.assertIn(term, header)

    def test_a_lap_restored_from_storage_reports_without_them(self):
        stored = pickle.loads(pickle.dumps(drive_lap(SLOWER)))
        blocks = _report(self.reference, stored)
        report = "\n".join(blocks)
        self.assertEqual(len(blocks), len(self.blocks))
        for header in ("G-Force Stats", "Front Wheel Angle Stats", "Yaw Rate Stats", "Yaw Gain Stats"):
            self.assertNotIn(header, report)

    def test_a_channel_no_frame_carries_leaves_only_its_own_block_out(self):
        report = "\n".join(_report(self.reference, _with_wheels(drive_lap(SLOWER), steer_angle_rad=None)))
        self.assertNotIn("Front Wheel Angle Stats", report)
        self.assertIn("G-Force Stats", report)

    def test_a_channel_missing_from_some_frames_is_refused(self):
        lap = drive_lap(SLOWER)
        frames = list(lap.frames)
        frames[len(frames) // 3] = dataclasses.replace(frames[len(frames) // 3], lateral_g=None)
        broken = dataclasses.replace(lap, frames=LapFrames.of(PlayerTelemetry, frames))
        with self.assertRaises(ValueError):
            _report(self.reference, broken)


class TestAeroLines(unittest.TestCase):
    """Each sector carries what the lap's aero estimate says of it, under the estimate's own legend."""

    def setUp(self):
        self.reference = _reference()
        self.lap = drive_lap(SLOWER)
        distances = self.lap.frame_column("lap_distance_meters")
        first_sector = self.reference.sector_spans()[0]
        self.in_first_sector = (distances >= first_sector.start_m) & (distances < first_sector.start_m + 20.0)

    def _lines(self, aero):
        context = GameContext(
            game_name="Assetto Corsa",
            connector="AssettoCorsaConnector",
            aero_stall=AeroStallFromLoads(load_name="tyre load", whole_contact_force=True),
        )
        with patch("coaching.telemetry_report.aero_stall.estimate", return_value=aero):
            report = "\n".join(_report(self.reference, self.lap, game_context=context))
        return report, report.splitlines()

    def test_a_sector_where_the_map_stalled_the_car_says_how_long_and_how_much_of_its_downforce(self):
        count = self.in_first_sector.size
        aero = MappedStalls(
            load_name="tyre load",
            downforce_lost=np.where(self.in_first_sector, 0.06, 0.0),
            stalled=self.in_first_sector,
            off_ground=np.zeros((count, 2), dtype=bool),
            seconds=np.full(count, 0.02),
        )
        report, lines = self._lines(aero)
        stall_lines = [line for line in lines if line.startswith("Aero loss:")]
        self.assertEqual(len(stall_lines), 1)
        self.assertRegex(stall_lines[0], r"^Aero loss: for \d+\.\ds the car was losing up to 6% of its downforce$")
        self.assertIn("Aero loss: seconds in the sector above 100 km/h", report)
        self.assertIn("the car's tyre load beyond what its weight, g-forces and the road's slope account for", report)

    def test_an_assumed_stall_says_how_long_and_from_which_marks(self):
        aero = CompressionStalls(
            stalled=self.in_first_sector, seconds=np.full(self.in_first_sector.size, 0.02), front_mm=40.0, rear_mm=50.0
        )
        report, lines = self._lines(aero)
        stall_lines = [line for line in lines if line.startswith("Aero loss:")]
        self.assertEqual(len(stall_lines), 1)
        self.assertRegex(stall_lines[0], r"^Aero loss: for \d+\.\ds the car rode past its stall marks$")
        self.assertIn("not measured: an axle's mean suspension travel was past 40 mm front or 50 mm rear", report)

    def test_a_lap_that_cannot_carry_an_estimate_says_nothing_of_aero(self):
        report, _ = self._lines(None)
        self.assertNotIn("Aero loss", report)


class TestCarBalanceNote(unittest.TestCase):
    """The header closes on the car as a coupled system, right after the game's caveats."""

    NOTE = "Car Balance: The car is a coupled system with finite grip"

    def setUp(self):
        self.reference = _reference()
        self.lap = drive_lap(SLOWER)

    def test_the_note_follows_the_quirks(self):
        context = GameContext(game_name="Assetto Corsa", connector="AssettoCorsaConnector")
        lines = _report(self.reference, self.lap, game_context=context)[0].splitlines()
        note = next(index for index, line in enumerate(lines) if line.startswith(self.NOTE))

        self.assertEqual(lines[note - 1], "Game Quirks: none reported for this simulator.")
        self.assertTrue(lines[note].endswith("so no corner can be fixed in isolation."))

    def test_a_lap_with_no_game_behind_it_still_carries_the_note_once(self):
        report = "\n".join(_report(self.reference, self.lap))
        self.assertEqual(report.count(self.NOTE), 1)


def _with_aid(lap, channel, state_at):
    """The lap with `channel` on every frame set to `state_at(frame)`."""
    frames = [dataclasses.replace(frame, **{channel: state_at(frame)}) for frame in lap.frames]
    return dataclasses.replace(lap, frames=LapFrames.of(PlayerTelemetry, frames))


class TestAidActivation(unittest.TestCase):
    """ABS and TC activation per sector: share of length, seconds and speed range."""

    def setUp(self):
        self.reference = _reference()
        self.lap = drive_lap(SLOWER)
        self.spans = self.reference.sector_spans()

    def _lines(self, lap, label):
        return [_line(block, f"{label} Active:") for block in _report(self.reference, lap)]

    def _active_run(self, span, in_run):
        """Distance, seconds and speeds of the frames `in_run`, each standing for the stretch to the next frame."""
        track = sorted(
            (
                (frame.lap_distance_meters + (PATH_LENGTH_M if frame.lap_distance_meters < span.start_m else 0.0), frame)
                for frame in self.lap.frames
                if span.start_m <= frame.lap_distance_meters + (PATH_LENGTH_M if frame.lap_distance_meters < span.start_m else 0.0) < span.end_m
            ),
            key=lambda item: item[0],
        )
        active = [k for k, (_, frame) in enumerate(track) if in_run(frame)]
        first, after = track[active[0]], track[active[-1] + 1]
        speeds = [track[k][1].speed_kph for k in active]
        return (
            after[0] - first[0],
            (after[1].time_from_lap_start_ms - first[1].time_from_lap_start_ms) / 1000.0,
            min(speeds),
            max(speeds),
        )

    def test_an_aid_that_never_intervened_is_not_active(self):
        for channel, label in (("abs_active", "ABS"), ("tc_active", "TC")):
            lap = _with_aid(self.lap, channel, lambda frame: False)
            self.assertEqual(self._lines(lap, label), [f"{label} Active: not active"] * len(self.spans))

    def test_a_sim_without_the_channel_says_it_is_not_available(self):
        for channel, label in (("abs_active", "ABS"), ("tc_active", "TC")):
            lap = _with_aid(self.lap, channel, lambda frame: None)
            self.assertEqual(self._lines(lap, label), [f"{label} Active: not available"] * len(self.spans))

    def test_an_aid_active_over_a_stretch_reports_its_length_time_and_speeds(self):
        in_run = lambda frame: 400.0 <= frame.lap_distance_meters < 500.0
        span = next(span for span in self.spans if span.start_m <= 400.0 and 500.0 <= span.end_m)
        distance_m, time_s, slowest, fastest = self._active_run(span, in_run)
        for channel, label in (("abs_active", "ABS"), ("tc_active", "TC")):
            lines = self._lines(_with_aid(self.lap, channel, in_run), label)
            self.assertEqual(sum("not active" in line for line in lines), len(self.spans) - 1)
            match = re.fullmatch(
                rf"{label} Active: ([\d.]+)% of the sector length, ([\d.]+) s, between ([\d.]+) and ([\d.]+) km/h",
                next(line for line in lines if "not active" not in line),
            )
            self.assertIsNotNone(match)
            share, seconds, lowest, highest = (float(group) for group in match.groups())
            self.assertAlmostEqual(share, 100.0 * distance_m / (span.end_m - span.start_m), delta=0.05)
            self.assertAlmostEqual(seconds, time_s, delta=0.005)
            self.assertAlmostEqual(lowest, slowest, delta=0.05)
            self.assertAlmostEqual(highest, fastest, delta=0.05)
            self.assertLess(lowest, highest)

    def test_an_aid_active_across_the_line_is_measured_in_one_run(self):
        in_run = lambda frame: frame.lap_distance_meters >= 1300.0 or frame.lap_distance_meters < 60.0
        span = next(span for span in self.spans if span.end_m > PATH_LENGTH_M)
        distance_m, _, _, _ = self._active_run(span, in_run)
        line = next(line for line in self._lines(_with_aid(self.lap, "abs_active", in_run), "ABS") if "not active" not in line)
        share = float(re.search(r": ([\d.]+)%", line).group(1))
        self.assertAlmostEqual(share, 100.0 * distance_m / (span.end_m - span.start_m), delta=0.05)

    def test_a_channel_missing_from_some_frames_is_refused(self):
        lap = _with_aid(self.lap, "tc_active", lambda frame: None if frame.lap_distance_meters < 700.0 else False)
        with self.assertRaises(ValueError):
            _report(self.reference, lap)


class TestPlateau(unittest.TestCase):
    def test_a_step_settles_where_the_new_level_begins(self):
        times = np.arange(0.0, 2.0, 0.02)
        series = [(t, 0.0 if t < 0.3 else 10.0) for t in times]
        level, settle_s = _plateau(series)
        self.assertAlmostEqual(level, 10.0)
        self.assertAlmostEqual(settle_s, 0.3, places=6)

    def test_a_phase_too_short_to_hold_a_plateau_does_not_settle(self):
        series = [(t, 5.0) for t in np.arange(0.0, 0.3, 0.02)]
        self.assertIsNone(_plateau(series)[1])

    def test_settling_always_falls_inside_the_phase(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            times = np.cumsum(rng.uniform(0.01, 0.05, size=rng.integers(3, 150)))
            times -= times[0] - rng.uniform(0.0, 0.03)
            values = np.cumsum(rng.normal(0.0, 1.0, size=times.size))
            _, settle_s = _plateau(list(zip(times, values)))
            if settle_s is not None:
                self.assertGreaterEqual(settle_s, 0.0)
                self.assertLessEqual(settle_s, times[-1])


if __name__ == "__main__":
    unittest.main()
