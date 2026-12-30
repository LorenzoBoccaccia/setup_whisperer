# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where the car's aero stalls, mapped over front ride height and rake from loads where the sim has them; stalls
assumed from compression where not."""

import dataclasses

import numpy as np
import pytest

from coaching import aero_stall
from coaching.aero_stall import CompressionStalls, LapMotion, MappedStalls, mapped_stalls, stalls_from_compression
from models.core.aero_stall_source import AeroStallFromCompression, AeroStallFromLoads
from models.telemetry import WheelData
from player_laps import player_frame, player_lap

RATE_HZ = 50.0
WEIGHT_N = 13000.0
FRONT_SHARE, TRANSFER = 0.48, 0.09
FRONT_AERO, REAR_AERO = 1.0, 1.4  # N per (m/s)^2 on each axle
TYRE_STIFFNESS = 150000.0  # N per m of suspension travel per corner
CORNER_KPH = 80.0
PITCH_TRANSFER = 400.0  # N moved from the rear to the front axle per rad/s^2 of nose-down pitch acceleration
HILL_CLIMB = 0.15  # sine of a steep hill's slope
TYRE_LOADS = AeroStallFromLoads(load_name="tyre load", whole_contact_force=True)
SUSPENSION_FORCES = AeroStallFromLoads(load_name="suspension force", whole_contact_force=False)


def _driven(
    front_stall_above_mm=None, front_stall_above_rake_mm=None, rear_lift_above_rake_mm=None, front_aero=FRONT_AERO,
    rear_aero=REAR_AERO, rough=(), pitching=(), hills=(), jumps=(), braking_sway=0.0, links_carry_n_per_g=0.0,
    platform_mm_per_g=8.0, dive_rad_per_g=0.0, seconds=240.0, seed=3,
):
    """A car lapping straights, braking zones and an 80 km/h corner.

    Its front settles from 75 mm towards 55 mm as the downforce builds and the rear from 90 mm towards 75 mm; the nose
    rises `platform_mm_per_g` per g of accelerating and dives as much braking, the tail the other way.
    `front_stall_above_mm` halves the front's aero wherever the front rides higher, `front_stall_above_rake_mm` wherever
    the rake passes it - a dive the car meets only braking hard; `rear_lift_above_rake_mm` doubles the rear's - a lift,
    with a negative `rear_aero` - wherever the rake passes it. The body leans `dive_rad_per_g` against the road per g,
    nose down braking, and the vertical g is read along its up axis, which leans with it.

    `rough` windows shake the suspension like a kerb would, at 12 Hz; `pitching` windows rock the body over a crest at
    2 Hz, which moves load between the axles and none of the aero. `hills` windows climb HILL_CLIMB: the speed keeps its
    profile, so the tyres push harder by gravity's pull and shift more weight than the longitudinal g says. In `jumps`
    windows the car flies: no tyre carries anything. `braking_sway` swings that many newtons between the axles at 1 Hz
    while braking, from a different start in every braking zone, more than the fit follows. `links_carry_n_per_g` takes that much per g of weight shift off the front's load,
    as suspension links do to a suspension force.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, seconds, 1.0 / RATE_HZ)
    phase = t % 20.0
    top = 250.0 - CORNER_KPH
    speed = np.where(phase < 12, CORNER_KPH + phase * top / 12, np.where(phase < 15, 250 - (phase - 12) * top / 3, CORNER_KPH)) / 3.6
    longitudinal = np.gradient(speed, t) / 9.81
    lateral = np.where(phase >= 15, 1.5, 0.0) + rng.normal(0, 0.02, t.size)
    vertical = rng.normal(0, 0.03, t.size)
    settled = (speed / 70.0) ** 2
    pitched = platform_mm_per_g * longitudinal
    ride_height = np.column_stack([75 - 20 * settled + pitched, 90 - 15 * settled - pitched])
    ride_height += rng.normal(0, 0.3, ride_height.shape)
    rake = ride_height[:, 1] - ride_height[:, 0]
    pitch_rate = np.zeros(t.size)
    for start, end in pitching:
        window = (t >= start) & (t < end)
        pitch_rate[window] = 0.5 * np.sin(2 * np.pi * 2 * t[window])
    nose_down_acceleration = -np.gradient(pitch_rate, t)
    front_coefficient = np.full(t.size, front_aero)
    rear_coefficient = np.full(t.size, rear_aero)
    if front_stall_above_mm is not None:
        front_coefficient[ride_height[:, 0] > front_stall_above_mm] *= 0.5
    if front_stall_above_rake_mm is not None:
        front_coefficient[rake > front_stall_above_rake_mm] *= 0.5
    if rear_lift_above_rake_mm is not None:
        rear_coefficient[rake > rear_lift_above_rake_mm] *= 2.0
    climb = np.zeros(t.size)
    for start, end in hills:
        climb[(t >= start) & (t < end)] = HILL_CLIMB
    pushed = longitudinal + climb
    braking = (phase >= 12) & (phase < 15)
    sway_phase = rng.uniform(0, 2 * np.pi, int(seconds // 20) + 1)[(t // 20).astype(int)]
    moved = PITCH_TRANSFER * nose_down_acceleration + np.where(braking, braking_sway * np.sin(2 * np.pi * t + sway_phase), 0.0)
    front = WEIGHT_N * (FRONT_SHARE * (1 + vertical) - TRANSFER * pushed + 0.01 * lateral**2) + front_coefficient * speed**2 + moved
    rear = WEIGHT_N * ((1 - FRONT_SHARE) * (1 + vertical) + TRANSFER * pushed - 0.01 * lateral**2) + rear_coefficient * speed**2 - moved
    front += links_carry_n_per_g * pushed
    for start, end in jumps:
        flying = (t >= start) & (t < end)
        front[flying], rear[flying] = 0.0, 0.0
    load = np.column_stack([front / 2, front / 2, rear / 2, rear / 2]) + rng.normal(0, 40.0, (t.size, 4))
    travel = load / TYRE_STIFFNESS
    for start, end in rough:
        window = (t >= start) & (t < end)
        travel[window] += 0.01 * np.sin(2 * np.pi * 12 * t[window])[:, None]
    distance = np.concatenate([[0.0], np.cumsum(speed[1:] * np.diff(t))])
    lean = dive_rad_per_g * longitudinal
    return LapMotion(
        time_s=t, speed_ms=speed, longitudinal_g=longitudinal, lateral_g=lateral, vertical_g=vertical - longitudinal * lean,
        climb=climb, pitch_rad=np.arcsin(climb) + lean, distance_m=distance, travel_m=travel, load_n=load,
        ride_height_mm=ride_height, frame_moment=np.arange(t.size),
    )


def _within(motion, values, start, end):
    return values[(motion.time_s >= start) & (motion.time_s < end)]


def _kph(motion):
    return motion.speed_ms * 3.6


def test_a_front_that_loses_half_its_downforce_riding_high_is_a_stall_wherever_the_car_rides_there():
    motion = _driven(front_stall_above_mm=70.0)
    stalls = mapped_stalls(motion, TYRE_LOADS)
    high, low = motion.ride_height_mm[:, 0] > 72.0, motion.ride_height_mm[:, 0] < 67.0
    assert stalls.stalled[high & (_kph(motion) > 110.0)].mean() > 0.95
    assert not stalls.stalled[low].any()


def test_the_loss_is_a_share_of_the_car_downforce():
    motion = _driven(front_stall_above_mm=70.0)
    stalls = mapped_stalls(motion, TYRE_LOADS)
    at = (motion.ride_height_mm[:, 0] > 73.0) & (_kph(motion) > 110.0)
    assert np.median(stalls.downforce_lost[at]) == pytest.approx(0.5 * FRONT_AERO / (FRONT_AERO + REAR_AERO), abs=0.03)


def test_a_stall_region_counts_over_kerbs_too():
    motion = _driven(front_stall_above_mm=70.0, rough=[(62.0, 63.0)])
    stalls = mapped_stalls(motion, TYRE_LOADS)
    assert _within(motion, stalls.stalled, 62.2, 62.8).all()


def test_a_car_whose_lift_grows_is_stalled_too():
    motion = _driven(rear_aero=-0.3, rear_lift_above_rake_mm=35.0)
    stalls = mapped_stalls(motion, TYRE_LOADS)
    nose_down = motion.rake_mm > 42.0
    assert stalls.stalled[nose_down & motion.calm & (_kph(motion) > 130.0)].mean() > 0.95
    assert not stalls.stalled[motion.rake_mm < 30.0].any()


def test_weight_moved_by_braking_climbing_and_pitching_is_no_stall():
    motion = _driven(hills=[(60.0, 66.0)], pitching=[(100.0, 110.0)], braking_sway=500.0)
    assert not mapped_stalls(motion, TYRE_LOADS).stalled.any()


def test_a_body_leaning_against_the_road_is_no_stall():
    assert not mapped_stalls(_driven(dive_rad_per_g=0.02), TYRE_LOADS).stalled.any()


def test_a_stall_met_only_braking_is_read_however_far_the_body_leans():
    motion = _driven(front_stall_above_rake_mm=40.0, dive_rad_per_g=0.02)
    stalls = mapped_stalls(motion, TYRE_LOADS)
    upright = mapped_stalls(_driven(front_stall_above_rake_mm=40.0), TYRE_LOADS)
    assert stalls.stalled[(motion.rake_mm > 43.0) & motion.calm & (_kph(motion) > 130.0)].mean() > 0.95
    assert np.array_equal(stalls.stalled, upright.stalled)


def test_loads_the_suspension_links_bypass_are_no_stall_when_the_source_says_so():
    motion = _driven(links_carry_n_per_g=700.0)
    assert not mapped_stalls(motion, SUSPENSION_FORCES).stalled.any()
    assert mapped_stalls(motion, TYRE_LOADS).stalled.any()


def test_a_car_without_aero_never_stalls():
    assert not mapped_stalls(_driven(front_aero=0.0, rear_aero=0.0), TYRE_LOADS).stalled.any()


def test_a_stiff_car_whose_platform_hardly_moves_is_mapped_all_the_same():
    motion = _driven(front_stall_above_mm=70.0, platform_mm_per_g=1.0)
    stalls = mapped_stalls(motion, TYRE_LOADS)
    high, low = motion.ride_height_mm[:, 0] > 72.0, motion.ride_height_mm[:, 0] < 67.0
    assert np.isfinite(stalls.downforce_lost[motion.calm & motion.at_speed]).all()
    assert stalls.stalled[high & (_kph(motion) > 110.0)].any()
    assert not stalls.stalled[low].any()


def test_a_car_in_the_air_is_off_the_ground_for_that_long_and_never_stalled_around_it():
    motion = _driven(front_stall_above_mm=70.0, jumps=[(64.0, 64.3)])
    stalls = mapped_stalls(motion, TYRE_LOADS)
    flying = (motion.time_s >= 64.0) & (motion.time_s < 64.3)
    assert stalls.off_ground[flying].all() and not stalls.off_ground[~flying].any()
    assert not _within(motion, stalls.stalled, 63.9, 64.4).any()
    seconds = f"{flying.sum() / RATE_HZ:.2f} s"
    assert stalls.sector_lines(np.flatnonzero((motion.time_s >= 64.0) & (motion.time_s < 64.3))) == [
        f"Front Axle Off The Ground: {seconds}",
        f"Rear Axle Off The Ground: {seconds}",
    ]


def test_a_load_estimate_without_loads_is_loud():
    motion = _driven()
    with pytest.raises(ValueError):
        mapped_stalls(dataclasses.replace(motion, load_n=np.full_like(motion.load_n, np.nan)), TYRE_LOADS)


def _stalls_of(downforce_lost, stalled, off_ground, seconds):
    return MappedStalls(
        load_name="tyre load",
        downforce_lost=np.array(downforce_lost),
        stalled=np.array(stalled),
        off_ground=np.array(off_ground),
        seconds=np.array(seconds),
    )


def test_a_sector_says_how_long_the_car_stalled_and_the_most_of_its_downforce_it_lost():
    stalls = _stalls_of(
        downforce_lost=[0.02, 0.06, 0.05, np.nan],
        stalled=[False, True, True, False],
        off_ground=np.zeros((4, 2), dtype=bool),
        seconds=[0.9] * 4,
    )
    assert stalls.sector_lines([0, 1, 2, 3]) == ["Aero loss: for 1.8s the car was losing up to 6% of its downforce"]
    assert stalls.sector_lines([0, 3]) == []


def test_a_stall_too_short_to_show_at_a_tenth_of_a_second_says_nothing():
    stalls = _stalls_of(downforce_lost=[0.1, 0.1], stalled=[True, True], off_ground=np.zeros((2, 2), dtype=bool), seconds=[0.02, 0.02])
    assert stalls.sector_lines([0, 1]) == []


def test_a_sector_says_how_long_each_axle_was_off_the_ground():
    stalls = _stalls_of(
        downforce_lost=[np.nan] * 4,
        stalled=[False] * 4,
        off_ground=[[True, False], [True, True], [False, False], [False, False]],
        seconds=[0.02] * 4,
    )
    assert stalls.sector_lines([0, 1, 2, 3]) == ["Front Axle Off The Ground: 0.04 s", "Rear Axle Off The Ground: 0.02 s"]
    assert stalls.sector_lines([2, 3]) == []


def test_a_moment_the_lap_read_twice_splits_its_seconds_between_its_frames():
    stalls = _stalls_of(
        downforce_lost=[0.1] * 3, stalled=[True] * 3, off_ground=[[False, False]] * 3, seconds=[0.2, 0.4, 0.2],
    ).on_frames(np.array([0, 1, 1, 2]))
    assert stalls.seconds.tolist() == [0.2, 0.2, 0.2, 0.2]
    assert stalls.sector_lines([0, 1, 2, 3])[0].startswith("Aero loss: for 0.8s the car")


def test_an_assumed_stall_says_how_long_the_car_rode_past_its_marks():
    stalls = CompressionStalls(stalled=np.array([True, True, False, False]), seconds=np.full(4, 0.5), front_mm=40.0, rear_mm=50.0)
    assert stalls.sector_lines([0, 1, 2, 3]) == ["Aero loss: for 1.0s the car rode past its stall marks"]
    assert stalls.sector_lines([2, 3]) == []


def test_either_axle_past_its_mark_at_speed_is_an_assumed_stall():
    motion = _driven()
    front_only = stalls_from_compression(motion, front_mm=1000 * motion.travel_m[:, :2].mean(1).max() - 0.5, rear_mm=1e9)
    rear_only = stalls_from_compression(motion, front_mm=1e9, rear_mm=1000 * motion.travel_m[:, 2:].mean(1).max() - 0.5)
    neither = stalls_from_compression(motion, front_mm=1e9, rear_mm=1e9)
    assert front_only.stalled.any() and rear_only.stalled.any() and not neither.stalled.any()
    assert np.all(motion.at_speed[front_only.stalled | rear_only.stalled])


def _wheels(travel_mm, load_n):
    return [
        WheelData(index=i, tyre_overall_temp_celsius=80.0, brake_temp_celsius=300.0, tyre_pressure_kpa=170.0,
                  suspension_travel_mm=travel_mm, slip_ratio=0.0, slip_angle_rad=0.0, rps=10.0, load_n=load_n)
        for i in range(4)
    ]


def _lap(*, vertical_g=0.0, class_label="gt3", travel_mm=45.0, speed_kph=200.0, load_n=None):
    return player_lap([
        player_frame(session_time_s=i / RATE_HZ, lap_distance_meters=float(i), speed_kph=speed_kph, longitudinal_g=0.0,
                     lateral_g=0.0, vertical_g=vertical_g, pitch_rad=0.0, class_label=class_label,
                     wheels=_wheels(travel_mm, load_n))
        for i in range(20)
    ])


ACC_MARKS = AeroStallFromCompression(travel_mm=(("gt3", 40.0, 50.0),))


def test_the_lap_is_judged_by_the_marks_of_its_own_class():
    assert aero_stall.estimate(_lap(travel_mm=45.0), ACC_MARKS).stalled.all()
    assert not aero_stall.estimate(_lap(travel_mm=35.0), ACC_MARKS).stalled.any()
    assert "past 40 mm front or 50 mm rear" in aero_stall.estimate(_lap(), ACC_MARKS).legend


def test_a_class_without_marks_carries_no_estimate():
    assert aero_stall.estimate(_lap(class_label="gt2"), ACC_MARKS) is None


def test_a_sim_that_cannot_show_its_aero_carries_no_estimate():
    assert aero_stall.estimate(_lap(), None) is None


def test_a_lap_from_storage_carries_no_estimate():
    assert aero_stall.estimate(_lap(vertical_g=None), TYRE_LOADS) is None


def test_a_lap_too_short_to_fit_carries_no_load_estimate():
    assert aero_stall.estimate(_lap(load_n=3000.0), TYRE_LOADS) is None
