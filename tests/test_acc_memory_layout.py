# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""ACC's graphics page follows AC's only up to normalizedCarPosition."""

import ctypes

import pytest

from game_monitor.connectors.assetto_corsa.memory_layout import ACGraphics
from game_monitor.connectors.assetto_corsa_competizione.memory_layout import MAX_CARS, ACCGraphics, ACCPhysics

SHARED_HEAD = [name for name, _ in ACGraphics._fields_[: [n for n, _ in ACGraphics._fields_].index("normalizedCarPosition") + 1]]


@pytest.mark.parametrize("name", SHARED_HEAD)
def test_the_fields_ac_and_acc_share_sit_at_the_same_offsets(name):
    assert getattr(ACCGraphics, name).offset == getattr(ACGraphics, name).offset


def test_every_cars_position_follows_the_count_of_active_cars():
    assert ACCGraphics.activeCars.offset == ACCGraphics.normalizedCarPosition.offset + 4
    assert ACCGraphics.carCoordinates.offset == ACCGraphics.activeCars.offset + 4
    assert ACCGraphics.carID.offset == ACCGraphics.carCoordinates.offset + MAX_CARS * 3 * 4
    assert ACCGraphics.playerCarID.offset == ACCGraphics.carID.offset + MAX_CARS * 4


def _graphics_with_cars(car_ids, player):
    graphics = ACCGraphics()
    graphics.activeCars = len(car_ids)
    for index, car_id in enumerate(car_ids):
        graphics.carID[index] = car_id
        graphics.carCoordinates[index][0] = 10.0 * car_id
        graphics.carCoordinates[index][1] = 100.0 + car_id
        graphics.carCoordinates[index][2] = -10.0 * car_id
    graphics.playerCarID = player
    return graphics


def test_the_players_position_is_the_entry_carrying_the_players_car_id():
    graphics = _graphics_with_cars([3, 7, 1], player=7)
    assert graphics.player_coordinates() == pytest.approx((70.0, 107.0, -70.0))


def test_a_player_missing_from_the_active_cars_is_loud():
    with pytest.raises(ValueError):
        _graphics_with_cars([3, 1], player=7).player_coordinates()


def test_acc_publishes_the_rpm_limit_as_a_whole_number():
    assert ACCPhysics.currentMaxRpm.size == ctypes.sizeof(ctypes.c_int)
    physics = ACCPhysics()
    physics.currentMaxRpm = 7000
    assert physics.currentMaxRpm == 7000
