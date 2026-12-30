# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The ACC logger's rows: one value per column, each from the field its column names."""

import csv

from game_monitor.connectors.assetto_corsa.memory_layout import AcsVec3
from game_monitor.connectors.assetto_corsa_competizione.memory_layout import ACCGraphics, ACCPhysics
from tools.acc_logger import acc_logger


def _pages():
    physics = ACCPhysics()
    physics.packetId = 41
    physics.speedKmh = 180.0
    physics.velocity[1] = 0.25
    physics.accG[1] = -0.5
    physics.pitch = 0.02
    physics.suspensionTravel[2] = 0.031
    physics.tyreContactPoint[3] = AcsVec3(1.0, 2.0, 3.0)
    physics.tyreContactNormal[3] = AcsVec3(0.0, 1.0, 0.0)
    graphics = ACCGraphics()
    graphics.packetId = 7
    graphics.status = acc_logger.LIVE
    graphics.activeCars = 2
    graphics.carID[0], graphics.carID[1] = 4, 9
    graphics.carCoordinates[1][0], graphics.carCoordinates[1][1], graphics.carCoordinates[1][2] = 12.0, 103.5, -40.0
    graphics.playerCarID = 9
    return physics, graphics


def test_a_row_has_a_value_for_every_column():
    assert len(acc_logger.row(*_pages(), wall_time_s=1.5)) == len(acc_logger.COLUMNS)


def test_each_value_comes_from_the_field_its_column_names():
    values = dict(zip(acc_logger.COLUMNS, acc_logger.row(*_pages(), wall_time_s=1.5)))
    assert values["physics_packet"] == 41 and values["graphics_packet"] == 7
    assert abs(values["speed_ms"] - 50.0) < 1e-4
    assert abs(values["vel_y"] - 0.25) < 1e-6
    assert abs(values["accG_1"] + 0.5) < 1e-6
    assert abs(values["pitch"] - 0.02) < 1e-6
    assert (values["pos_x"], values["pos_y"], values["pos_z"]) == (12.0, 103.5, -40.0)
    assert abs(values["wheel2_susp_travel_m"] - 0.031) < 1e-6
    assert (values["wheel3_contact_x"], values["wheel3_contact_y"], values["wheel3_contact_z"]) == (1.0, 2.0, 3.0)
    assert values["wheel3_normal_y"] == 1.0


def test_each_second_lands_in_its_own_chunk_with_its_header(tmp_path, monkeypatch):
    clock = iter([0.0, 0.5, 1.2, 1.4, 2.6])
    monkeypatch.setattr(acc_logger.time, "perf_counter", lambda: next(clock))
    writer = acc_logger.ChunkWriter(tmp_path / "session")
    for wall_time in (0.5, 1.2, 1.4, 2.6):
        writer.add(acc_logger.row(*_pages(), wall_time_s=wall_time))
    writer.close()
    chunks = sorted((tmp_path / "session").glob("chunk_*.csv"))
    read = [list(csv.DictReader(open(path, newline=""))) for path in chunks]
    assert [len(rows) for rows in read] == [1, 2, 1]
    assert [float(rows[0]["wall_time_s"]) for rows in read] == [0.5, 1.2, 2.6]
