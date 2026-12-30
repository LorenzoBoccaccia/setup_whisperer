# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the app can be started with."""

import pytest

from main import parse_arguments


def test_laps_are_not_recorded_unless_asked_for():
    assert parse_arguments([]).record is False


def test_record_asks_for_every_lap_to_be_recorded():
    assert parse_arguments(["--record"]).record is True


def test_an_argument_the_app_does_not_know_stops_it():
    with pytest.raises(SystemExit):
        parse_arguments(["--recrod"])
