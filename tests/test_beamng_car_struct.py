# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""The BeamNG car packet is a C struct declared in Lua and unpacked in Python.

Nothing at runtime reconciles the two: a field added to the mod's struct but not
to probe.py yields a silent length mismatch at 60 Hz. These tests derive the
layout from the Lua declaration and hold it against the Python format.
"""

import importlib.util
import pathlib
import re
import struct
import unittest

CONNECTOR = pathlib.Path(__file__).resolve().parents[1] / "game_monitor" / "connectors" / "beamng"
PROTOCOL = CONNECTOR / "mod" / "lua" / "vehicle" / "protocols" / "setupwhisperer.lua"

C_TYPE_SIZES = {"char": 1, "unsigned": 4, "int": 4, "float": 4}


def _load_probe():
    from game_monitor.connectors.beamng import car_packet

    return car_packet


def _declared_fields():
    """(name, element count) per field of getStructDefinition(), in order."""
    body = PROTOCOL.read_text(encoding="utf-8").split("return [[")[1].split("]]")[0]
    fields = []
    for line in body.splitlines():
        line = line.split("//")[0].strip().rstrip(";")
        if not line:
            continue
        c_type, _, declarations = line.partition(" ")
        for declaration in declarations.split(","):
            declaration = declaration.strip()
            if not declaration:
                continue
            array = re.search(r"\[(\d+)\]", declaration)
            name = re.match(r"[A-Za-z_][A-Za-z_0-9]*", declaration).group(0)
            fields.append((c_type, name, int(array.group(1)) if array else 1))
    return fields


class BeamNGCarStructTest(unittest.TestCase):
    def setUp(self):
        self.probe = _load_probe()
        self.fields = _declared_fields()

    def test_python_format_matches_lua_struct_size(self):
        declared = sum(C_TYPE_SIZES[t] * count for t, _, count in self.fields)
        self.assertEqual(struct.calcsize(self.probe.CAR_FORMAT), declared)

    def test_every_lua_field_is_named_in_the_decoder(self):
        # magic is a char[4] the decoder reads as one 4s value, not four chars.
        declared = [name for _, name, _ in self.fields]
        decoded = self.probe.CAR_FIELDS + self.probe.CAR_ARRAYS + self.probe.CAR_TAIL
        self.assertEqual(declared, decoded)

    def test_decoding_a_zeroed_packet_yields_every_field(self):
        packet = bytes(struct.calcsize(self.probe.CAR_FORMAT))
        decoded = self.probe.decode_car(packet)
        self.assertNotIn("_error", decoded)
        for _, name, count in self.fields:
            self.assertIn(name, decoded)
            if count > 1 and name != "magic":
                self.assertEqual(len(decoded[name]), count, name)

    def test_short_packet_is_reported_not_silently_accepted(self):
        decoded = self.probe.decode_car(bytes(8))
        self.assertIn("_error", decoded)


if __name__ == "__main__":
    unittest.main()
