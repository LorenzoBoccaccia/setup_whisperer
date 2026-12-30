# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline harness for the mod's Lua: syntax/LuaJIT checks and track-measurement tests.

Stubs the BeamNG globals the measurement code touches; anything needing a real
game is syntax-checked only.

    pip install lupa && python3 game_monitor/connectors/beamng/check_session_lua.py
"""

from __future__ import annotations

import math
import pathlib
import re
import sys

try:
    from lupa import LuaRuntime
except ImportError:  # pragma: no cover - harness dependency
    print("this harness needs lupa: pip install lupa")
    sys.exit(2)

MOD = pathlib.Path(__file__).parent / "mod"
GE_EXT = MOD / "lua/ge/extensions/setupwhisperer/session.lua"
VEH_PROTOCOL = MOD / "lua/vehicle/protocols/setupwhisperer.lua"
MOD_SCRIPT = MOD / "scripts/setupwhisperer/modScript.lua"
TYRE_THERMALS = MOD / "lua/vehicle/setupwhisperer/tyrethermals.lua"

PRELUDE = """
-- Minimal stand-ins for the BeamNG globals the measurement code touches.
local vec3mt = {}
vec3mt.__index = vec3mt
function vec3mt:distance(o)
  local dx, dy, dz = self.x - o.x, self.y - o.y, self.z - o.z
  return math.sqrt(dx*dx + dy*dy + dz*dz)
end
function vec3mt:squaredDistance(o)
  local dx, dy, dz = self.x - o.x, self.y - o.y, self.z - o.z
  return dx*dx + dy*dy + dz*dz
end
-- Same definition BeamNG uses: normalised projection of self onto segment a->b,
-- unclamped, so callers decide whether to clamp to the segment.
function vec3mt:xnormOnLine(a, b)
  local abx, aby, abz = b.x - a.x, b.y - a.y, b.z - a.z
  local len2 = abx*abx + aby*aby + abz*abz
  if len2 == 0 then return 0 end
  local apx, apy, apz = self.x - a.x, self.y - a.y, self.z - a.z
  return (apx*abx + apy*aby + apz*abz) / len2
end
function vec3mt:squaredDistanceToLineSegment(a, b)
  local t = self:xnormOnLine(a, b)
  if t < 0 then t = 0 elseif t > 1 then t = 1 end
  local px = a.x + (b.x - a.x) * t
  local py = a.y + (b.y - a.y) * t
  local pz = a.z + (b.z - a.z) * t
  local dx, dy, dz = self.x - px, self.y - py, self.z - pz
  return dx*dx + dy*dy + dz*dz
end

function vec3(x, y, z)
  if type(x) == 'table' then
    return setmetatable({x = x.x, y = x.y, z = x.z}, vec3mt)
  end
  return setmetatable({x = x or 0, y = y or 0, z = z or 0}, vec3mt)
end

function clamp(v, lo, hi) if v < lo then return lo elseif v > hi then return hi end return v end
function log(...) end
function jsonEncode(t) return '{}' end
function jsonReadFile(p) return nil end
function getCurrentLevelIdentifier() return 'testlevel' end
beamng_versionb = '0.36-test'

-- socket.udp() stub: records datagrams instead of sending them.
sent = {}
socket = {
  udp = function()
    return {
      setsockname = function() return 1 end,
      settimeout = function() end,
      sendto = function(self, data) table.insert(sent, data) end,
      receivefrom = function() return nil end,
      close = function() end,
    }
  end,
}

be = {getPlayerVehicleID = function() return 1 end}
function getObjectByID(id) return nil end
Engine = {Platform = {getSystemTimeMS = function() return 0 end}}
"""


def lua_runtime() -> LuaRuntime:
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(PRELUDE)
    return lua


def check_syntax(path: pathlib.Path) -> None:
    lua = LuaRuntime()
    src = path.read_text()
    ok = lua.eval("function(src, name) return load(src, name) end")(src, str(path))
    if ok is None:
        # load() returns nil + message; re-run to surface the message
        _, err = lua.eval("function(src, name) return load(src, name) end")(src, str(path))
        raise AssertionError(f"{path.name}: {err}")
    print(f"  syntax ok: {path.relative_to(MOD.parent)}")


def load_extension(lua: LuaRuntime):
    return lua.eval("function(path) return dofile(path) end")(str(GE_EXT))


def make_path(lua: LuaRuntime, positions, closed: bool, use_navgraph: bool):
    """Builds the smallest object graph buildTrack() reads off a race."""
    lua.globals()["_positions"] = lua.table_from(
        [lua.table_from({"x": p[0], "y": p[1], "z": p[2]}) for p in positions]
    )
    lua.globals()["_closed"] = closed
    lua.globals()["_useNavgraph"] = use_navgraph
    return lua.execute(
        """
        local pathnodes = {objects = {}, sorted = {}}
        local graph, startSegments = {}, {}
        local n = #_positions
        -- one pathnode per position, chained by one segment each
        for i = 1, n do
          local pn = {
            id = i, name = 'cp' .. i, radius = 6, visible = true, missing = false,
            pos = vec3(_positions[i]),
          }
          pathnodes.objects[i] = pn
          pathnodes.sorted[i] = pn
        end
        for i = 1, n - 1 do
          graph[i] = {id = i, targetNode = i + 1, successors = {i + 1}, lastInLap = false}
        end
        graph[n - 1].lastInLap = not _closed
        if _closed then
          -- closing segment: last node back to the start node
          graph[n] = {id = n, targetNode = 1, successors = {}, lastInLap = true}
          graph[n - 1].successors = {n}
        end
        startSegments[1] = 1

        local path = {
          name = 'harness',
          startNode = 1,
          pathnodes = pathnodes,
          config = {closed = _closed, graph = graph, startSegments = startSegments},
          isReversed = false,
        }

        local aiDetailedPath = nil
        if _useNavgraph then
          aiDetailedPath = {}
          for i = 1, n do aiDetailedPath[i] = {pos = vec3(_positions[i]), wp = 'wp' .. i} end
          if _closed then aiDetailedPath[n + 1] = {pos = vec3(_positions[1]), wp = 'wp1'} end
        end
        return {path = path, aiDetailedPath = aiDetailedPath}
        """
    )


def circle_positions(radius: float, count: int):
    return [
        (radius * math.cos(2 * math.pi * i / count),
         radius * math.sin(2 * math.pi * i / count),
         0.0)
        for i in range(count)
    ]


def test_closed_circle_length(lua, ext) -> None:
    """A closed polygon's measured length must be its perimeter."""
    radius, count = 200.0, 64
    race = make_path(lua, circle_positions(radius, count), closed=True, use_navgraph=True)
    track = ext._internal.buildTrack(race)
    assert track is not None, "buildTrack returned nil for a valid closed path"

    perimeter = 2 * count * radius * math.sin(math.pi / count)
    assert abs(track.length - perimeter) < 0.5, f"{track.length} vs {perimeter}"
    assert track.source == "navgraph", track.source
    assert track.closed is True
    # one checkpoint per pathnode, walked in driving order, ending back at start
    assert len(track.checkpoints) == count + 1, len(track.checkpoints)
    print(
        f"  closed circle: {track.length:.2f} m measured, "
        f"{perimeter:.2f} m analytic, {len(track.checkpoints)} checkpoints"
    )


def test_checkpoints_are_monotonic(lua, ext) -> None:
    """Checkpoint distances must increase along the lap — they become sectors."""
    race = make_path(lua, circle_positions(200.0, 24), closed=True, use_navgraph=True)
    track = ext._internal.buildTrack(race)
    prev = -1.0
    for i in range(1, len(track.checkpoints) + 1):
        s = track.checkpoints[i].s
        assert s >= prev - 1e-6, f"checkpoint {i} went backwards: {s} after {prev}"
        prev = s
    assert abs(prev - track.length) < 1.0, f"last checkpoint at {prev}, length {track.length}"
    print(f"  checkpoint distances monotonic, last at {prev:.2f} m")


def test_projection_tracks_a_lap(lua, ext) -> None:
    """Driving the centreline must yield lap distance rising 0 -> length."""
    radius, count = 200.0, 64
    race = make_path(lua, circle_positions(radius, count), closed=True, use_navgraph=True)
    track = ext._internal.buildTrack(race)

    hint, prev_s, samples = None, -1.0, 400
    for i in range(samples):
        ang = 2 * math.pi * i / samples
        pos = lua.eval("vec3")(radius * math.cos(ang), radius * math.sin(ang), 0.0)
        s, idx, off = ext._internal.projectS(track.points, pos, hint)
        hint = idx
        assert off < 1.0, f"on-centreline sample reported {off:.2f} m offset"
        assert s >= prev_s - 1e-6, f"lap distance went backwards at sample {i}: {s} < {prev_s}"
        prev_s = s
    assert prev_s > track.length * 0.98, f"only reached {prev_s} of {track.length}"
    print(f"  projection swept 0 -> {prev_s:.2f} m of {track.length:.2f} m, monotonic")


def test_offset_is_lateral_distance(lua, ext) -> None:
    """The reported offset is the lateral distance used for track-limit calls."""
    radius = 200.0
    race = make_path(lua, circle_positions(radius, 128), closed=True, use_navgraph=True)
    track = ext._internal.buildTrack(race)
    # 8 m outside the circle, i.e. 8 m off the centreline (minus polygon sagitta)
    pos = lua.eval("vec3")(radius + 8.0, 0.0, 0.0)
    _, _, off = ext._internal.projectS(track.points, pos, None)
    assert 7.5 < off < 8.5, off
    print(f"  8 m off centreline measured as {off:.2f} m")


def test_teleport_recovers_without_hint(lua, ext) -> None:
    """A stale hint must not pin lap distance to the wrong side of the track."""
    radius = 200.0
    race = make_path(lua, circle_positions(radius, 64), closed=True, use_navgraph=True)
    track = ext._internal.buildTrack(race)
    # hint says "near the start", car is actually halfway round
    far_side = lua.eval("vec3")(-radius, 0.0, 0.0)
    s, _, off = ext._internal.projectS(track.points, far_side, 1)
    assert off < 1.0, f"full-scan fallback did not trigger, offset {off:.2f} m"
    assert abs(s - track.length / 2) < 5.0, f"expected ~half distance, got {s}"
    print(f"  stale hint recovered: s={s:.2f} m of {track.length:.2f} m")


def test_pathnode_fallback_without_navgraph(lua, ext) -> None:
    """No navgraph -> straight lines between checkpoints, flagged as such."""
    race = make_path(lua, circle_positions(200.0, 8), closed=True, use_navgraph=False)
    track = ext._internal.buildTrack(race)
    assert track.source == "pathnodes", track.source
    chord_perimeter = 2 * 8 * 200.0 * math.sin(math.pi / 8)
    assert abs(track.length - chord_perimeter) < 0.5, track.length
    # and it under-reads the true circle, which is why the source is on the wire
    assert track.length < 2 * math.pi * 200.0
    print(
        f"  pathnode fallback: {track.length:.2f} m "
        f"(true circle {2 * math.pi * 200.0:.2f} m, under-read is expected)"
    )


def test_open_navgraph_loop_gets_closed(lua, ext) -> None:
    """A navgraph route stopping one node short of the start must be closed up."""
    radius, count = 200.0, 64
    positions = circle_positions(radius, count)  # does NOT repeat the first point
    race = make_path(lua, positions, closed=True, use_navgraph=False)
    # force the navgraph branch with a polyline that stops one node short
    lua.globals()["_gapPositions"] = lua.table_from(
        [lua.table_from({"x": p[0], "y": p[1], "z": p[2]}) for p in positions]
    )
    race.aiDetailedPath = lua.execute(
        """
        local t = {}
        for i = 1, #_gapPositions do t[i] = {pos = vec3(_gapPositions[i]), wp = 'wp'..i} end
        return t
        """
    )
    track = ext._internal.buildTrack(race)
    assert track.source == "navgraph", track.source
    perimeter = 2 * count * radius * math.sin(math.pi / count)
    assert abs(track.length - perimeter) < 0.5, f"{track.length} vs {perimeter}"
    assert track.closingGap > 0.5, track.closingGap
    print(
        f"  open navgraph loop closed: gap {track.closingGap:.2f} m added, "
        f"length {track.length:.2f} m == perimeter {perimeter:.2f} m"
    )


def test_point_to_point_path(lua, ext) -> None:
    """A sprint/rally stage is open: length is start -> finish, not a lap."""
    positions = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0)]
    race = make_path(lua, positions, closed=False, use_navgraph=True)
    track = ext._internal.buildTrack(race)
    assert track.closed is False
    assert abs(track.length - 200.0) < 1e-6, track.length
    print(f"  open path: {track.length:.2f} m, closed={track.closed}")


# BeamNG runs LuaJIT (5.1 syntax); the harness's newer Lua accepts 5.2+ constructs
# that would fail to load in game, so reject them here.
LUAJIT_REJECTS = (
    (re.compile(r"[^-~=<>]~[^=]"), "bitwise ~ -- LuaJIT has no bitwise operators"),
    (re.compile(r"[^/]//[^/]"), "integer division // (5.3+)"),
    (re.compile(r"\bgoto\b"), "goto (5.2+)"),
    (re.compile(r"[^<]<<[^<]|[^>]>>[^>]"), "bit shifts (5.3+)"),
)

_LUA_LONG = re.compile(r"\[\[.*?\]\]", re.S)
_LUA_LINE_COMMENT = re.compile(r"--[^\n]*")
_LUA_QUOTED = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"")


def check_luajit_compatible(path):
    """Reject 5.2+ syntax that this harness's newer Lua would happily accept."""
    source = path.read_text(encoding="utf-8")
    # Strip strings and comments so their characters are not read as operators.
    stripped = _LUA_QUOTED.sub(" ", _LUA_LINE_COMMENT.sub(" ", _LUA_LONG.sub(" ", source)))
    for pattern, description in LUAJIT_REJECTS:
        found = pattern.search(stripped)
        if found:
            line = stripped[: found.start()].count("\n") + 1
            raise AssertionError(f"{path.name} line ~{line}: {description}")
    print(f"  luajit ok: {path.relative_to(MOD.parent)}")


def load_tyre_thermals(lua: LuaRuntime):
    """Fresh module instance with a recording gui.send stub already in place."""
    lua.execute("sentToUi = {}; gui = {send = function(k, v) table.insert(sentToUi, k) end}")
    module = lua.eval("function(path) return dofile(path) end")(str(TYRE_THERMALS))
    module.attach()
    return module


def tyre_payload(lua: LuaRuntime, name: str, temps, condition: float):
    """The shape Luuk's mod puts on the TyreWearThermals channel."""
    lua.globals()["_entry"] = lua.table_from(
        {
            "name": name,
            "temp": lua.table_from(list(temps)),
            "avg_temp": sum(temps) / len(temps),
            "working_temp": 90.0,
            "condition": condition,
            "tyreGrip": 0.95,
        }
    )
    return lua.eval("(function() return {data = {_entry}} end)()")


def test_tyre_defaults_without_mod(lua, _ext) -> None:
    """Nothing publishes the channel, so every wheel reads the 70 C default."""
    tyres = load_tyre_thermals(lua)
    reading = tyres.forWheel("FL")
    assert reading.average == 70, reading.average
    # Condition is a percentage, so a defaulted tyre is 100 and not 1.
    assert reading.condition == 100, reading.condition
    assert tyres.isMeasured() is False
    print(f"  no tyre model: {reading.average:.0f} C default, measured={tyres.isMeasured()}")


def test_tyre_capture_from_mod(lua, _ext) -> None:
    """A payload on the channel is normalised per wheel and marked measured."""
    tyres = load_tyre_thermals(lua)
    lua.globals()["gui"].send("TyreWearThermals", tyre_payload(lua, "FL", [80.0, 90.0, 100.0, 110.0], 0.8))

    reading = tyres.forWheel("FL")
    assert reading.inner == 80 and reading.middle == 90 and reading.outer == 100, reading.inner
    assert reading.core == 110, reading.core
    assert reading.condition == 0.8, reading.condition
    assert tyres.isMeasured() is True
    # An unknown wheel still resolves, so the protocol never handles a nil.
    assert tyres.forWheel("RR").average == 70
    # The mod's own UI must still receive what it sent.
    assert lua.eval("sentToUi[1]") == "TyreWearThermals"
    print(
        f"  captured FL: inner/mid/outer/core = {reading.inner:.0f}/{reading.middle:.0f}/"
        f"{reading.outer:.0f}/{reading.core:.0f} C, wear={reading.condition}, ui passthrough ok"
    )


def test_tyre_forgets_on_reset(lua, _ext) -> None:
    """Readings describe wheels that a reset has replaced, so they are dropped."""
    tyres = load_tyre_thermals(lua)
    lua.globals()["gui"].send("TyreWearThermals", tyre_payload(lua, "FL", [80.0, 90.0, 100.0, 110.0], 0.8))
    assert tyres.isMeasured() is True

    tyres.forget()
    assert tyres.isMeasured() is False
    assert tyres.forWheel("FL").average == 70
    print("  reset drops stale readings back to defaults")


def test_tuning_values_convert_to_the_menu_scale(lua, ext) -> None:
    """Internal jbeam values convert to the tuning menu's minDis..maxDis scale."""
    # A ride-height slider: 0.7..1.3 internally, shown as -20..+20 mm.
    spring = lua.eval("{min = 0.7, max = 1.3, minDis = -20, maxDis = 20}")
    assert ext._internal.displayValue(spring, 1.0) == 0.0
    assert ext._internal.displayValue(spring, 1.3) == 20.0
    assert ext._internal.displayValue(spring, 0.7) == -20.0

    # An already-physical variable maps one to one.
    camber = lua.eval("{min = -5, max = 1, minDis = -5, maxDis = 1}")
    assert ext._internal.displayValue(camber, -3.5) == -3.5

    # A variable that cannot move must not divide by its zero span.
    fixed = lua.eval("{min = 2, max = 2, minDis = 0, maxDis = 0}")
    assert ext._internal.displayValue(fixed, 2) == 2
    print("  tuning values convert to the menu's own scale")


def main() -> int:
    print("syntax:")
    for path in (GE_EXT, VEH_PROTOCOL, MOD_SCRIPT, TYRE_THERMALS):
        check_syntax(path)
        check_luajit_compatible(path)

    lua = lua_runtime()
    ext = load_extension(lua)

    print("measurement:")
    failures = 0
    for test in (
        test_closed_circle_length,
        test_checkpoints_are_monotonic,
        test_projection_tracks_a_lap,
        test_offset_is_lateral_distance,
        test_teleport_recovers_without_hint,
        test_pathnode_fallback_without_navgraph,
        test_open_navgraph_loop_gets_closed,
        test_point_to_point_path,
        test_tyre_defaults_without_mod,
        test_tyre_capture_from_mod,
        test_tyre_forgets_on_reset,
        test_tuning_values_convert_to_the_menu_scale,
    ):
        try:
            test(lua, ext)
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL {test.__name__}: {exc}")
    print("ok" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
