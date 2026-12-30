# BeamNG.drive session and car telemetry export

BeamNG's built-in UDP protocols describe a dashboard, not a session — no track
length, no lap, no checkpoints. The Setup Whisperer mod in
`game_monitor/connectors/beamng/mod/` supplies the missing session, track and
per-car data, and `BeamNGConnector` joins its two streams into the shared
session and telemetry models.

## The problem

Every connector hands `TrackingConnector` a `track_length_meters` before
anything else can start: it is the argument to `_maybe_create_telemetry_receiver`,
the denominator for `lap_progress`, the scale for the segment model, the jump
threshold in the teleport detectors, and the divisor that turns driven distance
into `current_tyre_age_laps`. AC, ACC and LMU all publish it. BeamNG publishes
nothing of the sort.

Both built-in protocols live in the **vehicle** Lua VM
(`lua/vehicle/protocols/`) and describe one car:

| Protocol | Carries | Does not carry |
|---|---|---|
| **OutGauge** (LFS-compatible) | speed, rpm, turbo, coolant/oil temp, fuel 0..1, throttle/brake/clutch, gear, dash lights | position, lap, track, per-wheel anything. `time` is hardcoded to 0, `id` to 0, oil pressure to 0 |
| **MotionSim** | world position, velocity, acceleration, roll/pitch/yaw + rates, up vector | anything about the session |

Both are toggled in *Options > Other > Protocols*. Neither knows a race is
happening. There is a third door — `lua/common/tech/techCommunication.lua`, the
MessagePack-over-TCP interface BeamNGpy drives — but it needs the game launched
in tech mode, which is the wrong shape for an end-user coaching app.

The gap is closed with a mod: a game-engine extension for session, track and lap
data, and a custom vehicle protocol for per-corner car telemetry.

## Where the track length actually lives

BeamNG computes it in the **game engine** VM, and never surfaces it.

`lua/ge/extensions/gameplay/race/path.lua` builds an `aiDetailedPath` by routing
the checkpoint chain through the navgraph (`gameplay/route/route`), and
`route:calcDistance()` walks that polyline backwards filling `distToTarget`, so
`path[1].distToTarget` is the route length in metres. `race.lua` then uses the
same polyline to track each car: `states[id].aiPathIdx` plus
`frontPos:squaredDistanceToLineSegment(...)` is exactly the position → distance
projection needed for `lap_distance_meters`.

Two details decide the measurement design:

1. **`race.aiDetailedPath` is borrowed, not owned.** `path.lua` holds a single
   module-level route instance (`local route = require('.../route/route')()` at
   file scope) that *every* path object reuses, and `setupPathMulti` begins with
   `table.clear(self.path)`. Holding the reference across a second race being
   configured leaves an emptied table. The mod deep-copies the positions at
   attach time.
2. **`distToTarget` is not safe to read.** `getAiPath` strips route points that
   have no navgraph waypoint *after* `calcDistance` has run, so the surviving
   polyline can end one navgraph node short of where it started. Reading
   `distToTarget` gives a length that does not match the polyline being
   projected onto; leaving the gap unclosed makes lap progress asymptote below
   1.0 forever. The mod measures the surviving points itself and closes the loop
   explicitly when `path.config.closed`.

## All the racing modes are one object

Constructors of `gameplay/race/race` in BeamNG's game Lua are:

- `core/hotlapping.lua` — the freeroam **Hotlapping app**. Checkpoints are
  placed as you drive; `validatePathData()` closes the loop and `startRace()`
  runs the same race object as everything else.
- `flowgraph/nodes/gameplay/race/fileRace.lua` — **missions, time trials,
  scenarios, career**, from a `.race.json`.
- `editor/raceEditor/testing.lua` — race editor test runs.

All three funnel through `race:digestEvents`, which fires

```lua
extensions.hook("onRaceStarted",         { race = self, time = self.time })
extensions.hook("onRacePathnodeReached", { race = self, time = ..., pathnode = ... })
extensions.hook("onRaceComplete",        { race = self, time = self.time })
extensions.hook("onRaceAborted",         { race = self, time = self.time })
```

— and the race object itself is in the payload. One extension covers every
racing mode BeamNG has: whatever the player picks, the mod gets the path, the
checkpoints, the lap count and the per-vehicle state.

Lap completion is the one gap: it has no `extensions.hook`. `race.lua` writes it
to the vehicle's `eventLog` and clears `invalidLap` in the same pass, so a
listener waiting for a hook both misses the lap and finds the validity flag
already wiped. The mod polls `#state.historicTimes` instead, which additionally
hands over `lapTime` and `segmentTimes[].duration` — per-checkpoint splits, free.

## Transport: two supported extension points, no patched game files

**Vehicle side.** `lua/vehicle/protocols.lua` scans
`/lua/vehicle/protocols/*.lua`, `ffi.cdef`s whatever `getStructDefinition()`
returns, calls `fillStruct(packet, dtSim)` at `getMaxUpdateRate()`, and does the
`sendto` itself. Custom UDP protocols are a first-class, documented plug-in
point; a mod only has to drop a file in and the user ticks "other protocols" in
the options.

**Game engine side.** `ge/main.lua` puts luasocket on the GE package path, and
`core/schemeCommandServer.lua` and `core/remoteController.lua` both open
`socket.udp()` there. The GE VM sends its own datagrams directly.

That is why the export is two streams rather than one: the session data and the
car data live in two Lua VMs that share no memory, and bridging 60 Hz of car
telemetry up through `queueGameEngineLua` would cost more than a second socket.

## The mod

```
game_monitor/connectors/beamng/mod/
  scripts/setupwhisperer/modScript.lua           auto-run at mod load; pins the
                                                 extension across level loads and Ctrl+L
  lua/ge/extensions/setupwhisperer/session.lua   session + track + laps -> JSON UDP 4570
  lua/vehicle/protocols/setupwhisperer.lua       car + per-wheel -> 452-byte struct UDP 4572
  lua/vehicle/setupwhisperer/tyrethermals.lua    reads Tyre Wear and Thermals, when installed
```

Install: copy the `mod/` contents into the BeamNG user folder's `mods/`, then
enable *Options > Other > Protocols > other protocols* for the car stream.
`<userfolder>/settings/setupwhisperer_telemetry.json` overrides ip/ports/rates.
Sending `hello` to UDP 4571 forces an immediate session + geometry + setup
resend, so the Python side can attach mid-session.

`game_monitor/connectors/beamng/probe.py` listens to both streams and prints
what arrived; `check_session_lua.py` is the offline harness.

### Packets

`session` (1 Hz, and on every race start): sim + game version, level, mode
(`freeroam`/`hotlap`/`mission`/`scenario`), mission id, `trackName`,
`layoutKey`, `trackLengthM`, `lengthSource`, `closed`, `reversed`, `closingGap`,
`lapCount`, the full checkpoint list with each one's distance along the lap, the
vehicle roster, and `core_environment.getState()`.

`geom` (once per track model, chunked): the measured centreline as
`[x, y, z, s]`. Optional for the connector; it is what a track map or a
`SegmentedTrack` could be built from.

`frame` (30 Hz, all racing vehicles): lap, `s` (metres along the lap), `prog`,
`off` (lateral distance from the centreline), `onRoad`, placement, lap time,
invalid flag, position, velocity.

`lap` (on completion): lap time, per-checkpoint splits, invalid flag, how many
frames were off-road, and the track length the lap was measured against.

`event`: race start/complete/abort, checkpoint, level load/unload, track model
rebuilt.

`setup` (on change): the player's tuning values on the menu's own display scale.

### Track length: sources

1. **`navgraph`** — arc length of the routed centreline, loop closed. This is
   the road-centreline length, which is what other sims report.
2. **`pathnodes`** — straight lines between checkpoints, used when there is no
   navgraph under the path: branching routes (`getAiPath` refuses them),
   off-road checkpoints, maps with no AI roads. It under-reads a twisty track,
   which is why the source is on the wire rather than hidden.

## Connector integration

`BeamNGConnector(TrackingConnector)` binds both sockets on open and sends a
`hello` to 4571, calls `_maybe_create_telemetry_receiver(trackLengthM)` on the
first `session` packet with a racing flag and a measured length, and joins the
two streams on the vehicle id (`frame.id` / car struct `vehId`). `BeamNGStreams`
drains the sockets separately from mapping telemetry. `lap_distance_meters` and
`lap_progress` come straight off `frame`, so none of the projection work is
redone in Python.

Sessions are keyed on `(level, layoutKey, player car name)`, not on the mod's
`sid`: the mod re-keys `sid` whenever the race object is rebuilt, which happens
more than once per restart. `layoutKey` is a hash of the checkpoint positions,
so drawn Hotlapping routes — all of which report `trackName = "Path"` — remain
distinct.

The streams carry BeamNG world vectors as they are; BeamNG's world is
right-handed with z up, so `_shared_frame` rotates them into the shared frame as
`(x, z, −y)` — swapping y and z alone would mirror every corner. Lua has one
number type, so JSON may spell 3 as 3.0; frame `lap` and `place` pass through
`_whole_number`, which raises on anything else.

What the sim does not provide, the connector fills as follows:

- **No pit lane** — `is_in_pit` is a constant (`_NO_PIT`), and the overlay is
  asked for outright with `show_overlay=True` while racing, unpaused and with a
  live player frame. Freeroam, pause and a lost player frame stand the game
  state down and hide the overlay explicitly.
- **No track temperature or wetness** — `_UNKNOWN_BUCKET` for both, with quirks
  `no-track-temperature` and `part-name-compounds`.
- **No tyre age** — `TyreAgeTracker` accumulates laps from distance, and reads a
  condition RISE as a fresh set (a vehicle reset or session restart).
- **No angular velocity** — `CarRotation` differentiates heading and pitch
  between consecutive car packets on the packets' own clock; a vehicle's first
  packet cannot, and its frames wait queued for the second.
- **No car class** — the jbeam name is the stable grouping; compounds are the
  fitted tyre part name (front and rear reported separately).
- **No ghost session** — `cars_collide=True` as a constant; BeamNG's traffic is
  solid soft-body physics.

Player frames are queued (bounded to 60, two seconds at 30 Hz) across drains
rather than replaced by the newest, because one overrunning poll that dropped
frames would leave missing segments that fail the lap's coverage gate.

## What BeamNG does not provide

- **No tyre thermal model and no tyre wear in the base game.** Brake surface and
  core temperature are simulated and exported; searching the entire vehicle VM
  for tread or core tyre temperature, or any wear state, returns nothing.
  `electrics.values.wheelThermals` is brake thermals only.

  Luuk's *Tyre Wear and Thermals Redux* supplies both, and the protocol reads it
  when it is installed — four temperature zones, an ideal working temperature,
  and a condition that drives grip. It keeps its state file-local and exports no
  accessor, so the only surface is the `TyreWearThermals` channel it publishes
  for its own UI app; `setupwhisperer/tyrethermals.lua` wraps `gui.send` to capture it.

  Two consequences. The mod alters physics — it drives grip through
  `setFrictionThermalSensitivity` — so a lap driven with it is not comparable
  against one driven without, and pooled degradation must not mix the two
  populations. And a player without it reads defaults (70 C, 100% condition),
  which is why the packet carries `SW_TYRE_MEASURED` (`1 << 8`): consumers
  branch on that flag rather than trying to tell a defaulted 70 C from a real
  one. Without the mod a BeamNG connector is a *driving* coach, not a *strategy*
  coach.
- Tyre **pressure** is real (a simulated air volume, `obj:getGroupPressure`), and
  fuel is real (`fuelVolume` / `fuelCapacity`), so fuel strategy does work.
- **No session types.** There is no practice/qualifying/race distinction, no
  flags, no pit lane, no track temperature. `core_environment.getState()` gives
  air temperature, cloud cover, rain droplet count and time of day — no track
  wetness percentage, which is what `track_wetness_bucket` wants.
- **Opponents exist only if the race spawned them.** `race.states` covers
  whatever is in `vehIds`; freeroam traffic is not in a race and has no lap.
- **Branching paths have no well-defined distance along track.** `getAiPath`
  bails on them and `race.getTrackedData` skips placement entirely. Detect and
  degrade rather than reporting a number.

## Traps the streams do not signal

All observed live:

- **Lap 0 is a valid lap, but its sector 1 and total are not.** The grid sits
  behind the line, so lap 0 covers the full distance; the lap clock runs while
  the car is stationary, so the standing time lands entirely in sector 1 (928 s
  against a normal 7 s). Sectors 2..n are real. The standing interval is
  recoverable from `lapT` at the first non-zero speed, so the time can be
  corrected rather than discarded.
- **`prog` starts near 1.0, not 0.** At the grid it reads 0.9985. Any
  crossed-the-line test keyed on a high-to-low wrap fires in the first metres.
- **`invalid` does not track limits.** A crash lap with 401 off-road frames
  still reported `invalid=false`. `onRoad` is the usable signal, and the
  connector maps `not onRoad` to `out_track_limit`.
- **Freeroam has no track position at all.** The extension attaches on
  `onRaceStarted`, so there are no `frame` packets and no `s` — which is "no
  position", not "position zero".
- **A paused game looks live.** Both streams keep full rate and `racing` stays
  true; `paused` is published because the only tell is `race.time` stalling.
- **`s` wraps one frame before `lap` increments**, so a single -3296 m step sits
  inside each lap's frames. Within-lap monotonicity is otherwise exact.

## Identity for records

- Car: `jbeam` + `config` from the vehicle roster (`etkc` /
  `K-Series GT-IV (DCT)`), with `power` and `weight` for class bucketing.
- Layout: `layoutKey`, hashed from checkpoint positions (rounded to the metre,
  direction folded in). `missionId` names the layout for missions but is absent
  for Hotlapping, whose routes are drawn by the driver and all report
  `trackName = "Path"`.
- **Tyre model belongs in the key.** The thermals mod alters grip through
  `setFrictionThermalSensitivity`, so laps driven with it are not comparable
  against laps without. `SW_TYRE_MEASURED` distinguishes the two populations;
  pooling them would mix incomparable degradation.
- Ride height carries a per-car datum offset (the jbeam reference node), exactly
  as AC's and ACC's do. Rake and run-to-run deltas are exact; absolutes are not
  tape measurements.

## Setup capture

Setup work is a loop — change something, drive, say how it felt — and the change
has to be readable afterwards. Two halves are captured, because they answer
different questions:

- **What the driver set.** Every slider under *Vehicle Config > Tuning* is a
  jbeam `$variable`; the GE extension publishes them in the `setup` packet on
  the tuning menu's own display scale, not the jbeam's internal one. There is no
  hook for "the setup was edited", so the mod watches the values themselves —
  which also covers a part swap, a config load and a vehicle switch.
- **What the car does with it.** Camber, toe, caster and SAI per corner, in the
  car struct, measured from the suspension nodes with BeamNG's own formulas
  (`lua/vehicle/extensions/advancedwheeldebug.lua`). Not derivable from the
  first: BeamNG applies tuning to the suspension's rest length, so the geometry
  only settles once the car is sitting on its springs.

`SetupJournal` appends both to `beamng_setups.jsonl` whenever the setup changes —
before the idle gate, because the tuning menu is reached from the garage, which
is exactly where the connector is otherwise standing down. `setup_report.py`
reads the journal back and diffs entries.

## Offline harness and tests

`check_session_lua.py` (needs `pip install lupa`) stubs the handful of BeamNG
globals the measurement code touches and checks, against paths whose length is
known analytically:

- all four Lua files parse;
- a closed polygon measures to its perimeter, and checkpoint distances rise
  monotonically to that length;
- driving the centreline sweeps lap distance 0 → length without going backwards;
- lateral offset reads true;
- a stale projection hint after a teleport falls back to a full scan instead of
  pinning the car to the wrong side of the track;
- a navgraph route that stops short of the start line gets closed up;
- a point-to-point (sprint/rally) path reports start → finish, not a lap.

`tests/test_beamng_car_struct.py` derives the 452-byte layout from the Lua
declaration and holds the Python decoder (`car_packet.py`) against it, so a
field added on one side and not the other fails the suite instead of the socket.
`tests/test_beamng_connector.py` covers the connector's stream handling and
mapping, and `tests/test_beamng_setup_journal.py` the setup journal. The tyre
reader is checked the same way: no tyre model installed reads the 70 C defaults
and reports itself unmeasured, a `TyreWearThermals` payload is normalised per
wheel and marked measured while still reaching the mod's own UI, an unknown
wheel resolves rather than returning nil, and a reset drops readings that
describe replaced wheels.

In game, on BeamNG.drive 0.39.4.0 at hirochi_raceway via the Hotlapping app:
protocol registration, the race hooks, track measurement (2869.9 m from the
navgraph, 100% lap coverage), per-checkpoint splits that sum exactly to their
lap times, and both streams decoding with zero errors across a three-lap run.
