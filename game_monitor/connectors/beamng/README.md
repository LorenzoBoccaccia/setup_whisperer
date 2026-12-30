# BeamNG.drive session exporter

BeamNG's built-in UDP protocols describe a dashboard, not a session — no track
length, no lap, no checkpoints. This mod adds them. The architecture, the
game-Lua findings behind it, and the stream traps are in
[`design_beamng_session_export.md`](../../../design_beamng_session_export.md).

`ConnectorManager` selects `BeamNGConnector` off the game's process name; this
mod is what feeds it.

## Install

1. Copy the contents of `mod/` into the BeamNG user folder — either zipped into
   `<userfolder>/mods/setupwhisperer.zip` or unpacked as
   `<userfolder>/mods/unpacked/setupwhisperer/`. The user folder is
   `%LOCALAPPDATA%\BeamNG\BeamNG.drive\current\` and is shown in-game under
   *Options > Other*.
2. Start the game. `scripts/setupwhisperer/modScript.lua` loads the GE extension
   automatically and pins it so it survives level loads and `Ctrl+L`.
3. For the car stream only: *Options > Other > Protocols* > enable **other
   protocols**. (The session stream needs no setting.)
4. Optional — `<userfolder>/settings/setupwhisperer_telemetry.json`:

   ```json
   { "ip": "127.0.0.1", "port": 4570, "listenPort": 4571, "frameHz": 30 }
   ```

Check `beamng.log` for `setupwhisperer: publishing to 127.0.0.1:4570`. In the game
console, `setupwhisperer_session.debugTrack()` prints the current measurement.

## Ports

| Port | Direction | Payload |
|---|---|---|
| 4570 | mod → us | JSON datagrams: `session`, `geom`, `frame`, `lap`, `event`, `setup` |
| 4571 | us → mod | send `hello` to force a `session` + `geom` + `setup` resend |
| 4572 | mod → us | 452-byte C struct, car + per-wheel, up to 60 Hz |

## Try it

```sh
python3 game_monitor/connectors/beamng/probe.py --hello
```

Drive a lap using the Hotlapping app or any time-trial mission. Expect
`length` to be non-zero with `source=navgraph`, `coverage` to climb to ~100%
over the lap, and a `LAP` line with splits at the end of it.

If `length` stays `None`, no race is running — the mod attaches on
`onRaceStarted`, which fires for the Hotlapping app, missions/scenarios, and
race-editor tests, but not for plain freeroam driving.

## Tyre temperature and wear

BeamNG models neither. Install [Tyre Wear and Thermals
Redux](https://www.beamng.com/resources/tyre-wear-and-thermals-redux.29934/) and
the car stream carries four temperature zones per tyre (inner, middle, outer,
core), the tyre's ideal working temperature, condition, and the grip coefficient
the model is applying. Nothing to configure — it is picked up automatically.

Without it every tyre reads 70 C at 100% condition so downstream code has
something plausible to work with, and the `SW_TYRE_MEASURED` flag bit (`1 << 8`)
is clear. **Branch on that bit**, never on the values: a real tyre passing
through 70 C is indistinguishable from a defaulted one. The probe prints which
it is on the `tyres` line.

That mod changes grip with temperature and wear, so laps driven with it are not
comparable against laps driven without it.

## Car setup

Setup work is a loop — change something, drive, say how it felt — and the
change has to be readable afterwards. Two things are captured, because they
answer different questions:

* **What the driver set.** Every slider under *Vehicle Config > Tuning* is a
  jbeam `$variable`; the GE extension publishes them in the `setup` packet on
  the tuning menu's own scale, not the jbeam's internal one. There is no hook
  for "the setup was edited", so the mod watches the values themselves — which
  also covers a part swap, a config load and a vehicle switch.
* **What the car does with it.** Camber, toe, caster and SAI per corner, in the
  car struct, measured from the suspension nodes with BeamNG's own formulas
  (`lua/vehicle/extensions/advancedwheeldebug.lua`). Not derivable from the
  first: BeamNG applies tuning to the suspension's rest length, so the geometry
  only settles once the car is sitting on its springs.

`SetupJournal` appends both to `beamng_setups.jsonl` whenever the setup
changes — before the idle gate, because the tuning menu is reached from the
garage, which is exactly where the connector is otherwise standing down.

```sh
python -m game_monitor.connectors.beamng.setup_report            # current setup + what changed
python -m game_monitor.connectors.beamng.setup_report --list
python -m game_monitor.connectors.beamng.setup_report --diff 2 5
```

## Offline harness

```sh
pip install lupa
python3 game_monitor/connectors/beamng/check_session_lua.py
```

Syntax-checks the four Lua files and exercises the track measurement against
paths whose length is known analytically — arc length, checkpoint ordering,
lap-distance projection, teleport recovery, loop closure, open paths. It is not
a pytest test (it needs `lupa`, which is not a project dependency), hence the
`check_` prefix.

## Files

```
mod/scripts/setupwhisperer/modScript.lua              auto-loads and pins the extension
mod/lua/ge/extensions/setupwhisperer/session.lua      track measurement + session/lap export
mod/lua/vehicle/protocols/setupwhisperer.lua          custom UDP protocol, car + per-wheel
mod/lua/vehicle/setupwhisperer/tyrethermals.lua       tyre temperature and wear, if a model is installed
beamng_connector.py                                   joins the streams into the shared session and telemetry models
car_packet.py                                         decodes the 452-byte car struct
probe.py                                              listener for both streams
setup_journal.py                                      records a setup when it changes
setup_report.py                                       reads the journal back
check_session_lua.py                                  offline harness
```
