# Project Map

A real-time sim-racing race engineer: reads live telemetry from racing simulators,
tracks every car on track, and coaches the player by voice and on-screen overlay
(strategy, traffic, track limits, pace).

This file is a map of **where things live**. Why a design is the way it is belongs in
`choices.md`; the pooled-degradation design is `design_degradation_pooling.md`;
the BeamNG export architecture is `design_beamng_session_export.md`; the
engineering standard is `tech.md`; install, run and licence guidance is `README.md`.
Nothing is restated across the six.

## Runtime

- **`main.py`** — process entry point. Logging, the fail-fast thread excepthook, the
  `VoiceModuleClient`, and the `GameThread` loop (`run_app()`). Calls
  `utils/gc_tuning.py::tune_gc_for_realtime` before the threads start.
  - **A native crash leaves every thread's Python stack in `crash.log`** (`install_native_crash_trace`,
    `faulthandler`, append mode, a header line with pid and start time per run): a fault inside a C
    extension kills the process before any logger runs, so `messages.log` just stops.
  - **The one `LapRecordings`** is built on every run, writing under `recordings/`; **`--record`**
    (`parse_arguments`) makes it keep every lap besides the last and fastest. It is handed down by
    constructor — `GameThread`, `PygameController`, `ConnectorManager`, each
    connector, `TelemetryReceiver` — to the `RaceEngineer`, and stopped last at shutdown so the
    laps still queued are written.
  - **A stop the user asked for logs `USER_TERMINATED_LOG_MARKER`**
    (`utils/constants.py`): from here on a stop signal — SIGINT (Ctrl-C), SIGBREAK
    (Ctrl-Break) or SIGTERM, which `StopSignal` records for the main loop to act on — and
    from `PygameController._shutdown_requested_by_user` on a window close.
    `tools/stop_setup_whisperer.py` delivers one from outside: Windows passes a signal to
    another process only as a console control event on its console, so the tool
    attaches to Setup Whisperer's console and raises Ctrl-Break there. Crashes and
    fail-fast exits never emit it, which is the only thing that tells a
    supervisor watching the log whether to restart — the teardown and the exit
    status are identical either way.
- **`app.py`** — separate Flask dashboard for offline analysis of stored lap data. Not part
  of the live runtime, and stays on the legacy strategy path (`degradation_source=None`).

## Launcher

- **`start.bat`** — the double-clickable entry point, and a trampoline into `tools/bootstrap.ps1`
  under `-ExecutionPolicy Bypass`. It forwards its arguments and, on a non-zero exit, pauses so a
  double-clicked window does not vanish with the error in it. Arguments that are not the
  launcher's own go on to `main.py` unchanged, so `start.bat --record` records laps.
- **`tools/bootstrap.ps1`** — sets up and launches the app on Windows. Building `linnet-tts`
  from pinned source requires Rust 1.85+ and Visual Studio C++ Build Tools.
  Each step asserts one invariant and returns immediately once it holds, so a warm start costs a
  fast-forward pull plus a few existence checks: update the checkout, resolve a 3.10–3.12
  interpreter (`py -0p`, then PATH, then `winget`, then the python.org silent installer), build
  `.venv`, install `requirements.txt`, fetch Linnet's model and voices, run `main.py`.
  - `Assert-Tool`/`Invoke-Tool` are the only place a native tool runs; they send its output to the
    host so it cannot contaminate a function's return value.
  - **Dependencies are stamped, not reinstalled.** `.venv/.requirements-stamp` holds the SHA-256 of
    `requirements.txt` plus the interpreter version and is written only after pip succeeds, so an
    edited requirements file or a failed install re-runs and an unchanged one skips pip entirely.
  - **A `.venv` that cannot report its version is rebuilt**, which is what an interpreter that was
    uninstalled under it looks like.
  - Downloads the shared fp16 weights, tokenizer, both voice files, `LICENSE` and `NOTICE` from
    a pinned revision of `VoxRT/linnet-en-35m` into the gitignored `linnet/` directory.
  - `-SkipUpdate` skips the checkout update.

## Tools outside the app

- **`tools/aero_logger/AeroLogger/`** — a CSP Lua app for aero calibration runs, separate from the
  Setup Whisperer app and never installed by Setup Whisperer: copy the folder into AC's `apps/lua` to log, delete
  it to stop. Every physics record of the player's car goes to CSV (`logs/<time>_<car>_<track>/`
  in the app's folder, one chunk file per second, each with its header): AC's front and rear lift
  and drag coefficients, air density, each wing's lift, drag, angle and ground height, ride
  heights, accelerations and inputs; the car's world position, velocity and look/up/side vectors;
  and per wheel its load, suspension travel, unloaded and loaded radius, and the world positions of
  its centre and contact point with the road's normal there. `car.txt` beside the chunks holds the
  car's mass and CG height.
- **`tools/aero_logger/validate_aero_stall.py`** — scores the report's aero stall map
  (`coaching/aero_stall.lap_aero` and `stalls_on_map`, the code LMU's laps go through) against AeroLogger
  sessions. Truth is the car's whole aero load: every wing's lift at the moment's dynamic pressure
  (drag only tips load between the axles, which the whole car does not see). Per lap, on the frames
  the map is built from: the median and 90th-percentile miss between the map's loss and the truth's
  (shares of the normal downforce); then the seconds the report calls a stall beside the seconds the
  truth loses more than `STALL_LOAD_SHARE` of the car's load, how many agree, how many the report flags
  where the truth loses under half of it, and the most the report says was lost beside the truth
  there. A lap whose aero never dropped has no stall on either side: that is a good setup, not a miss.
- **`tools/acc_logger/acc_logger.py`** — ACC's counterpart, a script run beside ACC while driving
  (`.venv\Scripts\python.exe tools\acc_logger\acc_logger.py`, Ctrl-C or Ctrl-Break stops it). It
  reads the physics and graphics pages through `PublishedPage` and never touches ACC's UDP port, which
  takes a single client. Every physics step it sees goes to
  `recordings/acc_logger/<time>_<car>_<track>/chunk_NNNNNN.csv`, one chunk per second with its
  header: both pages' packet counters and the wall clock, lap and spline position, speed, world and
  local velocity, `accG`, `localAngularVel`, heading/pitch/roll, the player's `carCoordinates`, inputs
  and fuel, and per wheel its suspension travel, contact point, road normal and contact heading,
  pressure, core temperature, angular speed and slip. Columns share AeroLogger's names where the
  quantity is the same.

## Live pipeline (data flow)

```
sim shared memory / UDP
  → game_monitor/connectors/<sim>/*_connector.py   (per-sim adapters)
  → game_monitor/connectors/tracking_connector.py  (normalizes into TelemetrySession + drivers)
  → game_monitor/events/telemetry_receiver.py      (buffers events)
  → game_monitor/race_engineer.py (RaceEngineer)   (dispatches hooks to all coaches)
  → coaching/*.py (the coaches)                    (voice + overlay output)
```

`game_monitor/game_thread.py` owns the poll loop; `live_data_delegate.py` brokers shared state.

## game_monitor/

- **connectors/** — per-sim adapters, each producing a normalized `TelemetrySession` + driver set.
  `manager.py` selects and owns the active connector. Each also states, per frame, whether the
  delta overlay should be up (`TelemetrySession.show_overlay`) — a per-sim verdict, defaulting to
  hidden, that a connector must set for the overlay to ever appear. Each also states whether the
  other cars are solid (`TelemetrySession.cars_collide`, defaulting to solid): AC, ACC and BeamNG as
  a constant, LMU from its REST session settings and solid where those are unread.
  `shared_memory.py` holds
  `PublishedPage`, a named page another program publishes, attached only once it exists.
  - `assetto_corsa/` (AC) — no pre-session signal and never will, so `_infer_under_way` is a
    latched-monotone heuristic. Driver-aid activation comes from the UDP remote-telemetry
    stream (`remote_telemetry.py`, port 9996); the shared-memory `abs`/`tc` floats are the
    *setting*, not activation. Opponents exist only if AC's optional SecondMonitor app is
    publishing `acpmf_secondMonitor` — AC's own pages carry no other-car data. A car whose
    physics is not running (an AI of a broken mod, parked in its box) is published with NaN world
    coordinates; it stays on the roster but yields no telemetry frame until it has a position.
    `status` reads `AC_OFF` while AC loads a session and after it exits — our open handle keeps
    its last pages alive until the manager's next process scan — with the static page still
    filled and leftovers in graphics, so readiness gates on status before reading any field.
    Track wetness exists only under Custom Shaders Patch, and only inside the game: Setup Whisperer's
    own hidden CSP Lua app (`csp_app/SetupWhisperer`) republishes `ac.getSim()`'s `rainWetness`,
    `rainWater` and `rainIntensity` every 10 s on `SetupWhisperer.Conditions.v1`. `CspConditions`
    trusts that page only while its sequence keeps advancing and reports the wetter of the film
    (`rainWetness`) and the standing water (`rainWater`); without it AC reports dry and laps
    carry the `no-wetness-signal` quirk. `csp_app_installer.py` runs at startup and makes
    `apps/lua/SetupWhisperer` in the Steam copy of AC (`utils/steam_library.py`) match the bundle.
  - AC and ACC gears and clutch go through `models/telemetry/kunos.py`: the Kunos pages count reverse
    as 0 and neutral as 1, and read the clutch 1 with the pedal up, where the model holds pedal travel
    like throttle and brake. Both sims publish the physics page live and ticking before the car
    spawns, with every car field zero - ACC from its menus on, AC on the first frame of a session its
    graphics page already reports live - so neither connector builds a player frame until the page's
    tyres point somewhere (`kunos.describes_a_car`).
  - `assetto_corsa_competizione/` (ACC, UDP listeners) — ACC's graphics page (`ACCGraphics`) matches
    AC's only up to `normalizedCarPosition`, then carries every car's world position (`carCoordinates`,
    `carID`, `playerCarID`; `player_coordinates()` picks the player's), so it has its own layout.
    Neither that page, the static page nor the broadcasting stream carries a switch for car contact,
    so `cars_collide` is constant solid and ghost sessions are not detected on ACC. Aid flags threshold the
    physics-page floats; the `absInAction`/`tcinAction` ints are dead per the official doc. So is `rideHeight`:
    the ride heights stand in from each axle's suspension travel, negated, which carries rake and
    heave changes but not their level, and the `ride-height-from-suspension-travel` quirk says so.
  - `lmu/` (Le Mans Ultimate / rFactor2 shared memory) — torn-read-safe versioned snapshots that
    wait out a write in progress (`TORN_WRITE_WAIT_S`) rather than skip the tick. Every car's
    velocity and speed are the sim's own `mLocalVel`, rotated into the world, never differenced
    from positions: a difference is taken against the last frame kept, so one position that barely
    moved would make every frame after it look like a speed spike.
    Owns the sim's four documented traps: `mEndET` is garbage until the session clock runs, so a
    pre-stage race length comes from the game's REST server (`lmu_rest.py`, localhost:6397) and
    **returns `None` on its first poll by construction**; practice and qualifying can be private
    (the other cars on the timing board, not on the player's track), which only the REST session
    settings say (`SESSSET_private_prac` / `SESSSET_private_qual`, read by `lmu_rest.py::cars_collide`
    through `CarsCollideProbe`, a `SessionTypeProbe` like the length probe). With REST off or not
    yet answered LMU states solid;
    leaving a race for the menus is
    invisible to content-based checks, so `_session_detached` gates on `mInRealtime` plus
    `mVersionUpdateEnd` liveness; and `mPathLateral`/`mTrackEdge` only describe a car projected
    onto the track spline, so `_exceeds_track_limits` compares their magnitudes against the car's
    half-width rather than dividing — in a garage stall the edge is stubbed to ~0.025 m, sometimes
    negative zero, which a ratio turns into either a division by zero or hundreds of car widths
    off track; and leaving an online server blanks the server (`mServerName` '-none-', IP and port
    0, `mGameMode` 0) in the last frames while the session index and clock carry on, so the server
    is reported as `host_key` apart from the session key and the lifecycle reads it as a relabel. `_map_run_state` / `_map_flag` / `_map_session_type` raise on
    unmapped values rather than defaulting. Aid interventions are derived, not reported:
    `_detect_tc_intervention` from the raw-vs-filtered throttle gap, `_detect_abs_intervention`
    from wheel slip ratio (LMU applies ABS downstream of the brake filter).
    - **Which car a livery is comes from the sim, not from a table of livery names.** Scoring
      publishes a team/livery string and a coarse class, so `start()` reads the installed-car
      list once (`lmu_rest.py::car_packages_by_livery`) and hands a `CarCatalog` to the
      connector. That resolves livery → **vehicle package** — the folder LMU installs a car
      into, which is its physics identity — and `car_mapping.py` names the 36 packages rather
      than the 566 liveries sharing them. A new paint job needs no edit; a new car needs one
      row. The fetch is on `start()` because that runs on the manager's thread, where the poll
      loop's intolerance of a blocking socket does not apply; a list not served yet defers the
      start and `ConnectorManager` retries.
    - **A completed lap is timed from the telemetry buffer, never from scoring.** Each frame
      carries the lap before its own as the gap between two consecutive telemetry `mLapStartET`
      values (`_DriverRuntimeCache.observe_lap`). Those values change together with `mLapNumber`.
      Scoring's `mLastLapTime` lags the telemetry lap number by a scoring tick, so read at the lap
      change it names the lap before. A lap LMU never timed publishes a lap start that is not positive
      (`_is_timed_lap_start`): 0.0 on another driver's first lap after joining the server, -1.0 on the
      player's own lap out of the pits before the first crossing. Finishing it times nothing, and its
      running clock starts at the first frame seen of it.
  - `beamng/` (BeamNG.drive) — the sim publishes a dashboard, not a session, so the connector is
    fed by the Setup Whisperer mod bundled under `beamng/mod/` (install steps in `beamng/README.md`, the
    game-Lua findings in `design_beamng_session_export.md`). The mod sends BeamNG's world vectors
    as they are; BeamNG's world is right-handed with z up, so `_shared_frame` rotates them into the
    shared frame as (x, z, −y) — swapping y and z alone would mirror every corner. Two UDP streams from two Lua VMs that
    share no memory, joined on the vehicle id: JSON `session`/`geom`/`frame`/`lap` on 4570 — a
    `hello` to 4571 forces a resend, so attaching mid-session costs no wait — and a fixed-size C
    car struct on 4572, where a size mismatch raises rather than reading as a dead stream. Frames
    are kept across drains, not cleared: they arrive slower than the poll, and their absence from
    one poll is not the end of the race (`racing` is). What the sim simply does not have:
    no pit lane (`is_in_pit` is a constant, and the overlay is asked for outright with
    `show_overlay=True`), no track temperature (`_UNKNOWN_BUCKET`), and no tyre age —
    `TyreAgeTracker` accumulates it from distance and reads a condition RISE as a fresh set. Tyre
    temperature is real only when a tyre-model mod is installed: **branch on `SW_TYRE_MEASURED`**,
    never on the value, which is a plausible default otherwise. Track limits come from `onRoad`;
    the frames' own `invalid` never fires for them. A frame's `lap` and `place` go through
    `_whole_number`: Lua has one number type, so JSON may spell 3 as 3.0, and anything that is not
    a whole number raises. Car setup is captured in two halves that are
    not derivable from each other, since BeamNG applies tuning to the suspension's rest length:
    the tuning menu's own slider values arrive in a `setup` packet (published on change — no hook
    means "the setup was edited", so the mod watches the values), converted to the menu's display
    scale rather than the jbeam's internal one; the geometry they settle into (camber, toe, caster,
    SAI) rides in the car struct, measured with BeamNG's own `advancedwheeldebug.lua` formulas.
    `SetupJournal` appends both to `beamng_setups.jsonl` on change, ahead of the idle gate because
    the tuning menu is reached from the garage, where the connector is otherwise standing down;
    `setup_report.py` reads it back and diffs. `check_session_lua.py` measures the mod's track
    maths against analytically-known paths — not a pytest test, since it needs `lupa`.
  - `tracking_connector.py` — the boundary all connectors emit through. Owns the LOADED→ACTIVE
    pre-flight validation gate, constructs the one `SessionLifecycle` per connector, publishes
    `SessionStatus` + `GameState` to the registry, and runs feed-stall-aware stale-driver cleanup.
    Also answers `game_context()`: the `GAME_NAME` it speaks to (the same string it emits as
    `simulator_name`, so a report cannot name a different game than the session), its own class as
    the origin, and its current `GameQuirk`s.
    Its tick loop paces the per-frame read on `time.perf_counter()` and warns "RUNNING SLOW" with the
    overshoot in ms and the frames missed on any overrun; every interval and deadline in the code base
    is measured on that clock, because `time.monotonic()` ticks at 15.6 ms on Windows.

### Game quirks (what a sim cannot tell you)

`models/core/game_quirks.py`. A quirk is one plain-language statement about what a simulator does
not model or does not report, carried next to the game name into the copied lap report so the
reader — human or coaching model — knows which conclusions the numbers can carry. `STATIC_QUIRKS`
holds what is true of the sim regardless (BeamNG's aero has no floor term, so rake buys nothing);
`game_quirks()` adds what only live telemetry can settle. Those runtime answers go through
`CapabilityLatch`: **a yes latches and never flips back**, because one frame carrying real values
proves the capability while a car sitting at ambient does not disprove it, and `resolved` is `None`
until the first observation so nothing is claimed before there is data. `TelemetryCoach` freezes the
context into `RetainedLap` at lap completion — quirks describe the moment a lap was set, and asking
again at copy time would attach the next session's caveats to these numbers.
- **tracking/** — live world state and lap building:
  - `driver_registry.py` — `DriverRegistry`: lock-free store of all drivers, segment/class/position
    indexes, proximity queries. The single source of which cars are near the player.
  - `session_state_manager.py` — validates and emits session transitions. Re-emit is driven by a
    watched-field comparison against a store-time snapshot, not the live object (several owners
    mutate the stored session in place). `emit_session_end` is the sole `SessionEndEvent` producer.
  - `session_lifecycle.py` — `SessionLifecycle`, the one owner of every session rule (see below).
  - `segment_tracker.py`, `lap_processing.py`, `driver_lap_recorder.py`,
    `player_telemetry_handler.py` — build segmented laps from frames. Both paths record a lap left
    by teleporting to the pits as `DriverLapStats.teleported_to_pit(lap)` (`models/driver/`).
  - `lap_validator.py` — flags bad laps (implausible average speed, time/frame mismatch, pit, jitter).
    `assess_completed_lap` is the one finalize step for the player's laps and the AI's: it reads the
    lap's `LapTrace` and times, covers and validates the lap from it. `log_rejected_lap` is the one
    log of why a lap failed.
    - `resolve_lap_time` times a finished lap from the sim hint on the frame that closed it. With no
      hint, it uses when the trace brings the car back to the line. With no hint and frames that are
      not one lap, it drops the lap. A hint on any of the lap's own frames is never used: every
      connector puts a lap's time on the frame that opens the next one, so those name the lap before.
    - **A lap counts only if its frames hold one lap from the line to the line.**
      `is_full_coverage` requires the trace to pass `line_to_line_shortfall` and fewer than 30% of
      segments to be unrecorded. That is the lenient bar for fuel and stint accounting.
      `validation_cause` adds `partial_lap` when it fails, `frame_gap` for more than
      `MAX_UNRECORDED_M` between two frames, and more than 2% of segments missing.
  - **What a frame says about its lap lives on the lap.** `TelemetryLap.add_frame` folds each
    frame's flags into the lap as it arrives, so nothing per-frame is buffered beside the lap.
  - `lap_bucket_store.py` — reference laps keyed by condition bucket. Only buckets a reader has asked
    for stay in memory; a lap stored into any other is persisted, not kept. Every store is gated on
    the car's best stored time in those conditions, read from the DB the first time a lap in them is
    stored, so a slower lap never replaces a faster one whatever the session was primed for.
    `TelemetryLap.reference_shortfall` is the one test of a stored lap. It must be one lap from the
    line to the line, and its time must agree with its trace within `LAP_TIME_FRAME_TOLERANCE`. It
    gates both a bucket's use as a reference and its best time's use as that gate.
- **events/** — `telemetry_receiver.py` (owns the `RaceEngineer`), event/bucket/driver-performance models.
  - **A dropped receiver is closed.** `TrackingConnector._stop_telemetry_receiver`, the one place a
    receiver is let go, calls `close()`, which stops the engineer's lap worker and the planner's
    memos without waiting. A worker thread references everything its processor reaches, so one left
    running keeps a finished session's laps, references and coaches resident for good.
- **race_engineer.py** — instantiates the coaches in `_initialize_coaches()` and fans every
  lifecycle hook out to them.
  - **With a `LapRecordings`, every lap the player completes is handed to it** in `_intake_lap`,
    whether or not the lap counts, with the session and the connector's `GameContext` as they stand
    at the lap boundary. Another driver's lap, and one left over from another session, are not.
  - **Only a player lap recorded from the line to the line is segmented** (`is_full_coverage`);
    any other has no lap clock to segment by, and goes to the stint logger unsegmented.
  - **Nothing that reads the lap store runs on the connector thread.** Completed laps and the
    bucket's reference lap (`BucketReferenceLoad`, a >1 s DB read) both go through the one FIFO
    `BackgroundWorker`, so a reference and the laps around it land in order. Results install in
    `_drain_processed_laps`. A reference lands only while its bucket is still `_requested_bucket_key`,
    and none is shown in between. A processor that raises takes the process down through the thread
    excepthook.

## Session lifecycle (the one canonical status)

`TelemetrySession.status: SessionStatus` is the single stored answer to "where are we in the
session": a flat 10-member enum, `NO_SESSION` plus pre/running/checkered for each of practice,
qualifying and race.

- `session_type` and `stage` are **derived properties** of the status (`_COMPOSITION` in
  `models/session/session_status.py` is the one table; `SessionStatus.of` is its inverse), so a
  type/stage disagreement is unrepresentable. Both raise on `NO_SESSION`. Callers holding a bare
  status guard with `.is_live`.
- `SessionFlag` (NONE/GREEN/YELLOW/RED/PAUSED) is the **orthogonal** axis. `NONE` must stay
  distinct from YELLOW — folding the axes renders the starting grid as a full-course yellow.
- `GameState` survives alongside, narrowed to "what data the connector has validated".

`SessionLifecycle.observe(SessionObservation) -> SessionSnapshot` is the only method: no `reset()`,
no `arm()`, no call-order contract. Connectors report READINGS, never conclusions.
`run_state=None` means "this frame carries no lifecycle information, hold the current stage".
The rules it concentrates — stated once here rather than once per sim:

- **checkered** — latches a baseline from the player's lap (minus one when they lead); completes
  when the player passes it or pits. Deliberately LIVE throughout.
- **identity** — a session is its `session_key` on its `host_key` (the server; `None` on sims
  without one). A host reading that changes while the clock carries on (within
  `CLOCK_CARRIES_ON_S`) is a **relabel** of the same session: another host brings its own clock.
- **stale republish** — a completed identity still reporting FINISHED is `NO_SESSION`.
- **restart** — the same key reappearing NOT_STARTED/RUNNING clears the completion and mints a new id.
- **rewind** — a clock regression corroborated by lap regression is a restart; the clock alone is a
  benign rebase, reported as `clock_rebase_s`.
- **abandon** — no session key, or the player's car leaving the scoring array, ends the session and
  records its identity as completed, so the sim republishing it cannot mint a second id.

**Stages are OPTIONAL PER SIM.** AC may never report a pre stage, so `PRE_*` must stay additive:
it may enable the grid strategy, it must never trigger a destructive action.

Coaches receive two distinct hooks: `on_session_change` for a genuinely new session (the expensive
path — track rebuild, announcement, reference-lap clear) and `on_session_update` for a same-session
edge (`PRE_RACE`→`RACE`, a late race length).

## coaching/ (the coaches + strategy)

Coaches implement `coach_base.py::ICoachBase`. Active set (from `RaceEngineer._initialize_coaches`):
`TrafficCoach` (`traffic_manager.py`), `AwarenessCoach` (`awareness_manager.py`),
`TrackLimitCoach` (`track_limit_manager.py`), `PlayerStintLogger` (`stint_logger.py`),
`PitPlanner` wrapped by `GatekeeperCoach` (`gatekeeper_coach.py`), `TelemetryCoach`
(`telemetry_coach.py`), `RejoinHelper` (`rejoin_helper.py`).

- **`coach_group.py`** — `CoachGroup`: several coaches as one, every hook handed to each member.
  `GatekeeperCoach` and `SolidCarsGate` are groups that hold a few hooks back.
- **`gatekeeper_coach.py`** — wraps other coaches so they only speak when it is safe (no traffic).
- **`solid_cars_gate.py`** — `SolidCarsGate`: the one place where talk about the other cars is held
  back in a ghost session. `RaceEngineer._initialize_coaches` puts `TrafficCoach`, `AwarenessCoach`
  and `RejoinHelper` behind it; it withholds the on-track hooks (`before_graphic_update`,
  `on_player_telemetry_update`, `on_sector_change`, `on_player_lap_completed`) when
  `current_session.cars_collide` is False and forwards the session hooks always.
- **`traffic_manager.py`** — crash hazards ahead. Groups them into incidents by the gap in player
  arrival time (`traffic_manager_helpers.py::_group_incidents`), resolves a lane per incident, and
  speaks the sequence — "Go right then left". The plan is rebuilt every frame and re-spoken when it
  changes, so a hazard that moves earns a correction; see `choices.md`.
- **`awareness_manager.py`** — side-proximity, yellow-flag and rear-end warnings. The rear-end test
  solves braking kinematics in `rear_end_model.py` rather than using raw closing speed, which is
  structurally positive in a braking zone. Needs a populated reference lap; silent without one.
- **`rejoin_helper.py`** — a four-state machine, `ROLLING → CRASHED → HOLD → GO`, plus `GO → HOLD`
  for a driver still stationary when fresh traffic arrives and a silent return to `ROLLING` from
  anywhere once the speed is back. `CRASHED` needs off-pace *and* misaligned, so a slow-but-straight
  lap is not a rejoin; "Go go go!" is only ever the release of a "Hold, hold!", never a standalone
  remark. Alignment uses `PlayerTelemetry.heading_x/heading_z`, not velocity, because a spun or
  stationary car's velocity says nothing about where its nose points.
- **`telemetry_coach.py`** — backs the "Copy Last Lap" / "Copy Fast Lap" buttons. Freezes each lap
  into a `RetainedLap` with the context its report needs, because the report is rendered only when
  the user clicks copy. Retained laps survive session, track and weather changes. The game context
  (origin and quirks) comes from the connector that owns the `TelemetryReceiver`, passed down
  through the engineer; a provider that fails raises.
- **`stint_logger.py`** — writes two records per completed lap: the lap boundary record
  (`race_stints`) and a lap sample (`lap_samples`) for the pooled degradation model. Neither write
  can cost the other. The stint bookkeeping runs on the connector thread at lap completion; both
  rows go to SQLite on the logger's own `stint-storage` thread, so the realtime loop never waits on
  the database. `RaceEngineer.flush_pending_laps` waits for them at session end. It keeps **two clocks, deliberately distinct**: `_tyre_fitted_lap` anchors
  `tyre_age_laps` and moves only on a real tyre change, while `_current_stint_index` groups laps for
  the per-stint intercepts and also breaks on a refuel — a splash shifts the baseline without fitting
  new rubber. The tyre change arrives as the `on_tyre_changed` event (detected frame-by-frame in
  `player_telemetry_handler.py`) and is held pending until the next *stored* lap, because the stop
  happens on an out-lap that starts in the pits and is never stored. Refuel is the one signal no
  event carries, so it is read across lap boundaries: fuel above where the last stored lap ended.
- Analyzers/helpers: `traffic_manager_helpers.py`, `telemetry_report.py`.
- **`aero_stall.py`** — the car's aero per frame, estimated the way the lap's
  `GameContext.aero_stall` says its sim allows (`models/core/aero_stall_source.py`); never how it
  splits between the axles. Each estimate carries its own report `legend` and `sector_lines(frame
  positions)`:
  - `AeroStallFromLoads` (AC, LMU) → `MappedStalls`, via `lap_aero` (the map) and `stalls_on_map`
    (the per-frame flags). Per lap, on calm frames above 10 m/s with both axles on the ground, the
    four corners' load (`WheelData.load_n`) and the channels at a 0.25 s mean, one weighted
    least-squares solve (`_map_fit`) fits the car's load = weight × (1 + vertical g along the road),
    lateral g² - plus the weight shift when the source's `whole_contact_force` is false (LMU's
    suspension force: the links carry part of what braking shifts) - and speed² × the aero over front
    ride height and rake. The vertical g along the road (`LapMotion.road_vertical_g`) is the sim's,
    read along the body's up axis, plus the longitudinal g × the body's lean against the road (its
    pitch less the path's slope): the axis leans forward as the nose dives, and braking would read as
    less weight on the car. The weight shift is what the tyres push, in g: the longitudinal g - the speed's change on
    every sim - plus the road's climb, the sine of the path's slope from `velocity_y` over the
    velocity (`LapMotion.weight_shift_g`). The aero over front ride height and rake (rake = rear −
    front, + nose down) is a sum of Gaussian bumps `MAP_BUMP_STEP_MM` (4 front, 6 rake) apart and
    `MAP_BUMP_WIDTH_MM` (4, 6) wide, kept where the at-speed frames reach them for 0.25 s, scaled to
    add up to one everywhere, tied to their mean: straying by the whole lap aero costs one reading's
    noise. Fitting the aero as one number instead lets the weight term soak up a loss that comes only
    at some speeds. Each frame is weighted by 1 / its noise: the spread of a one-coefficient fit's
    leftover load over the calm frames in its band of `SHIFT_BANDS_G` (0.3, 0.6, 0.9, 1.2, 1.6 g
    either way), never less than a lighter band's; frames within one smoothing window count as one
    reading. The solve's covariance gives each map node's error. `AeroMap` reads the map on 2 mm
    nodes with at least `MIN_MAP_SUPPORT_S` (0.5 s) of at-speed calm frames near them (`_Support`, a
    Gaussian-blurred histogram); its normal is its median over those frames. A frame is a stall where
    (normal − its node's coefficient) × speed² passes `STALL_LOAD_SHARE` (2%) of the car's load,
    weight + normal × speed², and the node's coefficient sits `STALL_SIGMAS` (3) errors below the
    normal, above 100 km/h with both axles on the ground - calm or not: a stall region counts
    wherever the car goes there, kerbs included. A car the air lifts loses the same way, growing more
    lift. The report's figure is `downforce_lost`, (normal − coefficient) / |normal|: the share of the
    normal downforce gone (of the normal lift gained, for a car the air lifts). A sector reports the
    stalled seconds, to a tenth (none when that rounds to 0.0s), and the most lost. An axle whose load
    (both wheels, raw) is under
    `OFF_GROUND_LOAD_SHARE` (10%) of its lap median above 100 km/h is off the ground
    (`LapMotion.off_ground`): the sector says for how long (`Front Axle Off The Ground: 0.78 s`), and
    nothing is fitted or flagged while either axle is, nor within the smoothing window of it. Each
    frame carries the seconds it stands for (`LapMotion.moment_s`, split between frames that repeat a
    moment). A lap with fewer than 500 calm frames to fit has no estimate.
  - `AeroStallFromCompression` (ACC) → `CompressionStalls`: either axle's mean suspension travel at
    or past the mark for the lap's car class, above 100 km/h; a sector reports the seconds of it, the
    same way. A class without marks gives no estimate.
  - Calm: per 10 m of lap distance, the four wheels' summed suspension-travel rate (0.1 s mean) stays
    under 3× the lap's median.
  `LapMotion.of` reads a lap and is None for one whose frames carry no vertical g (a stored lap).
- **`telemetry_report.py`** — the copy-lap sector report. It compares the player against the
  reference **in the reference's own units**:
  - Sectors are the reference lap's `sector_spans()`, so the same reference always yields the same
    sectors whatever the player lap, and together they cover the lap exactly once.
  - Every time is read off the two laps' `LapClock`s over the same distance range, never off frame
    or segment timestamps, so sector deltas add up to the lap delta and a sector's phase deltas add up
    to the sector. A sum that disagrees beyond rounding raises.
  - Within a sector, `phase_runs` splits it into stretches of one driving phase. END, TRANSITION and
    unclassified segments join the run before them.
  - A lap whose recorded time differs from its own frames by more than `LAP_TIME_FRAME_TOLERANCE` is
    refused. A smaller difference (above 0.3%) is printed on a `Lap Clock:` header line.
  - The minimum speed replays the player's frames through the same `SegmentSample` the reference
    was built with, and prints both: `Ref 125.7 / Player 111.7 (-14.0)`.
  - Each sector prints `ABS Active:` and `TC Active:` from the frames' `abs_active` / `tc_active`: the
    share of the sector's length and the seconds the aid intervened (each frame standing for the
    stretch up to the next), and the lowest and highest speed it intervened at. `not active` when it
    never did, `not available` when no frame carries the channel (AC without the CSP feed, a lap
    restored from storage); a channel carried by only some frames of the sector raises.
  - Rake/Roll/Heave read `transition to X during PHASE in N s`: X is the level the metric holds in
    that phase, and N is how long after the phase began it got there. A phase too short to hold
    still for 0.5 s reads `without settling`.
  - Phases are characterised by average, variance and normalized total variation
    (`_phase_stats`): per-wheel slip angle at entry, max rotation and exit, and in every phase
    suspension compression, G-force (longitudinal, lateral), front wheel angle, yaw rate and yaw
    gain. Yaw gain is yaw rate / (speed × mean front wheel angle), per metre, over the frames where
    the fronts are turned at least 1° above 18 km/h.
  - Each sector carries what the lap's aero estimate (`aero_stall.py`) says of it, with the
    estimate's legend in the header: `Aero loss: for 1.8s the car was losing up to 7% of its
    downforce` and `Front Axle Off The Ground: 0.78 s` on a sim with loads, `Aero loss: for 1.8s the
    car rode past its stall marks` on ACC. A lap without an estimate has neither.
  - The header's `Report Legend:` defines every figure the report prints — phases, the stats
    columns, each channel, its unit and its sign — since the reader has only the report.
    A block whose channels no frame carries is left out, because the sim does not publish them or
    the lap came back from storage. One carried by only some frames of the phase raises.
  - The header closes, after the game's quirks, on `Car Balance:` (`_CAR_BALANCE_NOTE`): grip is
    finite and coupled across axles and phases, so no corner's advice stands in isolation.

### Pit strategy subsystem

- **`strategy_config.py`** — `StrategyParameters` (fuel weight penalty, pit/tyre/fuel-rate times, the
  `QUALI_*` / `PRACTICE_*` briefing constants, `CONTINGENCY_LAP_FUEL_FRACTION`), `TyreChangeMode`,
  pit-stop time calculators, `FuelContingency` + its three named phases, and the wet/dry compound
  partition: `WET_CLASSES` / `SLICK_CLASSES` and the one gate `admissible_compound_classes()`.
  Nothing else in the repo answers which compounds may be *recommended*.
- **`planner_phase.py`** — the planner's own four-phase view of where a session stands, with an
  explicit transition table. There is no edge from `NO_SESSION` to `UNDER_WAY`, so every session is
  entered at `PRE`. `PRE` ends on the driver's first completed lap, not on the clock.
- **`setup_instruction.py`** — the four-state machine for the one setup instruction a race owes its
  driver (the grid fuel-and-tyre call). The obligation is discharged only by actually speaking;
  unknown (state, event) pairs raise.
- **`session_length.py`** — pure. The ONE owner of unpacking `session_total`, which is
  **polymorphic**: SECONDS for `RaceType.TIME`, a LAP COUNT for `RaceType.LAP`, discriminated by
  `race_type` alone. A lap session carries BOTH a total and a remainder and neither derives the
  other. `session_progress` is a 1-BASED CURRENT LAP, so the lap under way is added back.
- **`session_briefing.py`** — pure: the pre-session decisions *and their wording*. Passive frozen
  carriers that validate their own preconditions, `plan_practice_runs`, `plan_qualifying`, and the
  `render_*` functions. **The purity is structural**: `tests/test_session_briefing.py` parses the
  module's AST and asserts its import set exactly.
- **`frontier_fit.py`** — stochastic-frontier pace model: `extract_clean_laps`, `fit_frontier` /
  `fit_compound_frontier` (Corrected-OLS + bootstrap CIs), `exponential_recency_weights`,
  `FrontierFit`. In the pooled path it estimates only the pace *ceiling*; the joint slope fit
  survives for the legacy path used by `app.py`.
- **`canonical.py`** — canonical identity mapping for pooling: `canonical_track`, `canonical_car`,
  `compound_class`. Without these, pooling silently doesn't pool.
- **`degradation_pooling.py`** — the pooled tyre-degradation estimator (numpy-only, no DB imports):
  `clean_pooled_laps`, `fit_global_shape`, `fit_track_severity`, `blend_severity`,
  `cross_track_prior_variance`, `linearized_slope`, `DEFAULT_SHAPES` cold-start priors.
- **Lift-and-coast fuel-save model:**
  - `fuel_rate_model.py` — fits fuel-flow vs speed by regime from one lap's frame columns. The lap
    comes from the clean lap store via `load_best_player_lap`, not the laps most recently driven. The
    read and the fit (`pit_planner.py::fit_stored_fuel_rate_model`) run on the planner's
    `_fuel_rate_fit` memo, keyed by (sim, track, car, wetness) and refreshed when the driver beats
    the fitted lap; every consumer reads `_fuel_rate_model`, which is `None` until the fit lands.
  - `lift_model.py` — pure-kinematics forward simulator over the `InputCurveModel` coast/brake curves.
  - `lift_plan.py` — `find_braking_zones`, `plan_lifts` (greedy, cheapest seconds-per-litre first),
    `render_lift_plan`. **The plan is built in the units the driver executes in**, because it IS the
    instruction: lifts are whole multiples of `DEFAULT_LIFT_STEP_M` (50 m, one braking board) spread
    over at most `DEFAULT_MAX_LIFT_ZONES` (4) zones, and a straight too short to hold one whole step
    takes no lift at all. Concentrating costs little — the greedy opens the cheapest seconds-per-litre
    zones first — and buys a call the driver can hit off the boards. `render_lift_plan` therefore
    quotes the plan rather than rounding it: one distance (the upper median, so a split errs long,
    since this call only fires when the driver is down on fuel) and the zone count.
  - **The reference lap the lift plan simulates over is the LIVE one**, off the `SegmentedTrack` the
    coach hooks already carry (`PitPlanner._reference_segments`), so `track_info` is threaded down to
    `_fuel_save_prompt` and `_derive_fuel_profiles` rather than mirrored as planner state. The
    unused `record` table is never read; it has no writer.
- **`pit_planner.py`** — everything else:
  - Pace curves: `build_frontier_curves` (used by the strategy calc) is `fit_local_frontiers` — the
    clean-lap extraction and bootstrapped `fit_frontier` per compound, a pure function of the
    records and all of the cost — composed with the cheap `assemble_frontier_curves`, the only half
    that reads the pooled source. Legacy
    `build_lap_time_curves_by_compound_age` (`app.py` visualization only).
  - Optimizer: `find_optimal_pit_strategy` / `find_optimal_strategy_combined` /
    `find_all_strategy_candidates` + heuristic estimators. Fuel:
    `average_fuel_consumption_by_compound`, `derive_fuel_capacity_liters`.
    All three return an `Optional[StrategyForecast]`, which carries **exactly one** of
    `strategy` or `unestimable` (`__post_init__` enforces it). A bare `None` return still
    means "no usable lap history at all", and the three outcomes are distinct because
    only the middle one still owes the driver a fuel number.
    The two estimators differ only in objective, and both cost a stop the same way:
    `_estimate_strategy_lap_based` minimises `RaceStrategy.total_time_seconds`,
    `_estimate_strategy_time_based` maximises laps and breaks ties on that same total.
    **That total is elapsed time, pit stops included** — ranking on driving time alone
    makes a stop free, and a stop always returns a little lap time (fresher tyres,
    lighter tank), so a race that needs no stop gets planned with one and the grid
    call quotes a fraction of the fuel the race actually burns.
  - **The timed estimator's only free variable is stint length.** Stop count, lap count
    and elapsed time all follow from walking the race clock against that one choice, so
    nothing is guessed ahead of what it depends on. The last lap is the FIRST whose
    finish falls at or after the flag, which is what a timed race actually does, and it
    bounds every candidate within a lap of the flag by construction. Sizing a lap budget
    from an assumed stop count instead lets the stint fill take *more* stops than were
    budgeted without charging them against the laps already bought — the plan then wins
    the (laps, −time) ranking on a lap it cannot run.
  - **Degradation uncertainty is a gate, never a wear rate.** `coeff_a_high` is the upper
    CI bound on the slope and answers one question only:
    `degradation_uncertainty_seconds` (the band integrated over a stint,
    `band × N × (N−1) / 2`) against one pit stop's cost, in
    `degradation_is_estimable`. Under the threshold the point estimate is planned on;
    over it, `_drop_unestimable_compounds` removes the compound and the forecast comes
    back `unestimable`. The doubt is measured over the longest stint **the race** could
    contain, not the tank's — a 53-lap tank in a 19-lap race otherwise banks doubt nobody
    will ever run and aborts every sprint. `build_tyre_performance_envelopes` reads the
    point estimate for pace *and* wear: substituting the upper bound to shorten a stint
    turns "less certain" into "wears faster", and a 0.005 s/lap estimate with a wide
    interval becomes a six-lap wear cliff.
  - **Contingency fuel** (`_apply_contingency_fuel`): threaded as the `contingency` seam through all
    three optimizer entry points. `NO_CONTINGENCY` is the default and byte-for-byte legacy;
    `GRID_CONTINGENCY` is passed only by the grid branch, `IN_RACE_CONTINGENCY` by every replan.
    Applied AFTER optimisation, and returns a NEW strategy (estimators share `StintProjection`
    instances out of a cache).
  - `PitPlanner(ICoachBase)` — live strategy. **Pit-stop reactions are service-gated**: `on_pit_entry`
    only records entry fuel/tyre age; `on_pit_exit` acts only if `_pit_was_serviced` confirms real
    refuelling or a tyre change. Initial-strategy attempts are gated to once per lap **and to race
    sessions only**, so practice/qualifying never publish a `current_strategy`. Announcements are
    welcomeness-gated in `_announce_strategy`.
  - **The grid call has two halves with different evidence behind it**, and when only wear
    fails, `_announce_unknown_degradation` gives the measured half and refuses the rest
    (`render_unknown_degradation`). The load is sized to the WHOLE race, because a plan
    that cannot see the tyres cannot justify a stop either, so the tank has to reach the
    flag on its own. It is a grid call only, and unlike `_announce_no_race_data` it
    **spends** the setup instruction: the load is final, a later plan cannot improve on a
    tank already filled, and nothing publishes a `current_strategy`, so the retry loop's
    "a plan exists" guard cannot close this one.
  - **Pooled degradation integration**: module-level `PooledDegradationSource`, memoized per session
    key × the DB's `lap_samples` write generation. The chain is split by what can change
    mid-session: `_global_shape` and `_prior_variance` omit the generation, only local severity
    carries it. **NO fit runs on the calling thread** — a memo miss serves the previous model or the
    cold-start prior while the fit runs on a background thread, because both callers are the
    connector thread. `prewarm(compound)` kicks the fit and reports readiness without blocking.
  - **`wear_slope` is THE adapter boundary between a fitted slope and a planning input.**
    `degradation_pooling` reports the posterior as fitted, sign included — thin or noisy laps
    genuinely fit "tyres get faster with age" — while every consumer here is defined only for
    positive wear. The `LAP_TIME_LINEAR_MIN_SLOPE` floor therefore lives in one function that both
    the curve builder and the briefing's `_cumulative_loss` ladder call, so they cannot quote
    different wear for one compound. Model-against-model comparisons (`_snapshot_strategy_slopes`,
    `_check_degradation_drift`) read the posterior RAW: flooring a drift reference would compare a
    clamp against a clamp.
  - **Mid-race drift review**: >`DEGRADATION_DRIFT_THRESHOLD` relative drift sustained for
    `DEGRADATION_DRIFT_CONFIRM_LAPS` rebuilds the strategy and adopts **silently**, only when the
    plan materially changed; otherwise the counter resets and the snapshot rebases.
  - **Data-collection state machine**: `CollectionState`, `_update_collection_state` dispatching by
    `SessionType`. Coverage is assessed every lap because the strategy reads it; the running-session
    narration of it is gone. The one surviving line is `_announce_compound_switch`. Compounds
    `compound_class()` cannot place fall back to a raw-compound frontier fit.

#### Pre-session briefings (the `PitPlanner` side is an adapter only)

All the arithmetic and every word live in the pure `session_briefing.py`; the planner gathers values
and speaks the result.

- `_update_pre_session_briefing` is a structural sibling of `_update_collection_state` — same
  `SessionType` branch, minus the player argument — called from `on_session_change`,
  `on_session_update` and `on_weather_change`. It takes no `PlayerTelemetry` because there is none
  before green.
- Both garage briefings return silent while the session is pre and the length has not arrived
  (LMU's first-poll contract). After green an absent length is missing for good, and both
  disciplines say what needs no clock.
- `_briefing_session_seconds` converts a lap limit into seconds at the *quickest* `coeff_b` — the
  conservative direction.
- The `on_session_change` call is a **warm, not a briefing**: it kicks both off-thread fits the
  curves need, side by side, and returns silent — the local frontier fits on the
  `_briefing_frontiers` memo, keyed by the conditions-filtered records, and the pooled fit via
  `prewarm` for every compound in them. RACE spends its session-entry trigger warming the pooled
  fit the same way.
- `_briefing_curves` is `None` while the local fits are pending, and both disciplines defer on it
  through `_log_briefing_skip` exactly as they do on the pooled fit. `_retry_briefing_in_garage`
  re-runs when (lap-sample generation, pooled fit in flight, memo `generation`) moves, so garage
  frames alone resume a briefing either fit deferred.
- `_briefing_window_open(channel)` is `status.is_pre`, or a running session whose channel has never
  spoken a real briefing (a `BRIEFING_KEY_NODATA` key reopens it).
- `_briefing_fit_pending(compounds)` gates on the compounds the message will actually **name**,
  and starts every one of their fits before answering.
- `_conditions_appropriate(compound)` is the ONE weather gate, with four consumers. An
  unclassifiable compound always passes.
- **Every briefing is ONE `speak()` call with ONE composed string** — the voice queue is a plain FIFO
  that re-queues a busy message to the back. `session_briefing.py` renders session
  lengths in minutes. The live voice path uses Linnet's built-in normalizer.

**One dedup owner.** `_briefing_last_spoken` is keyed by channel (`collection` / `practice` /
`qualifying` / `race_nodata`), each key carrying `(message, wetness_bucket, temp_bucket)`, and is
initialised inside `_reset_collection_state`. Mid-race calls deliberately do **not** ride it:
`_announce_conditions_change` owns `_conditions_call_key`, a `(admissible_classes, fitted_class)`
pair that suppresses duplicate calls until either a decisive single-family reading or a driver
compound change discharges it.

**The box call judges the tyre on the car, not the tyre in the plan** — `_fitted_compound()`, never
`current_strategy`'s stint. `_pit_service` sizes the stop *at the stop*, and `_current_stint_index`
is the single owner of the stint-boundary walk that both `_find_current_stint` and `_stint_after_stop`
use.

Known follow-ups: the heuristic estimator remains in place; an enumerate-multisets +
marginal-allocation optimizer is the intended replacement. The `app.py` curve
visualization still uses the legacy raw fitter.

## models/

Plain data models, grouped by domain: `session/` (`SessionStatus`, `SessionStage`, `SessionFlag`,
`SessionObservation`, `SessionSnapshot`, `SessionType`, `RaceType`, `TelemetrySession`), `telemetry/`
(`DriverTelemetry`, `PlayerTelemetry`, `WheelData`, `WheelCompoundData`, `TelemetryLap`,
`PlayerTelemetryLap`, `LapFrames`), `track/` (segmented track/lap, sectors, geometry), `events/`, `driver/`,
`tracking/`, `core/` (`GameState`, delegates), `coaching/` (`CoachLapSnapshot`).

**A lap's frames are columns, not frame objects** (`telemetry/lap_frames.py::LapFrames`), so a lap
costs a full garbage collection a fixed handful of objects however many frames it holds.
- `@columnar` derives a frame dataclass's columns from its annotations once, and fails the import
  for a field no column holds: a number is an `array.array`, an `Optional` number adds a presence
  array, and anything else is stored once per run of frames sharing a value (a list frozen to a
  tuple), so a per-lap constant costs one entry and a mid-lap change stays exact.
- A list field whose metadata declares an `ARITY` holds exactly that many records per frame, an
  empty list, or None, and is held as the record type's own columns (it is `@columnar` too) with
  `ARITY` slots per frame, padded when the frame has none, beside a per-frame length. An append
  with any other count raises. `PlayerTelemetry.wheels` is four `WheelData` this way.
- `frames[i]` builds a fresh, detached frame; `column(name)` is a float64 copy with NaN for None;
  `latest` is the live object last appended, for per-tick readers. An append writes every column
  before the count moves, so a reader on another thread never sees half a frame.
- `numeric_columns()` is every numeric field at once, transient ones included. A record-list
  field gives one array per numeric record field, named `field.record_field`, with a row per frame
  and a column per record, NaN across a frame holding none. `TelemetryLap.frame_columns` is the
  lap's view of it.
- A lap's `frames` is `LapFrames` of its `frame_type`: `DriverTelemetry` on a `TelemetryLap`,
  `PlayerTelemetry` on a `PlayerTelemetryLap`. Per-tick readers ask the lap for `latest_frame`,
  whole-lap readers for `frame_column`, and nothing slices `frames`.
- A frame read back holds the values it was appended with. The registry writes `last_lap_time` and
  `best_lap_time` onto the live frame after it is appended, so only `latest_frame` carries those.
- A lap stored with a list of frames loads with them as `LapFrames` of its `frame_type`. A stored
  `LapFrames` missing a column fills it with the field's default, and one missing a required field
  does not load.
- A field whose metadata declares `TRANSIENT` is held while the lap is live and left out when the
  lap is pickled, so a lap restored from storage reads it as its default. A transient field without
  a default fails the import.

`TelemetrySession` carries wetness twice: the coarse `track_wetness_bucket` that keys storage and
pooling, and the raw `track_wetness_percent` that tyre *recommendation* reads. `None` when the
producer has no raw reading — a documented lower-information path. `emit_weather` writes the percent
on **every** weather tick, since the whole point of the field is the band inside one bucket.

`WheelData` carries tyre temperature five ways: `tyre_overall_temp_celsius` is whatever the sim
publishes as its own headline number (the carcass in AC/ACC/LMU, a load-biased skin average in
BeamNG), and `tyre_temp_{inner,middle,outer,core}_celsius` are the across-tread bands plus the
carcass. Sims split over which family they model, so **every connector fills all four through
`resolve_tyre_temps`**: a core-only sim has its bands substituted from the core, a band-only sim has
the middle band stand in for the core, and either substitution is declared as a quirk rather than
passed off as a measurement — a flat tread is not evidence of even loading if nothing measured it.
Which of the two a sim reports is not always a property of the title: AC and ACC share one physics
page, and whether `tyreTempI/M/O` are *written* is decided from the readings themselves
(`assetto_corsa/tyre_temps.py`, since an unwritten shared-memory field reads zero forever). rF2
reports the tread as left/centre/right in car coordinates, so `LMUConnector._tread_bands_celsius`
flips the left-hand wheels — without it an evenly loaded axle looks like it is running opposite
camber side to side. The four fields are `Optional` only because laps stored before they existed
restore as `None`; read them through `core_temp_celsius()` / `surface_temps_celsius()`, which fall
back to the headline number for those.

**Copy-report chassis channels.** `PlayerTelemetry.longitudinal_g` / `lateral_g` /
`yaw_rate_rad_s` and `WheelData.steer_angle_rad` are `TRANSIENT`: the player's live laps carry them
for the copy report, and the database never does. `PlayerTelemetry.vertical_g` (+ upward, 0 at rest)
and `pitch_rad` (the nose's angle above the horizon, + nose up) are held the same way for the aero
estimate and lap recordings, `pitch_rate_rad_s` (+ nose up) for lap recordings; the report prints
none of them. Each sim reads them in the car's own frame, so none depends on the world frame's handedness:
- LMU: `mLocalAccel` (local +x is the car's left, +y its top, +z its back), `mLocalRot.y` negated ("+y yaws
  to the right"), `mLocalRot.x` as the pitch rate (rF2 rotates right-handed about its local axes, so
  about +x the nose at -z rises; on a recorded Bahrain lap it follows the pitch angle's rate, r 0.99),
  the pitch as how far the world forward direction (`mOri` turning local -z, the one the heading comes
  from) climbs - it follows the road's slope one for one on that lap, uphill positive - and `mToe`
  negated — it is the wheel's yaw off the nose, steering included, + towards the car's right on either
  side.
- AC / ACC: `accG` ([0] + left, [1] + upward, [2] + accelerating) is car-frame whatever the Kunos document says;
  `localAngularVel[1]` is the yaw rate, + turning left, and `localAngularVel[0]` negated the pitch rate
  (it rises as the nose dives: it tracks the rake rate on AeroLogger's AC laps). `pitch` is the pitch
  as it is: on recorded Spa laps it follows the road's slope one for one, uphill positive, in both
  sims, and AC's equals AeroLogger's `asin(look_y)` on the same lap.
  `tyreContactHeading` is measured against the heading with `axis_angle_off_nose`, since it lies
  along the tyre without saying which way round. AC's slip angle is estimated from it: the car's
  direction of travel against each wheel's. `steerAngle` is the steering input, + right and about
  twice the wheel angle, and is not read.
- BeamNG: the mod's `accX` / `accY` / `accZ` (+x right, +y forward, +z up, gravity excluded, as
  BeamNG's MotionSim protocol sends them) and `toe` (+ toe-in at every corner), signed per side by
  `car_packet.wheel_steer_angle_rad`. The sim publishes no angular velocity, so `CarRotation` times
  the heading and pitch change of the car's direction between consecutive car packets on the
  packets' own clock; a vehicle's first packet cannot, and its frames wait queued for the second. The
  pitch is how far that direction climbs.

**Aero load.** `PlayerTelemetry.downforce_front_n` / `downforce_rear_n` are the air's load on
each axle in newtons, + pressing the car down, so an axle the air lifts reads negative. They are
`TRANSIENT` like the chassis channels: a live lap and its recording carry them, the database does
not. No connector fills them yet. LMU's shared memory has the fields (`mFrontDownforce`,
`mRearDownforce`), but LMU writes 0.0 there at any speed, as it does in `mDrag`,
`mFrontRideHeight`, `mRearRideHeight` and `mFrontWingHeight`; its own telemetry recorder offers no
aero channel either. Nothing in the copy report reads them.

**Corner load and aero stall source.** `WheelData.load_n` is the vertical load a corner carries, in
newtons, `TRANSIENT` like the chassis channels: AC `wheelLoad` and BeamNG the mod's `load` at the tyre,
LMU `mSuspForce` at the suspension (quirk `load-is-suspension-force`), None in ACC, which writes 0 to
`wheelLoad` over a driven lap. Each connector's `AERO_STALL_SOURCE` goes into its `GameContext`: AC and
LMU `AeroStallFromLoads` (`whole_contact_force` true for AC's tyre loads, false for LMU's suspension
force, whose four corners' sum drops about 700 N per g of braking), ACC `AeroStallFromCompression` with GT3 40/50 mm and GT4 50/60 mm front/rear
marks (quirk `aero-stall-assumed-from-compression`), BeamNG none (its `no-floor-aerodynamics` quirk).

**Lateral convention.** Every connector publishes positions in one right-handed frame with y up, so
turning from +x towards +z is turning right. `telemetry/car_axes.py` is the one definition of the
car's left in that frame. `SegmentSample` is the one place that turns positions into sides: `angle`
is positive turning left, and `normal_dx/dz` points to the driver's left.
Consumers read sides off those values directly. The spotter's velocity frame in
`awareness_manager.py` uses the same rotation.

`telemetry/lap_trace.py` — `LapTrace`: a lap's frames read as one pass from the line. It starts
after the lap timer's last restart and unwraps the distance across the line. It keeps only samples
further round the lap, so glitches and a stalled distance drop out. It extrapolates a lap whose
frames stop short of the line at the pace of its last 50 m. `TelemetryLap.trace` builds it.
- `line_to_line_shortfall` says why the frames are not one whole lap: recording opened more than
  a second into the lap, or began more than `MAX_UNRECORDED_M` (40 m) past the line; the timer
  restarted after that much recording; or the frames stop that far short of the line.
- `largest_gap_m` measures the longest stretch inside the lap without a frame.
- `line_time_s` is the lap's time by its own frames.

`track/lap_clock.py` — `LapClock`: elapsed time into one lap as a function of lap distance: a
`LapTrace` pinned to the recorded lap time. A range past the track length is timed from the start
of the same lap. `SegmentedLap.put_data`
gives every lap its `clock`. `track/sector_span.py` — `SectorSpan`: one sector of
`SegmentedLap.sector_spans()`, a benchmark plus every segment up to the next benchmark's start. The
spans start with the one holding the line. `get_sector_benchmark_at_distance` answers from the same
spans.

`track/segmented_lap.py` also holds `InputCurveModel` (`build_input_curve_model`): per-lap
max-accel/brake/coast curves fitted from segment speed traces, the coast curve recovered by
decomposing the full-throttle envelope into engine thrust and losses. It deliberately excludes engine
braking, which full-throttle data cannot reveal. Used as the lift-vs-brake classification boundary
and as the coast/brake legs of the fuel-save simulator. An envelope it cannot decompose is written
to `diagnostics/` by `utils/diagnostic_dump.py::write_failure_dump` — which logs the file it wrote
and hands the path back for the exception message — so the lap's numbers survive the failure and
can be replayed through the fit offline.

## storage/

- **`database.py`** — `DatabaseManager` (SQLite singleton).
  - **`race_stints`** — lap boundaries keyed by `(simulator, track, wetness, temperature, car,
    compound, tyre_age_laps)` with a UNIQUE constraint, so only one uninterrupted long run extends a
    degradation curve. Frames stored as ormsgpack BLOBs; each upsert stamps `updated_at` (row ids
    don't track recency because buckets are rewritten in place).
  - **`lap_buckets`** — the clean lap store: best-N laps per `(simulator, track, layout_length, car,
    wetness, temperature, tyre_compound)`. Two payload columns, and the difference matters: `payload`
    holds the `LapBucketSnapshot`, while **`player_payload` is the only place in the schema keeping a
    lap's RAW FRAME SEQUENCE**. `load_best_player_lap` reads it deliberately across compounds and
    temperatures, since the fuel curve is an engine/aero property rather than a tyre one.
    Both hold laps pickled with their frames as `LapFrames` columns. One-shot
    `_rewrite_stored_laps_as_columns` (at startup, gated by a settings key) copies the database to
    `<db>.bak-before-lap-columns` and re-pickles every row stored with a list of frame objects,
    committing row by row so an interrupted run finishes on the next start. Rows not yet rewritten
    still load through the list conversion in `TelemetryLap.__setstate__`, which the rewrite relies
    on.
  - **Stored laps are repaired once** by `storage/lap_time_repair.py`. `_repair_stored_laps` runs at
    startup, gated by a settings key, after copying the database to `<db>.bak-before-lap-repair`.
    It runs as one transaction.
    - On every sim it removes stored bests that are not one lap from the line to the line, and stint
      laps whose first frame came more than a second into the lap, together with their lap samples.
    - It re-times LMU laps recorded before `LMU_OWN_LAP_TIME_SINCE`:
      - a stored best takes its trace's line time;
      - a stint lap takes the gap to the next stint lap's start, or its last frame's lap timer;
      - a lap sample takes its stint lap's time, or the session-clock gap to the next sample when
        its own or the next sample's stored time confirms it. Otherwise the sample is removed.
  - **Stored frame values a connector used to publish wrong are rewritten once** by
    `storage/stored_frame_repair.py`. Each `FrameRewrite` in `FRAME_REWRITES` names its simulators
    and a function per frame field, and `_rewrite_stored_frames` applies each one to every frame in
    `lap_buckets` and `race_stints`, in one transaction with its settings key. None takes a backup,
    since each has an exact inverse:
    - BeamNG positions, velocities and headings have z negated, out of the mirror image the old
      plain y/z swap produced.
    - AC and ACC gears are renumbered from the Kunos page's (reverse 0, neutral 1) to the model's,
      and their clutch turned into pedal travel.
  - **Startup compacts the file when it pays.** `_vacuum_if_worthwhile` runs `VACUUM` once free pages
    reach `VACUUM_FREE_FRACTION` (20%) of the file. A full rebuild costs ~34 s on a 560 MB database,
    and routine writes mostly reuse freed pages, so it fires after bulk frees such as the rewrite.
  - **`lap_samples`** — pooled degradation store: append-only, one row per clean lap, plain INSERT
    and never upsert, because the pooled model needs N and every individual time. Write:
    `store_lap_sample`; reads are `lru_cache`d and cleared on every store/seed. One-shot
    `seed_lap_samples_from_race_stints` migrates race_stints rows in with `provenance='seeded'`.
    One-shot `_backfill_lap_sample_stints` re-segments `provenance='live'` rows on the same rule the
    logger applies live (a compound change re-ages the tyres, fuel rising opens a group), repairing
    rows written while every session recorded a single stint. Seeded rows keep `stint_index=0`:
    race_stints never held boundaries, so there is nothing in them to recover.

- **`lap_recordings.py`** — the player's laps at full resolution, so a spin can be read back from
  the car's real path rather than its projection on the 10 m segments. `LapRecordings.record` reads
  the session, game and the lap's judgement into the recording's metadata on the caller's thread
  and queues the lap; its own `BackgroundWorker` reads the frames and writes the files, so the
  connector thread pays for neither. A write that fails takes the process down through the thread
  excepthook.
  - Files land in `<directory>/<game>/<track>-<length>m/<car>/wet<bucket>-temp<bucket>/`. The track
    name carries the layout; the rounded length tells apart layouts sharing a name, as the lap
    buckets do. Always kept, and replaced rather than added to, which bounds the disk:
    `last.parquet`, any lap that is complete and full coverage, valid or not; `fastest.parquet`, one
    that is also `is_valid` and quicker than the kept one, whose time is read off its file the first
    time it is compared, so a fastest from an earlier run is only beaten by a quicker lap. Under
    `--record` (`keep_every_lap`) every lap also gets `<UTC time>-lap<number>-<lap id>.parquet`.
  - A lap is encoded once and byte-copied to its other files; each is written to a `.part` and
    renamed, so a file either holds the whole lap or is not there.
  - `LapRecording` is the file's content and its one reader and writer: `metadata` (format version,
    game with its quirks, session, car, the lap with its validity, `validation_cause`, every
    invalidation flag and its frame/segment counts) in the Parquet schema metadata, and `columns`,
    the lap's `frame_columns()` with transient channels, a wheel channel flattened on disk to
    `wheels.<channel>.<wheel>` and stacked back on read. Clocks, lap distance/progress and world
    position are float64, every other channel float32; zstd with byte-stream-split floats puts an
    11-minute Nordschleife lap at 60 Hz under 9 MB. `.npz` recordings from before still read.

## utils/

- **`background_worker.py`** — generic threads for work the connector thread must not wait on.
  Neither catches: a job that raises takes the process down through the thread excepthook.
  - `BackgroundWorker` — one consumer thread running an injected processor over a FIFO of jobs;
    the owner drains results non-blocking.
  - `BackgroundMemo` — the value of a pure `compute(key)` for the one key currently wanted, on a
    `BackgroundWorker` started by the first `request`. `get()` and `pending` install landed values
    on the owner's thread, and a value that lands for a key no longer requested is dropped.
    `refresh()` recomputes the key while the old value is still served. `generation` counts
    landings, so an owner that deferred can tell a value has landed since, even one that landed
    before it looked again.

## voice/ and ui/

- **voice/** — `voice_client.py` (`VoiceClient` protocol + `VoiceModuleClient`), `voice.py` (priority
  queue + WAV cache). The `_LinnetVoiceTTS` adapter uses `linnet-tts` and
  the shared VoxRT Linnet 35M weights in `linnet/`. Each cache miss synthesises one whole
  utterance at 24 kHz. Both `linnet-en-m1` (default) and `linnet-en-f1` live in `linnet/voices/`.
  - **Which voice is `utils/voice_manager.py::choose_voice_key` alone**, since only it holds the
    inputs: the stored `last_voice_key`, then `DEFAULT_VOICE_KEY`, then whatever single voice is
    installed. The thread loads models and never picks one. Nothing is installed by default that the
    constant names, so a thread that chose for itself could only choose wrong.
  - **The model loads before any realtime thread runs.** `run_app()` passes the chosen key to
    `VoiceModuleClient.start()`, which loads it on the main thread and only then starts
    `VoicePlayerThread`. This keeps model loading out of the tracking loop.
    `VoiceManager` (one per `RaceEngineer`)
    re-requests the same key as a `PRIORITY_CHANGE_LANGUAGE` message, which the thread finds already
    loaded; a voice picked in the UI still loads on the thread.
  - Speaking with no model loaded raises: `VoiceModuleClient.start()` has already refused to run
    without an installed voice, so it means the ordering above broke, and a dropped call is a coach
    the driver cannot tell from a quiet one.
- **ui/** — `overlay_window.py` (always-on-top pygame overlay), `track_visualizer.py`, `layout.py`,
  `text_cache.py`.
  - `TrackVisualizer.render()` calls `_draw_copy_buttons` before its early returns: the status goes
    `NO_SESSION` the moment a session ends, which is exactly when the driver wants to copy it.
    Layout branches on the status alone. An unknown session length renders as a placeholder rather
    than raising — the render loop has no handler above it.
  - `DeltaGraphWindow` shows itself only while the player is lapping. It applies the generic half
    itself (session running, track and lap data present) and takes the per-sim half from
    `TelemetrySession.show_overlay`, the connector's own verdict on its game state — not from the
    newest lap frame, whose pit flag stops being written when the sim stops publishing player
    telemetry (which is what returning to the garage does) while the session keeps being rebuilt
    from scoring.
  - The delta graph's lap ends at the frame that crosses the line (lap distance dropping by more
    than a segment), never at a lap number change: AC and ACC wrap the distance a few frames before
    the lap number ticks. Each frame of the tracker's live lap object is read once; a new lap object
    only moves where reading starts. Only a new reference lap replays the current one.
  - On Windows each frame is presented with per-pixel alpha via `win32_layered_window.py`
    (`UpdateLayeredWindow`); the SDL GPU renderer is the non-Windows fallback. `present` rejects any
    pixel layout other than SDL's native `SRCALPHA` rather than blitting garbage. It premultiplies the
    frame straight into the window's DIB through a uint16 scratch made with it (`premultiply_into`),
    so a frame allocates no pixel buffer: pygame's `premul_alpha` makes a new surface every call and,
    with the machine out of memory, dereferences the failed allocation and kills the process.
  - The delta graph's bottom pane plots the reference brake trace, a live player brake line and the
    player speed line, coloured by the `abs_active`/`tc_active` frame flags OR-ed per segment.
  - `_graph_bands` owns the window's vertical stack — time graph, its delta bar, speed graph, its
    delta bar, footer — and every drawing routine takes its band from it rather than re-deriving
    offsets. Each **delta bar** fills from the centre of the graph above it: right when the player
    is ahead, left when behind, full at ±`TIME_SCALE` s / ±`SPEED_DELTA_SCALE` km/h. Lime/red on
    speed, purple/orange on time, lime and purple meaning faster. Both are handed an *advantage*
    (speed delta as is, running time delta sign-flipped) so a full bar means the same on either.
  - The footer strip is the **segment delta report** (`ui/segment_delta_report.py`). It reports
    time, not speed. On leaving a sector benchmark it latches the time delta of every phase run just
    driven — braking ◁, entry ▽, exit △, acceleration ▷ — and holds it for the following straight.
    The span runs **braking point to the end of the next straight**, not the whole sector.
    `sequence_span` chains corners less than `JOIN_STRAIGHT_S` apart into one sequence, drawn
    bracketed per corner. Joins (`PHASE_MAX_ROT`, `PHASE_TRANSITION`, `PHASE_END`) are charged to the
    run they lead *into* and are never dropped, so runs tile the span and sum to the recorded delta.
    Each run's delta is the *difference* of cumulative deltas the accumulators already carry, so the
    strip cannot disagree with the graph above it. The **straight projection** integrates both exit
    speeds forward along the max-acceleration curve, capped at the speed the reference reaches, and
    is drawn hollow to read as forecast. Markers are **drawn as polygons, not typed** — Segoe UI has
    no distinct geometric-triangle glyphs and pygame does no font fallback. Run grouping is shared
    with the post-lap report via `models/track/phase_runs.py::consecutive_runs`. Each report carries
    the running delta its span opens on (`start_delta_s`) and each projection the segments it speaks
    for, so what the strip showed can be placed against the lap without re-reading the accumulators.
  - **A span is reported once the driver is off its last segment**, not when the sector completes.
    The sector boundary falls on that segment, so completion arrives one frame into it — and a
    segment's delta is the mean over the frames driven through it, which one frame in is the moment
    of entry. `_completed_span` holds the span until `_build_completed_span` sees the driver
    elsewhere. The same wait gives the straight projection an exit speed averaged over the whole
    exit segment rather than its first frame.
  - **The strip accounts for the whole lap in two currencies.** A sequence's runs are measured; the
    straight after it is forecast from the exit speed, and the two tile — one sequence's straight
    runs to the next one's braking point. Only the stretch from the line to the first braking point
    is covered by neither, and the previous lap's last projection spoke for it.
  - `ui/lap_delta_ledger.py` writes all of that to the log: every sequence as it latches, and at the
    lap boundary the lap's delta split into what the runs measured, what the projected stretches
    really cost, and what nothing covered — plus each projection against its own stretch, which is
    the only way to see whether a forecast held. A straight the driver never finished stays
    unmeasured rather than borrowing a figure; the lap's last one is measured against the lap's own
    closing delta, since it runs to the line however far it was projected. The window mints a fresh
    ledger wherever it retires the accumulators, and `_retire_lap` is the single lap-boundary owner:
    it accounts before the reset wipes what the accounting reads.

## tests/

`pytest` under `tests/` (run with `-o addopts=""` to skip the coverage plugin args).
Strategy/collection: `test_pit_planner.py`, `test_frontier_fit.py`. Pre-session briefings:
`test_session_briefing.py` (the pure module, plus the AST purity test) and
`test_pre_session_briefing.py` (the adapter end-to-end; its DB double **holds**
`get_global_lap_samples` on a `threading.Event`, or the fit-gate assertions would measure the test's
own speed). `test_session_length.py`. `test_background_worker.py` covers the worker and memo
threading contract. Pooled degradation: `test_degradation_pooling.py`, `test_canonical.py`,
`test_lap_samples.py`, `test_stint_logger.py`. `test_lap_frames.py` covers the columnar lap store,
including its GC-object count and append cost, for AI and player frames. `player_laps.py` builds
real player frames and laps for tests that care about only a few fields, and `synthetic_circuit.py`
a whole lap driven at the limit. Others cover coaches, connectors, tracking, geometry,
UI logic, and `driver_registry` (incl. property-based tests).
`test_segment_delta_report.py` covers the overlay footer and `test_lap_delta_ledger.py` its lap
accounting. `test_smoke_replay_lap.py` runs real schema init + the real write path against a copy of
`test_records.database`, and records the replayed lap through a real `LapRecordings`.
`test_lap_recordings.py` covers the recording file and which laps are kept, `test_connector_manager.py` and
`test_command_line.py` the way `--record` reaches the connectors.
