# Setup Whisperer

A real-time race engineer for sim racing. It reads live telemetry out of the
simulator, tracks every car on track, and coaches you by voice and through an
on-screen overlay — strategy, traffic, track limits and pace.

![The overlay running over Le Mans Ultimate](screenshot.png)

Setup Whisperer is an unofficial, independent tool. It is not affiliated with or endorsed
by Kunos Simulazioni, Studio 397, Motorsport Games or BeamNG GmbH.

## What it does

- **Strategy** — pit windows, fuel targets and tyre choice from a pooled
  degradation model fitted to your own stints, not a lookup table.
- **Traffic** — warns about faster classes closing, cars alongside, and where a
  pass or a lift is actually available.
- **Track limits** — flags the corner you lost the lap in, per sim's own rules.
- **Pace** — live delta against a reference lap, split by segment, with the
  braking and lift points that explain the gap.
- **Voice** — VoxRT Linnet 35M speaks the coach's calls locally. Once the model
  is installed, speech works offline.

## Supported simulators

| Simulator | Transport | Extra setup |
| --- | --- | --- |
| Le Mans Ultimate | rFactor 2 shared memory | Its REST server on `localhost:6397` supplies race length before the session clock starts |
| Assetto Corsa | Shared memory + UDP | Opponent data needs the optional **SecondMonitor** app publishing `acpmf_secondMonitor`; driver-aid activation comes from the UDP remote-telemetry stream on port 9996; rain and track wetness come from the bundled CSP Lua app, installed automatically into `apps/lua/SetupWhisperer` |
| Assetto Corsa Competizione | Shared memory + UDP listeners | — |
| BeamNG.drive | Two UDP streams from the bundled Setup Whisperer mod | The mod must be installed — see [`game_monitor/connectors/beamng/README.md`](game_monitor/connectors/beamng/README.md) |

The connector for the running sim is selected automatically.

BeamNG publishes a dashboard rather than a session, so everything a coach needs
to build laps from it — track length, checkpoints, who else is out there — comes
from the Setup Whisperer mod included in this repository under
`game_monitor/connectors/beamng/mod/`. It is GPLv3 like the rest of Setup Whisperer, with
an additional permission for combination with BeamNG.drive; see
[`LICENSE-EXCEPTION.md`](game_monitor/connectors/beamng/mod/LICENSE-EXCEPTION.md).
The bundled Assetto Corsa CSP Lua app under
`game_monitor/connectors/assetto_corsa/csp_app/SetupWhisperer/` carries an
analogous permission for Assetto Corsa and Custom Shaders Patch; see its
[`LICENSE-EXCEPTION.md`](game_monitor/connectors/assetto_corsa/csp_app/SetupWhisperer/LICENSE-EXCEPTION.md).

## Requirements

- **Windows.** The overlay is a Win32 layered window and the sims publish their
  telemetry through Windows named shared memory, so the live path is
  Windows-only. The offline dashboard and the test suite run anywhere.
- **Python 3.10 or newer** (numpy 2.2 sets the floor). On Windows, use
  **3.10–3.12**: `matplotlib==3.8.4` has no cp313 wheels, so `tools/bootstrap.ps1`
  refuses newer interpreters.

## Install

On Windows, install Rust 1.85+ and Visual Studio C++ Build Tools, then run
`start.bat`. It sets up the environment, builds `linnet-tts` 0.4.0 from pinned
source and fetches both voices. Linux and macOS use wheels from PyPI.

To install the Python packages by hand on Windows:
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### Voice models

The weights live outside Git. For a manual install, copy these files from
[VoxRT/linnet-en-35m (weights-v2)](https://huggingface.co/VoxRT/linnet-en-35m/tree/2a8dab99038cd905868fce06997cccb4d491d1a0)
into the checkout. `start.bat` does this automatically.

```
linnet/
  linnet-en-35m.fp16.safetensors
  tokenizer.model
  voices/
    linnet-en-m1.npy
    linnet-en-f1.npy
  LICENSE
  NOTICE
```

The two voices share the same model. The default is `linnet-en-m1` (male).
Choose `linnet-en-f1` (female) in the voice picker to switch.

## Running

```
.venv\Scripts\python main.py
```

or `start.bat`, which does the same thing. Start the sim first or after — the
connector picks it up either way.

Every run keeps, under `recordings/`, the last and the fastest lap you drove for
each game, track layout, car and weather bucket, with every telemetry channel at
full rate, as Parquet (under 10 MB for an 11-minute lap). Add `--record` to keep
every lap you complete besides.

For offline analysis of stored laps there is a separate Flask dashboard:

```
.venv\Scripts\python app.py
```

It reads the same `records.db` and does not touch the live runtime.

## Tests

```
python -m pytest
```

`pyproject.toml` turns on coverage by default. Three tests read the
`test_records.database` fixture at the repository root.

## Repository layout

`project.md` is the map of where everything lives, and `choices.md` records why
the design is the way it is — including the ones that look wrong until you read
the reasoning. `tech.md` is the engineering standard the code is held to,
`design_degradation_pooling.md` describes the pooled tyre-degradation model the
strategy runs on, and `design_beamng_session_export.md` describes the Setup Whisperer
mod's BeamNG session and car telemetry export.

## Licence

Setup Whisperer is free software, licensed under the **GNU General Public License v3.0
or later**. See [`LICENSE`](LICENSE) for the full text.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

Third-party code included here, and the licences of the dependencies a bundled
build redistributes, are listed in
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
