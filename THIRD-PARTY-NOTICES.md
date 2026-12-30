# Third-party notices

Setup Whisperer is licensed under the GNU General Public License v3.0 or later (SPDX:
`GPL-3.0-or-later`; see `LICENSE`). This file records third-party material that
carries its own terms.

Three kinds of material are listed here.

1. **Code in this repository.** Third-party and derived files carry their own
   notices; project-written code that runs inside a third-party host is noted
   here so its status is clear. Reproduce those notices when you redistribute
   Setup Whisperer in source or binary form.
2. **Dependencies** used by the app and its tests. You do not need this section
   for a source distribution as pip fetches them separately. Include their
   licences and notices when redistributing them in a frozen or bundled build.
3. **Voice assets** downloaded separately by the launcher.

---

## 1. Code included in this repository

### pyRfactor2SharedMemory — MIT

`game_monitor/connectors/lmu/rfactor2_shared_memory.py` maps the rFactor 2 and
Le Mans Ultimate shared-memory layout. It is derived from `rF2data.py` in
[TonyWhitley/pyRfactor2SharedMemory](https://github.com/TonyWhitley/pyRfactor2SharedMemory),
which is itself auto-generated from The Iron Wolf's `rF2Data.cs` in
[TheIronWolfModding/rF2SharedMemoryMapPlugin](https://github.com/TheIronWolfModding/rF2SharedMemoryMapPlugin).
`lmu_connector.py` reads the simulator through these structures, and
`ConnectorManager` selects that connector whenever Le Mans Ultimate is running.

```
MIT License

Copyright (c) 2021 Tony Whitley

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The MIT licence is compatible with GPLv3. The combined work is distributed
under GPL-3.0-or-later, and the notice above satisfies MIT's attribution
condition. The upstream rF2SharedMemoryMapPlugin repository is published under
GPL-3.0; attribution to The Iron Wolf for the original layout is included here.

### The Setup Whisperer BeamNG mod — project code, GPLv3-or-later with a combination permission

`game_monitor/connectors/beamng/mod/` is project code, not third-party code. It
was written from scratch: no vendor source is copied, and its only `require` is
of its own sibling module. It calls BeamNG's documented extension points — a
`modScript.lua` picked up by `core/modmanager.lua`, and a UDP protocol dropped
into `lua/vehicle/protocols/` — rather than embedding anything from the game.

It is licensed under GPL-3.0-or-later like the rest of Setup Whisperer, with an
additional permission under section 7 for combination with BeamNG.drive. See
`game_monitor/connectors/beamng/mod/LICENSE-EXCEPTION.md`, which also explains
what uploading to BeamNG's own mod repository does and does not require.

### CSP Lua apps for Assetto Corsa — project code, GPLv3-or-later with a combination permission

`game_monitor/connectors/assetto_corsa/csp_app/SetupWhisperer/SetupWhisperer.lua` and
`tools/aero_logger/AeroLogger/AeroLogger.lua` (each with its `manifest.ini`)
were written from scratch for this project against Custom Shaders Patch's
documented Lua API. No vendor or third-party code is included.

`SetupWhisperer.lua` is a CSP Lua app installed into Assetto Corsa's `apps/lua`
directory by `csp_app_installer.py`; it publishes CSP's rain and track-wetness
values to `SetupWhisperer.Conditions.v1` for the connector. `AeroLogger.lua` is a
standalone calibration logger under `tools/aero_logger/`; the app neither
imports nor installs it.

Both are licensed under GPL-3.0-or-later as part of Setup Whisperer and carry an
additional permission under section 7 for combination with Assetto Corsa and
Custom Shaders Patch. See
`game_monitor/connectors/assetto_corsa/csp_app/SetupWhisperer/LICENSE-EXCEPTION.md`
and `tools/aero_logger/AeroLogger/LICENSE-EXCEPTION.md`.

### Shared-memory layouts (Assetto Corsa, ACC)

`game_monitor/connectors/assetto_corsa/memory_layout.py` and
`game_monitor/connectors/assetto_corsa_competizione/memory_layout.py` declare
`ctypes` structures matching the shared-memory pages that Kunos documents for
third-party apps. They are interface descriptions written against a published
specification, not copied source, and no vendor code is included.

### Web dashboard assets

`visualization/templates/index.html`, `visualization/static/script.js` and
`visualization/static/style.css` are project code. They load no third-party
JavaScript, CSS, fonts or CDN assets; the stylesheet uses system fonts only.

---

## 2. Direct dependencies

All 14 direct packages in `requirements.txt` are used by the app or its tests
and are compatible with GPL-3.0-or-later. Because Setup Whisperer includes Apache-2.0
code (`linnet-tts`, `pyarrow`), distribute the combined work under **GPLv3 or
later**. [Apache-2.0 is incompatible with GPLv2](https://www.apache.org/licenses/GPL-compatibility.html).

| Package | Licence | Use |
| --- | --- | --- |
| Flask | BSD-3-Clause | Runtime |
| matplotlib | matplotlib licence (PSF-2.0-based, BSD-style) | Runtime |
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Runtime |
| ormsgpack | Apache-2.0 OR MIT | Runtime |
| psutil | BSD-3-Clause | Runtime |
| pydantic | MIT | Runtime |
| pyarrow | Apache-2.0 | Runtime |
| pygame | LGPL-2.1-only (§3 permits use under GPLv2 or later) | Runtime |
| linnet-tts | Apache-2.0 | Runtime |
| yappi | MIT | Runtime |
| pyperclip | BSD-3-Clause | Runtime |
| pytest | MIT | Tests only |
| pytest-cov | MIT | Tests only |
| hypothesis | MPL-2.0 (GPLv3-compatible) | Tests only |

`game_monitor/connectors/beamng/check_session_lua.py` is an optional offline
harness for the BeamNG Lua files. It is not imported by the app or run by
pytest and requires `lupa` (MIT) to be installed separately.

`tools/aero_logger/` is a standalone developer calibration tool; see section 1
for its CSP Lua app.

### LinnetTTS runtime

Linux and macOS install `linnet-tts` 0.4.0 from PyPI wheels. Windows builds
[the pinned v0.4.0 source](https://github.com/VoxRT/LinnetTTS/tree/cdb88d37777306f688537723935fc93ec816625c)
with Rust 1.85+ and Visual Studio C++ Build Tools. Its only Python runtime
dependency is `numpy>=1.21`. The native Rust extension (`bindings/python`,
`runtime/linnet-tts` and `runtime/linnet-ops`, all Apache-2.0) directly links
`serde`, `serde_json` and `pyo3` (each MIT OR Apache-2.0). Transitive Rust
crates are resolved at build time and are not vendored here.

---

## 3. Voice models

No weights are committed. `tools/bootstrap.ps1` downloads
[VoxRT/linnet-en-35m, weights-v2](https://huggingface.co/VoxRT/linnet-en-35m/tree/2a8dab99038cd905868fce06997cccb4d491d1a0)
into the gitignored `linnet/` directory. Apache-2.0 covers all of these model
assets.

- `linnet-en-35m.fp16.safetensors` (about 79 MiB) and `tokenizer.model`
  (about 100 KB) are shared.
- `voices/linnet-en-m1.npy` (male, `DEFAULT_VOICE_KEY` in `utils/constants.py`)
  and `voices/linnet-en-f1.npy` (female) are about 14 KB each. VoxRT designed
  both synthetic voices from text descriptions with Qwen3-TTS-12Hz-1.7B-VoiceDesign
  (Apache-2.0), without cloning a performer.
- `LICENSE` and `NOTICE` are saved alongside the weights by the launcher.

When redistributing Linnet code or assets, include the upstream `LICENSE` and
`NOTICE` under [Apache-2.0 §4](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
When bundling weights, also include the training-data credits and licences from
the [model card](https://github.com/VoxRT/LinnetTTS/blob/main/docs/model-card.md#training-data-and-licenses).

### Upstream NOTICE

```
LinnetTTS
Copyright 2026 Wiseport Ltd. (trading as VoxRT)

The LinnetTTS source code and the linnet-en-35m model weights, tokenizer and built-in voices are
licensed under the Apache License, Version 2.0 (LICENSE).

The model was trained on third-party speech corpora, several of them licensed under CC BY 4.0 or
CC BY 3.0. They are credited, with their licenses and sources, in the model card, "Training data and
licenses": model-card.md in a weights release, docs/model-card.md in the source repository, and
https://github.com/VoxRT/LinnetTTS/blob/main/docs/model-card.md.
```

### Training data

The Flow LM was trained on 6,012 hours of English speech from Emilia-YODAS
(CC BY 4.0, derived from YouTube CC BY 3.0), HiFiTTS-2 (CC BY 4.0 manifests and
public-domain LibriVox recordings), LibriTTS-R (CC BY 4.0) and 74 hours of
synthetic Qwen3-TTS speech (Apache-2.0).

The frozen audio codec used 5,612 hours across eight languages, mostly CC BY 4.0,
CC0 and Apache-2.0. That includes two exceptions worth checking before
redistribution.

- 36 hours (about 0.6%) of Crowdsourced Latin American Spanish (OpenSLR 61
  and 71–75) carry CC BY-SA 4.0.
- 17 hours (about 0.3%) of Russian speech are described only as “commercial use permitted”.

VoxRT publishes the weights under Apache-2.0 and notes that whether trained
weights are an adaptation under ShareAlike is legally unsettled.
[Creative Commons designates GPLv3 as compatible with BY-SA 4.0](https://creativecommons.org/compatible-licenses/)
in one direction. If ShareAlike applies, an adaptation can therefore be conveyed
under GPLv3 consistently with Setup Whisperer's licence. Attribution still applies.

---

## Trademarks and game content

Assetto Corsa, Assetto Corsa Competizione, Le Mans Ultimate, rFactor 2 and
BeamNG.drive are trademarks of their respective owners (Kunos Simulazioni,
Studio 397, Motorsport Games, BeamNG GmbH). Custom Shaders Patch (CSP) is a
third-party community modification for Assetto Corsa; SecondMonitor is a
third-party Assetto Corsa app, and Tyre Wear and Thermals Redux is a third-party
BeamNG.drive mod. CSP, SecondMonitor and Tyre Wear and Thermals Redux are
optional third-party tools or modifications and are not included in this
repository.

Setup Whisperer is an unofficial, independent tool and is not affiliated with, endorsed
by, or supported by any of them. Names are used only to identify the simulators
and tools the software interoperates with. The screenshot in this repository
depicts the overlay running over Le Mans Ultimate; the underlying game imagery
remains the property of its publisher.
