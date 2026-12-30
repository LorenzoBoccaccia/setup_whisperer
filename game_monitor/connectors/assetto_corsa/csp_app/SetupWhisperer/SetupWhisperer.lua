-- Copyright (C) 2026 Lorenzo Boccaccia
-- SPDX-License-Identifier: GPL-3.0-or-later
--
-- With an additional permission under GPLv3 section 7 for combination with
-- Assetto Corsa and Custom Shaders Patch -- see LICENSE-EXCEPTION.md in this
-- directory.

-- Relays the track conditions CSP simulates to Setup Whisperer: AC's own shared memory
-- carries no weather, and CSP exposes it only to scripts running in the game.
-- Page name, layout and period must match CspConditions and SetupWhispererConditions.

local PUBLISH_PERIOD_S = 10

local page = ac.writeMemoryMappedFile('SetupWhisperer.Conditions.v1', [[
  uint32_t sequence;
  float rainIntensity;
  float rainWetness;
  float rainWater;
]])

local function publish()
  local sim = ac.getSim()
  page.rainIntensity = sim.rainIntensity
  page.rainWetness = sim.rainWetness
  page.rainWater = sim.rainWater
  page.sequence = page.sequence + 1
end

publish()
setInterval(publish, PUBLISH_PERIOD_S)

function windowMain()
  ui.text(string.format('Publish #%d', page.sequence))
  ui.text(string.format('Wetness %.2f  Water %.2f  Rain %.2f', page.rainWetness, page.rainWater, page.rainIntensity))
end
