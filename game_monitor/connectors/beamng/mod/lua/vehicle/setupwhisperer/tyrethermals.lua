-- Copyright (C) 2026 Lorenzo Boccaccia
-- SPDX-License-Identifier: GPL-3.0-or-later
--
-- With an additional permission under GPLv3 section 7 for combination with
-- BeamNG.drive -- see LICENSE-EXCEPTION.md in the mod directory.

-- Per-tyre thermal and wear state, read from Luuk's Tyre Wear and Thermals Redux
-- if installed. Wraps gui.send("TyreWearThermals", ...) before guihooks drops
-- the stream for unsubscribed UIs. Without the mod every wheel reads DEFAULTS
-- and consumers use the measured flag rather than the values.

local M = {}

local DEFAULT_TEMP_C = 70
-- Condition is a percentage; default to 100 (new), not 1 (shot).
local DEFAULT_CONDITION = 100
local DEFAULT_GRIP = 1

local DEFAULTS = {
  inner = DEFAULT_TEMP_C,
  middle = DEFAULT_TEMP_C,
  outer = DEFAULT_TEMP_C,
  core = DEFAULT_TEMP_C,
  average = DEFAULT_TEMP_C,
  working = DEFAULT_TEMP_C,
  condition = DEFAULT_CONDITION,
  grip = DEFAULT_GRIP,
}

local CHANNEL = 'TyreWearThermals'

local readings = {}
local originalSend

-- temp[1..3] are the skin zones the mod averages as "skin"; temp[4] is the core.
local function normalise(entry)
  local temp = entry.temp or {}
  return {
    inner = temp[1] or DEFAULT_TEMP_C,
    middle = temp[2] or DEFAULT_TEMP_C,
    outer = temp[3] or DEFAULT_TEMP_C,
    core = temp[4] or DEFAULT_TEMP_C,
    average = entry.avg_temp or DEFAULT_TEMP_C,
    working = entry.working_temp or DEFAULT_TEMP_C,
    condition = entry.condition or DEFAULT_CONDITION,
    grip = entry.tyreGrip or DEFAULT_GRIP,
  }
end

local function absorb(payload)
  local fresh = {}
  for _, entry in ipairs(payload.data) do
    if entry.name then fresh[entry.name] = normalise(entry) end
  end
  readings = fresh
end

local function capture(channel, payload)
  if channel == CHANNEL and type(payload) == 'table' and type(payload.data) == 'table' then
    absorb(payload)
  end
  return originalSend(channel, payload)
end

local function attach()
  if originalSend or type(gui) ~= 'table' or type(gui.send) ~= 'function' then return end
  originalSend = gui.send
  gui.send = capture
end

-- A reset re-spawns the wheels; the mod refills readings on its next frame.
local function forget()
  readings = {}
end

local function forWheel(name)
  return readings[name] or DEFAULTS
end

local function isMeasured()
  return next(readings) ~= nil
end

M.attach = attach
M.forget = forget
M.forWheel = forWheel
M.isMeasured = isMeasured

return M
