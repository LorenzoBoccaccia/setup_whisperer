-- Copyright (C) 2026 Lorenzo Boccaccia
-- SPDX-License-Identifier: GPL-3.0-or-later
--
-- With an additional permission under GPLv3 section 7 for combination with
-- BeamNG.drive -- see LICENSE-EXCEPTION.md in the mod directory.

-- Setup Whisperer car telemetry as a BeamNG UDP protocol: the game ffi.cdef's
-- getStructDefinition(), calls fillStruct() at getMaxUpdateRate(), and sendto()s
-- the packed struct (see lua/vehicle/protocols.lua).
--
-- Enable under Options > Other > Protocols > "Other protocols"; address, port
-- and rate come from settings.
--
-- BeamNG has no tyre thermals or wear (unlike brake thermals); these come from
-- a tyre model mod when installed, defaults otherwise -- see setupwhisperer/tyrethermals.

local tyreThermals = require('setupwhisperer.tyrethermals')

local M = {}

local WHEEL_SLOTS = 4

local slotOrder -- wheel index per corner slot; rebuilt lazily, see buildSlotOrder
local designClearanceMm -- per slot, design-pose chassis-to-contact-patch

local function init()
  slotOrder = nil
  designClearanceMm = nil
  tyreThermals.attach()
end

local function reset()
  -- A reset can follow a part swap, so neither the corner mapping nor the
  -- design clearance the ride height builds on can still be trusted.
  slotOrder = nil
  designClearanceMm = nil
  tyreThermals.forget()
end

local function getAddress()       return settings.getValue('protocols_setupwhisperer_address') or '127.0.0.1' end
local function getPort()          return settings.getValue('protocols_setupwhisperer_port') or 4572 end
local function getMaxUpdateRate() return settings.getValue('protocols_setupwhisperer_maxUpdateRate') or 60 end

local function isPhysicsStepUsed()
  -- Graphics step: min(rate, fps); physics step would allow up to 2 kHz at a high cost.
  return false
end

local function getStructDefinition()
  return [[
    char           magic[4];        // "SWT1"
    unsigned       timeMs;          // vehicle VM uptime, ms
    int            vehId;           // BeamNG object id, matches the GE session stream
    float          posX, posY, posZ;
    float          velX, velY, velZ;
    float          accX, accY, accZ;      // car frame, gravity excluded: +x right, +y forward, +z up
    float          dirX, dirY, dirZ;      // forward unit vector
    float          upX,  upY,  upZ;
    float          speed;           // m/s, wheelspeed
    float          rpm;
    int            gear;            // reverse < 0, neutral 0, 1..n forward
    float          throttle, brake, clutch, steering;
    float          fuel;            // litres
    float          fuelCapacity;    // litres
    float          engTemp;         // C, coolant
    float          oilTemp;         // C
    // Chassis datum to road per axle, as AC/ACC/rF2 measure it. Carries a
    // per-car datum offset; rake and deltas are exact.
    float          rideHeightFront; // mm
    float          rideHeightRear;  // mm
    float          wheelSpeed[4];   // m/s at the contact patch
    // Slip is a velocity in m/s (getSlipVelEnergyDownPeakForceDepthMats): divide
    // by, or atan2 against, the wheel's ground speed for ratio/angle.
    float          slip[4];         // longitudinal slip velocity, m/s
    float          slipVelLat[4];   // lateral slip velocity, m/s
    float          load[4];         // wheels[i].downForce, N
    float          brakeTemp[4];    // C, brake surface
    float          brakeCoreTemp[4];// C
    float          tyrePressure[4]; // kPa gauge
    // Alignment in the CHASSIS frame (not the road's), so body roll does not
    // read as camber; the frames agree at rest.
    float          camber[4];       // deg, - is the top of the wheel leaning in
    float          toe[4];          // deg, + is toe-in
    float          caster[4];       // deg, steered corners only, 0 elsewhere
    float          sai[4];          // deg, steering axis inclination, steered corners only
    float          suspTravel[4];   // mm, + is compression from the design pose
    float          tyreTemp[4];        // C, load-biased average over the skin
    float          tyreTempInner[4];   // C
    float          tyreTempMiddle[4];  // C
    float          tyreTempOuter[4];   // C
    float          tyreTempCore[4];    // C
    float          tyreWorkingTemp[4]; // C, the tyre's ideal operating temperature
    float          tyreCondition[4];   // percent, 100 new .. 0 destroyed
    float          tyreGrip[4];        // friction coefficient the tyre model applies
    unsigned       flags;           // see SW_x
    float          damage;          // 0..1-ish, beamstate damage
  ]]
end

local SW_ABS_ACTIVE   = 2 ^ 0
local SW_TC_ACTIVE    = 2 ^ 1
local SW_ESC_ACTIVE   = 2 ^ 2
local SW_HANDBRAKE    = 2 ^ 3
local SW_ENGINE_ON    = 2 ^ 4
local SW_HAS_ABS      = 2 ^ 5
local SW_HAS_ESC      = 2 ^ 6
local SW_SHIFT_LIGHT  = 2 ^ 7
-- Tyre readings came from an installed tyre model rather than the defaults.
local SW_TYRE_MEASURED = 2 ^ 8

local acos, deg = math.acos, math.deg

local INFINITY = math.huge

-- acos() of a dot product goes NaN if a node pair degenerates; clamp to 0.
local function finite(x)
  if x ~= x or x == INFINITY or x == -INFINITY then return 0 end
  return x
end

local function signOf(x)
  return x < 0 and -1 or 1
end

-- wheels.wheels is not ordered FL,FR,RL,RR. Map by wheel names (the jbeam
-- convention: FL/FR/RL/RR), falling back to static design node positions.
local CORNER_SLOT = {FL = 1, FR = 2, RL = 3, RR = 4}

local function slotsFromWheelNames()
  local found, byName = 0, {}
  for i = 0, (wheels.wheelCount or 0) - 1 do
    local wd = wheels.wheels[i]
    local slot = wd and wd.name and CORNER_SLOT[string.upper(wd.name)]
    if slot and not byName[slot] then
      byName[slot], found = i, found + 1
    end
  end
  return found == WHEEL_SLOTS and byName or nil
end

local function buildSlotOrder()
  local entries = {}
  for i = 0, (wheels.wheelCount or 0) - 1 do
    local wd = wheels.wheels[i]
    local node = wd and v.data.nodes[wd.node1]
    if node then
      table.insert(entries, {idx = i, fwd = node.pos.y, side = node.pos.x})
    end
  end
  -- jbeam axes: -y is forward and +x is left, so front-first is ascending y
  -- and left-first is descending x.
  table.sort(entries, function(a, b)
    if math.abs(a.fwd - b.fwd) > 0.2 then return a.fwd < b.fwd end
    return a.side > b.side
  end)
  slotOrder = {}
  for i = 1, math.min(WHEEL_SLOTS, #entries) do
    slotOrder[i] = entries[i].idx
  end
end

local function resolveSlotOrder()
  slotOrder = slotsFromWheelNames()
  if not slotOrder then buildSlotOrder() end
end

-- Ride height as AC/ACC/rF2 measure it: chassis datum straight down to the road
-- per corner (not the lowest bodywork). Design clearance is constant per car;
-- suspension travel moves it, and compression brings the body down.
-- The datum is the jbeam reference node, so absolute values carry a per-car
-- offset; rake and deltas are exact.
local function buildDesignClearance()
  local refSpec = v.data.refNodes and v.data.refNodes[0]
  local ref = refSpec and v.data.nodes[refSpec.ref]
  if not ref or not slotOrder then return end
  local heights = {}
  for slot = 1, WHEEL_SLOTS do
    local wd = slotOrder[slot] and wheels.wheels[slotOrder[slot]]
    local hub = wd and v.data.nodes[wd.node1]
    if not hub then return end
    heights[slot] = (ref.pos.z - (hub.pos.z - (wd.radius or 0))) * 1000
  end
  designClearanceMm = heights
end

local function fillStruct(o, dtSim)
  if not electrics.values.watertemp then
    return -- vehicle not fully initialised yet; protocols.lua sends the zeroed packet
  end
  if not slotOrder or #slotOrder == 0 then
    resolveSlotOrder()
  end

  o.magic = 'SWT1'
  o.timeMs = obj:getSimTime() * 1000
  o.vehId = objectId

  local px, py, pz = obj:getPositionXYZ()
  o.posX, o.posY, o.posZ = px, py, pz
  local vx, vy, vz = obj:getVelocityXYZ()
  o.velX, o.velY, o.velZ = vx, vy, vz

  local ffisensors = sensors.ffiSensors
  o.accX, o.accY, o.accZ = -ffisensors.sensorX, -ffisensors.sensorY, -ffisensors.sensorZ

  local fwd = obj:getDirectionVector()
  o.dirX, o.dirY, o.dirZ = fwd.x, fwd.y, fwd.z
  local up = obj:getDirectionVectorUp()
  o.upX, o.upY, o.upZ = up.x, up.y, up.z

  o.speed = electrics.values.wheelspeed or electrics.values.airspeed or 0
  o.rpm = electrics.values.rpm or 0
  o.gear = electrics.values.gearIndex or 0
  o.throttle = electrics.values.throttle or 0
  o.brake = electrics.values.brake or 0
  o.clutch = electrics.values.clutch or 0
  o.steering = electrics.values.steering_input or electrics.values.steering or 0
  o.fuel = electrics.values.fuelVolume or 0
  o.fuelCapacity = electrics.values.fuelCapacity or 0
  o.engTemp = electrics.values.watertemp or 0
  o.oilTemp = electrics.values.oiltemp or 0

  local envPressure = obj:getEnvPressure()
  local right = fwd:cross(up)
  for slot = 1, WHEEL_SLOTS do
    local idx = slotOrder[slot]
    local wd = idx and wheels.wheels[idx]
    if wd then
      o.wheelSpeed[slot - 1] = (wd.angularVelocity or 0) * (wd.radius or 0) * (wd.wheelDir or 1)
      o.slip[slot - 1] = wd.lastSlip or 0
      o.slipVelLat[slot - 1] = wd.lastSideSlip or 0

      -- Difference of vehicle-local node positions is already in car axes;
      -- .z is the suspension travel component.
      local disp = obj:getNodePositionRelative(wd.node1)
      disp:setSub(obj:getOriginalNodePositionRelative(wd.node1))
      o.suspTravel[slot - 1] = disp.z * 1000
      o.load[slot - 1] = wd.downForce or 0
      o.brakeTemp[slot - 1] = wd.brakeSurfaceTemperature or 0
      o.brakeCoreTemp[slot - 1] = wd.brakeCoreTemperature or 0

      local groupId = wd.pressureGroup and v.data.pressureGroups and v.data.pressureGroups[wd.pressureGroup]
      o.tyrePressure[slot - 1] = groupId and math.max((obj:getGroupPressure(groupId) - envPressure) * 0.001, 0) or 0

      -- Alignment follows lua/vehicle/extensions/advancedwheeldebug.lua so the
      -- numbers match the in-game Advanced Wheel Debug app.
      o.camber[slot - 1] = finite(90 - deg(acos(obj:nodeVecPlanarCos(wd.node2, wd.node1, up, right))))

      -- node1 -> node2 runs outboard on one side and inboard on the mirror;
      -- fold into [0,90] and sign by the axle's forward component.
      local toe = deg(acos(obj:nodeVecPlanarCos(wd.node1, wd.node2, right, fwd)))
      if toe > 90 then toe = 180 - toe end
      o.toe[slot - 1] = finite(toe * signOf(obj:nodeVecCos(wd.node1, wd.node2, fwd)))

      -- Only steered corners have a steering axis to measure one against.
      if wd.steerAxisUp and wd.steerAxisDown then
        local casterSign = -obj:nodeVecCos(wd.steerAxisUp, wd.steerAxisDown, fwd)
        o.caster[slot - 1] = finite(
          deg(acos(obj:nodeVecPlanarCos(wd.steerAxisUp, wd.steerAxisDown, up, fwd))) * signOf(casterSign))
        o.sai[slot - 1] = finite(deg(acos(obj:nodeVecPlanarCos(wd.steerAxisUp, wd.steerAxisDown, up, right))))
      else
        o.caster[slot - 1], o.sai[slot - 1] = 0, 0
      end

      local tyre = tyreThermals.forWheel(wd.name)
      o.tyreTemp[slot - 1] = tyre.average
      o.tyreTempInner[slot - 1] = tyre.inner
      o.tyreTempMiddle[slot - 1] = tyre.middle
      o.tyreTempOuter[slot - 1] = tyre.outer
      o.tyreTempCore[slot - 1] = tyre.core
      o.tyreWorkingTemp[slot - 1] = tyre.working
      o.tyreCondition[slot - 1] = tyre.condition
      o.tyreGrip[slot - 1] = tyre.grip
    end
  end

  if not designClearanceMm then buildDesignClearance() end
  if designClearanceMm then
    local function corner(slot) return designClearanceMm[slot] - o.suspTravel[slot - 1] end
    o.rideHeightFront = (corner(1) + corner(2)) / 2
    o.rideHeightRear = (corner(3) + corner(4)) / 2
  else
    o.rideHeightFront, o.rideHeightRear = 0, 0
  end

  local flags = 0
  if electrics.values.hasABS then
    flags = flags + SW_HAS_ABS
    if (electrics.values.absActive or 0) ~= 0 then flags = flags + SW_ABS_ACTIVE end
  end
  if electrics.values.hasESC then
    flags = flags + SW_HAS_ESC
    if (electrics.values.escActive or 0) ~= 0 then flags = flags + SW_ESC_ACTIVE end
  end
  if (electrics.values.tcsActive or 0) ~= 0 then flags = flags + SW_TC_ACTIVE end
  if (electrics.values.parkingbrake or 0) ~= 0 then flags = flags + SW_HANDBRAKE end
  if (electrics.values.engineRunning or 0) ~= 0 then flags = flags + SW_ENGINE_ON end
  if electrics.values.shouldShift then flags = flags + SW_SHIFT_LIGHT end
  if tyreThermals.isMeasured() then flags = flags + SW_TYRE_MEASURED end
  o.flags = flags

  o.damage = (beamstate and beamstate.damage or 0) / 10000
end

M.init = init
M.reset = reset
M.getAddress = getAddress
M.getPort = getPort
M.getMaxUpdateRate = getMaxUpdateRate
M.getStructDefinition = getStructDefinition
M.fillStruct = fillStruct
M.isPhysicsStepUsed = isPhysicsStepUsed

return M
