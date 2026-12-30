-- Copyright (C) 2026 Lorenzo Boccaccia
-- SPDX-License-Identifier: GPL-3.0-or-later
--
-- With an additional permission under GPLv3 section 7 for combination with
-- Assetto Corsa and Custom Shaders Patch -- see LICENSE-EXCEPTION.md in this
-- directory.

-- Logs the player car's aero load and chassis state once per physics record,
-- alongside AC's own tyre and aero loads, from CSP data alone.
-- Writes one CSV chunk per second in logs/<session>/, each with its own header.

local CHUNK_PERIOD_S = 1
local WINGS = 8

local sessionFolder = string.format('%s/logs/%s_%s_%s', ac.getFolder(ac.FolderID.ScriptOrigin),
  os.date('%Y%m%d-%H%M%S'), ac.getCarID(0), ac.getTrackFullID('-'))
io.createDir(sessionFolder)

local columns = {
  'timestamp_ms', 'lap_count', 'lap_time_ms', 'spline_position', 'in_pitlane',
  'speed_ms', 'local_vel_x', 'local_vel_y', 'local_vel_z',
  'accel_g_x', 'accel_g_y', 'accel_g_z',
  'ang_vel_x', 'ang_vel_y', 'ang_vel_z',
  'pos_x', 'pos_y', 'pos_z', 'vel_x', 'vel_y', 'vel_z',
  'look_x', 'look_y', 'look_z', 'up_x', 'up_y', 'up_z', 'side_x', 'side_y', 'side_z',
  'gas', 'brake', 'steer_deg', 'gear', 'rpm', 'fuel_l',
  'ride_height_front_m', 'ride_height_rear_m',
  'air_density', 'aero_lift_front', 'aero_lift_rear', 'aero_drag',
}
for i = 0, 3 do
  for _, field in ipairs({
    'load_n', 'susp_travel_m', 'radius_m', 'loaded_radius_m', 'camber_deg', 'slip_angle_deg', 'slip_ratio',
    'contact_x', 'contact_y', 'contact_z', 'normal_x', 'normal_y', 'normal_z', 'centre_x', 'centre_y', 'centre_z',
  }) do
    columns[#columns + 1] = string.format('wheel%d_%s', i, field)
  end
end
for i = 0, WINGS - 1 do
  for _, field in ipairs({ 'cl', 'cd', 'aoa', 'angle', 'yaw_angle', 'ground_height_m' }) do
    columns[#columns + 1] = string.format('wing%d_%s', i, field)
  end
end
local header = table.concat(columns, ',') .. '\n'

local lines = {}
local chunk = 0
local frames = 0
local lastTimestamp = -1

local function flush()
  if #lines == 0 then return end
  chunk = chunk + 1
  io.saveAsync(string.format('%s/chunk_%06d.csv', sessionFolder, chunk), header .. table.concat(lines))
  lines = {}
end

local function describeCar(car)
  io.save(sessionFolder .. '/car.txt', string.format(
    'car=%s\nname=%s\ntrack=%s\nmass_kg=%.3f\ncg_height_m=%.4f\nwings=%d\n',
    ac.getCarID(0), ac.getCarName(0), ac.getTrackFullID('-'), car.mass, car.cgHeight,
    #ac.getCarPhysics(0).wings))
end

local function record(car, physics)
  local v = {
    car.timestamp, car.lapCount, car.lapTimeMs, car.splinePosition, car.isInPitlane and 1 or 0,
    car.speedMs, car.localVelocity.x, car.localVelocity.y, car.localVelocity.z,
    car.acceleration.x, car.acceleration.y, car.acceleration.z,
    car.localAngularVelocity.x, car.localAngularVelocity.y, car.localAngularVelocity.z,
    car.position.x, car.position.y, car.position.z, car.velocity.x, car.velocity.y, car.velocity.z,
    car.look.x, car.look.y, car.look.z, car.up.x, car.up.y, car.up.z, car.side.x, car.side.y, car.side.z,
    car.gas, car.brake, car.steer, car.gear, car.rpm, car.fuel,
    car.rideHeight[0], car.rideHeight[1],
    physics.airDensity, car.aeroLiftFront, car.aeroLiftRear, car.aeroDrag,
  }
  for i = 0, 3 do
    local wheel = car.wheels[i]
    v[#v + 1] = wheel.load
    v[#v + 1] = wheel.suspensionTravel
    v[#v + 1] = wheel.tyreRadius
    v[#v + 1] = wheel.tyreLoadedRadius
    v[#v + 1] = wheel.camber
    v[#v + 1] = wheel.slipAngle
    v[#v + 1] = wheel.slipRatio
    for _, point in ipairs({ wheel.contactPoint, wheel.contactNormal, wheel.position }) do
      v[#v + 1] = point.x
      v[#v + 1] = point.y
      v[#v + 1] = point.z
    end
  end
  local wingCount = #physics.wings
  for i = 0, WINGS - 1 do
    if i < wingCount then
      local wing = physics.wings[i]
      v[#v + 1] = wing.cl
      v[#v + 1] = wing.cd
      v[#v + 1] = wing.aoa
      v[#v + 1] = wing.angle
      v[#v + 1] = wing.yawAngle
      v[#v + 1] = wing.groundHeight
    else
      for _ = 1, 6 do v[#v + 1] = '' end
    end
  end
  for i = 1, #v do
    if type(v[i]) == 'number' then v[i] = string.format('%.10g', v[i]) end
  end
  lines[#lines + 1] = table.concat(v, ',') .. '\n'
  frames = frames + 1
end

local described = false

function script.update(dt)
  local sim = ac.getSim()
  if sim.isPaused or sim.isReplayActive or sim.isInMainMenu then return end
  local car = ac.getCar(0)
  local physics = ac.getCarPhysics(0)
  if car == nil or not car.physicsAvailable or physics == nil or not physics.isAvailable then return end
  if car.timestamp == lastTimestamp then return end
  lastTimestamp = car.timestamp
  if not described then
    describeCar(car)
    described = true
  end
  record(car, physics)
end

setInterval(flush, CHUNK_PERIOD_S)
ac.onRelease(flush)

function windowMain()
  ui.text(string.format('Logging to %s', sessionFolder))
  ui.text(string.format('%d frames, %d chunks written', frames, chunk))
end
