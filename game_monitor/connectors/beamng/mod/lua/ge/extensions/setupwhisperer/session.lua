-- Copyright (C) 2026 Lorenzo Boccaccia
-- SPDX-License-Identifier: GPL-3.0-or-later
--
-- With an additional permission under GPLv3 section 7 for combination with
-- BeamNG.drive -- see LICENSE-EXCEPTION.md in the mod directory.

-- Setup Whisperer BeamNG session exporter (Game Engine VM).
--
-- Listens to gameplay/race/race hooks (hotlapping, missions/fileRace, race
-- editor test runs), measures the track path, and publishes JSON datagrams:
--   session, geom, frame, lap, event, setup.
-- Send "hello" to listenPort to force an immediate session + geom + setup resend.

local M = {}
local logTag = 'setupwhisperer'

local PROTOCOL_VERSION = 1

-- Overridable from <userfolder>/settings/setupwhisperer_telemetry.json
local cfg = {
  ip = '127.0.0.1',
  port = 4570,       -- we send here
  listenPort = 4571, -- we receive "hello" here
  frameHz = 30,
  sessionHz = 1,
  geomChunk = 150,   -- centreline points per geom datagram
}

local sock
local nextFrameAt, nextSessionAt = 0, 0

local race            -- the gameplay/race/race object we are following
local track           -- our measured model of race.path (see buildTrack)
local sessionId = 0
local mode = 'freeroam'

-- Per-vehicle bookkeeping. Keyed by BeamNG vehicle id.
local hintIdx = {}    -- last polyline segment index, to keep projection O(window)
local lapsSeen = {}   -- how many completed laps we have already published
local lapDirty = {}   -- lap touched a track-limit / skip flag before it closed
local dirtyLap = {}   -- which lap number lapDirty refers to, so it cannot outlive it
local offRoadFrames = {}

-- A paused game keeps both streams flowing with `racing` still true; the only
-- tell is race.time stopping while the wall clock advances.
local pausedSince, lastRaceTime

-- Stable layout identity from checkpoint positions (hotlapping routes have no
-- name, all reporting trackName "Path"). Rounded to the metre; direction folded in.
local function layoutKey(track)
  if not track or not track.checkpoints then return nil end
  -- Arithmetic, not bitwise: BeamNG runs LuaJIT, which has no `~` operator.
  local hash = 2166136261
  local function mix(n)
    hash = (hash * 31 + (n % 4294967296)) % 4294967296
  end
  for _, cp in ipairs(track.checkpoints) do
    -- checkpoints store pos as {x, y, z}, not a vec3
    local p = cp.pos or cp
    mix(math.floor((p[1] or 0) + 0.5))
    mix(math.floor((p[2] or 0) + 0.5))
    mix(math.floor((p[3] or 0) + 0.5))
  end
  mix(track.closed and 1 or 0)
  mix(track.reversed and 1 or 0)
  return string.format('%08x', hash)
end

local function isPaused(raceTime)
  local now = Engine.Platform.getSystemTimeMS()
  if raceTime ~= lastRaceTime then
    lastRaceTime, pausedSince = raceTime, nil
    return false
  end
  -- A race whose clock has not started is not paused: race.time sits at 0
  -- through the countdown and opening moments of lap 0.
  if not raceTime or raceTime <= 0 then
    pausedSince = nil
    return false
  end
  pausedSince = pausedSince or now
  -- One stalled sample is a duplicate frame; >100 ms is a pause.
  return (now - pausedSince) > 100
end

local function now()
  return Engine.Platform.getSystemTimeMS() / 1000
end

--------------------------------------------------------------------------------
-- socket
--------------------------------------------------------------------------------

local function openSocket()
  if sock then return true end
  local userCfg = jsonReadFile('settings/setupwhisperer_telemetry.json')
  if type(userCfg) == 'table' then
    for k, v in pairs(userCfg) do
      if cfg[k] ~= nil then cfg[k] = v end
    end
  end
  sock = socket.udp()
  if not sock then
    log('E', logTag, 'unable to create UDP socket')
    return false
  end
  -- Binding is only needed for the "hello" handshake; failure must not kill the outgoing stream.
  if sock:setsockname('*', cfg.listenPort) == nil then
    log('W', logTag, 'could not bind listen port ' .. tostring(cfg.listenPort) .. ', handshake disabled')
  end
  sock:settimeout(0)
  log('I', logTag, string.format('publishing to %s:%d, listening on %d', cfg.ip, cfg.port, cfg.listenPort))
  return true
end

local function send(tbl)
  if not sock then return end
  tbl.v = PROTOCOL_VERSION
  tbl.sid = sessionId
  tbl.t = now()
  sock:sendto(jsonEncode(tbl), cfg.ip, cfg.port)
end

--------------------------------------------------------------------------------
-- track measurement
--------------------------------------------------------------------------------

-- Pathnodes in driving order from the start segment, without a navgraph lookup.
local function orderedPathnodes(path)
  local out = {}
  local startNode = path.pathnodes.objects[path.startNode]
  if startNode and not startNode.missing then
    table.insert(out, startNode)
  end
  local startSeg = path.config.startSegments and path.config.startSegments[1]
  local seg = startSeg and path.config.graph[startSeg]
  local guard = 0
  while seg and guard < 4096 do
    guard = guard + 1
    local pn = path.pathnodes.objects[seg.targetNode]
    if pn and not pn.missing then table.insert(out, pn) end
    if seg.lastInLap then break end
    local nxt = seg.successors and seg.successors[1]
    seg = nxt and path.config.graph[nxt] or nil
  end
  return out
end

-- Nearest point on the polyline as distance along it. `hint` narrows the search
-- window at 30 Hz; a miss (teleport, reset, respawn) falls back to a full scan.
local MAX_WINDOW_OFFSET = 40 -- m from the centreline before we distrust the hint
local function projectS(pts, pos, hint)
  local n = #pts
  if n < 2 then return 0, 1, 0 end

  local function scan(from, to)
    local best, bestIdx = math.huge, from
    for i = from, to do
      local d = pos:squaredDistanceToLineSegment(pts[i].pos, pts[i + 1].pos)
      if d < best then best, bestIdx = d, i end
    end
    return best, bestIdx
  end

  local best, bestIdx
  if hint then
    best, bestIdx = scan(math.max(1, hint - 4), math.min(n - 1, hint + 12))
  end
  if not best or best > MAX_WINDOW_OFFSET * MAX_WINDOW_OFFSET then
    best, bestIdx = scan(1, n - 1)
  end

  local a, b = pts[bestIdx], pts[bestIdx + 1]
  local xnorm = clamp(pos:xnormOnLine(a.pos, b.pos), 0, 1)
  return a.s + (b.s - a.s) * xnorm, bestIdx, math.sqrt(best)
end

-- Measures race.path into our track model. `aiDetailedPath` (the navgraph route
-- BeamNG tracks progress on) is deep-copied: path.lua reuses one module-level
-- route instance and clears it on the next setupPathMulti.
local function buildTrack(r)
  local path = r.path
  if not path then return nil end

  local positions, source = {}, nil
  local detailed = r.aiDetailedPath
  if detailed and #detailed >= 2 then
    source = 'navgraph'
    for _, e in ipairs(detailed) do table.insert(positions, vec3(e.pos)) end
  else
    -- No navgraph under the path (branching route, off-road checkpoints, no AI
    -- roads): fall back to straight lines between pathnodes.
    source = 'pathnodes'
    for _, pn in ipairs(orderedPathnodes(path)) do table.insert(positions, vec3(pn.pos)) end
  end
  if #positions < 2 then
    log('W', logTag, 'path has fewer than 2 usable points, no track model')
    return nil
  end

  -- Close the loop explicitly: getAiPath can end one navgraph node short of the
  -- start, which would saturate lap distance before the line.
  local closingGap = 0
  if path.config.closed then
    closingGap = positions[#positions]:distance(positions[1])
    if closingGap > 0.5 then
      table.insert(positions, vec3(positions[1]))
      if closingGap > 50 then
        log('W', logTag, string.format('closing gap of %.1f m on a closed path; track length may be off', closingGap))
      end
    end
  end

  local pts, cum = {}, 0
  for i, p in ipairs(positions) do
    if i > 1 then cum = cum + positions[i - 1]:distance(p) end
    pts[i] = {pos = p, s = cum}
  end

  local checkpoints = {}
  local hint = 1
  for i, pn in ipairs(orderedPathnodes(path)) do
    local s, idx = projectS(pts, pn.pos, i > 1 and hint or nil)
    hint = idx
    table.insert(checkpoints, {
      id = pn.id,
      name = pn.name,
      s = s,
      radius = pn.radius,
      visible = pn.visible and true or false,
      pos = {pn.pos.x, pn.pos.y, pn.pos.z},
    })
  end

  return {
    source = source,
    points = pts,
    length = cum,
    closed = path.config.closed and true or false,
    closingGap = closingGap,
    reversed = path.isReversed and true or false,
    name = path.name,
    checkpoints = checkpoints,
  }
end

--------------------------------------------------------------------------------
-- session / geometry packets
--------------------------------------------------------------------------------

-- core_hotlapping is loaded in plain freeroam too; "hotlap" means a race no
-- mission or scenario claims.
local function detectMode()
  if gameplay_missions_missionManager and gameplay_missions_missionManager.getForegroundMissionId() then
    return 'mission'
  end
  if scenario_scenarios and scenario_scenarios.getScenario and scenario_scenarios.getScenario() then
    return 'scenario'
  end
  if race and race.started then return 'hotlap' end
  return 'freeroam'
end

-- Tyre compound comes from the fitted part name (e.g. tire_F_225_40_18_race),
-- read separately for front and rear since they are fitted independently.
local COMPOUND_UNKNOWN = 'unknown'

-- Trailing part-name tokens that are cosmetic (sidewall art, whitewall), not compound.
local COSMETIC_TOKENS = {alt = true, altb = true, ww = true, thinww = true}

local function compoundFromPartName(part)
  if type(part) ~= 'string' or part == '' then return nil end
  local trailing = part:match('([%a_]+)$')
  if not trailing then return nil end
  local kept = {}
  for token in trailing:gmatch('[%a]+') do
    if not COSMETIC_TOKENS[token:lower()] then
      kept[#kept + 1] = token:lower()
    end
  end
  if #kept == 0 then return nil end
  return table.concat(kept, '_')
end

local function tyreCompounds(vehId)
  local front, rear = COMPOUND_UNKNOWN, COMPOUND_UNKNOWN
  if not (core_vehicle_manager and core_vehicle_manager.getVehicleData) then
    return front, rear
  end
  local ok, data = pcall(core_vehicle_manager.getVehicleData, vehId)
  local parts = ok and data and data.config and data.config.parts
  if type(parts) ~= 'table' then return front, rear end

  for slot, part in pairs(parts) do
    -- A tyre part encodes its size (contains a digit); this excludes parts like tirePressureControl.
    if type(slot) == 'string' and slot:lower():find('tire') and part:find('%d') then
      local compound = compoundFromPartName(part)
      if compound then
        -- The slot says which axle; a car with one tyre slot uses it for both.
        local axle = slot:upper()
        if axle:find('_F') then
          front = compound
        elseif axle:find('_R') then
          rear = compound
        else
          front, rear = compound, compound
        end
      end
    end
  end
  return front, rear
end

--------------------------------------------------------------------------------
-- setup
--------------------------------------------------------------------------------

-- Tuning menu values as the driver sees them (minDis..maxDis), linearly mapped
-- from the raw jbeam value so logged setups compare with what was set.
local function displayValue(vv, raw)
  local span = vv.max - vv.min
  if span == 0 then return raw end
  return vv.minDis + (raw - vv.min) * (vv.maxDis - vv.minDis) / span
end

local function tuningVariables(vehId)
  if not (core_vehicle_manager and core_vehicle_manager.getVehicleData) then return nil end
  local ok, data = pcall(core_vehicle_manager.getVehicleData, vehId)
  local vars = ok and data and data.vdata and data.vdata.variables
  if type(vars) ~= 'table' then return nil end
  local out = {}
  for _, vv in pairs(vars) do
    if vv.name and type(vv.val) == 'number' and type(vv.min) == 'number' then
      table.insert(out, {
        name = vv.name,
        title = vv.title,
        category = vv.category,
        subCategory = vv.subCategory,
        unit = vv.unit,
        val = displayValue(vv, vv.val),
        default = displayValue(vv, vv.default),
        min = vv.minDis,
        max = vv.maxDis,
      })
    end
  end
  -- Stable wire order so diffs reflect value changes, not pairs() ordering.
  table.sort(out, function(a, b) return a.name < b.name end)
  return out
end

-- Last published setup signature per vehicle.
local publishedSetup = {}

local function setupSignature(vars)
  local hash = 2166136261
  local function mix(n)
    hash = (hash * 31 + (n % 4294967296)) % 4294967296
  end
  for _, vv in ipairs(vars) do
    for i = 1, #vv.name do mix(string.byte(vv.name, i)) end
    -- Rounded to a thousandth of a display unit to ignore float noise.
    mix(math.floor(vv.val * 1000 + 0.5))
  end
  return hash
end

-- BeamNG fires no hook for a setup edit, so the values themselves are the signal.
local function publishSetup(force)
  local vehId = be:getPlayerVehicleID(0)
  if not vehId or vehId < 0 then return end
  local vars = tuningVariables(vehId)
  if not vars then return end
  local hash = setupSignature(vars)
  if not force and publishedSetup[vehId] == hash then return end
  publishedSetup[vehId] = hash
  send({type = 'setup', veh = vehId, variables = vars})
end

local function vehicleRoster()
  local out = {}
  local playerId = be:getPlayerVehicleID(0)
  local ids = race and race.vehIds or {}
  for _, id in ipairs(ids) do
    local entry = {id = id, isPlayer = (id == playerId)}
    entry.tyreFront, entry.tyreRear = tyreCompounds(id)
    local veh = getObjectByID(id)
    if veh then
      entry.jbeam = veh:getJBeamFilename()
      entry.name = veh.name
    end
    -- getVehicleDetails can throw if model info failed to load; jbeam name is the floor.
    if core_vehicles and core_vehicles.getVehicleDetails then
      local ok, details = pcall(core_vehicles.getVehicleDetails, id)
      if ok and type(details) == 'table' then
        entry.jbeam = (details.current and details.current.key) or entry.jbeam
        entry.model = details.model and details.model.Name or nil
        entry.config = details.configs and details.configs.Name or nil
        entry.power = details.configs and details.configs.Power or nil
        entry.weight = details.configs and details.configs.Weight or nil
      end
    end
    local st = race and race.states[id]
    entry.isAi = st and st.isAiVeh and true or false
    table.insert(out, entry)
  end
  return out
end

local function sendSession()
  local env
  if core_environment and core_environment.getState then
    local ok, state = pcall(core_environment.getState)
    if ok then env = state end
  end

  local pkt = {
    type = 'session',
    sim = 'BeamNG.drive',
    gameVersion = beamng_versionb,
    level = getCurrentLevelIdentifier(),
    mode = mode,
    missionId = gameplay_missions_missionManager and gameplay_missions_missionManager.getForegroundMissionId() or nil,
    playerVehId = be:getPlayerVehicleID(0),
    racing = (race and race.started) and true or false,
    checkpointCount = 0,
    vehicles = vehicleRoster(),
    env = env,
  }
  -- Assigned separately so a legitimate `false` closed value is not lost to `or nil`.
  if track then
    pkt.trackName = track.name
    pkt.layoutKey = layoutKey(track)
    pkt.trackLengthM = track.length
    pkt.lengthSource = track.source
    pkt.closed = track.closed
    pkt.reversed = track.reversed
    pkt.closingGap = track.closingGap
    pkt.checkpointCount = #track.checkpoints
    pkt.checkpoints = track.checkpoints
  end
  if race then
    pkt.lapCount = race.lapCount
    pkt.raceTime = race.time
    pkt.paused = isPaused(race.time)
  end
  send(pkt)
end

local function sendGeometry()
  if not track then return end
  local pts = track.points
  local total = math.ceil(#pts / cfg.geomChunk)
  for chunk = 1, total do
    local i0 = (chunk - 1) * cfg.geomChunk + 1
    local i1 = math.min(#pts, i0 + cfg.geomChunk - 1)
    local slice = {}
    for i = i0, i1 do
      local p = pts[i]
      table.insert(slice, {p.pos.x, p.pos.y, p.pos.z, p.s})
    end
    send({type = 'geom', chunk = chunk, chunks = total, i0 = i0, pts = slice})
  end
end

--------------------------------------------------------------------------------
-- race tracking
--------------------------------------------------------------------------------

local function resetVehicleState()
  table.clear(hintIdx)
  table.clear(lapsSeen)
  table.clear(lapDirty)
  table.clear(offRoadFrames)
end

local function attach(r, reason)
  race = r
  track = buildTrack(r)
  sessionId = sessionId + 1
  mode = detectMode()
  resetVehicleState()
  send({
    type = 'event',
    event = reason,
    trackLengthM = track and track.length or nil,
    lengthSource = track and track.source or nil,
  })
  sendSession()
  sendGeometry()
  log('I', logTag, string.format('attached to race (%s): %s, %.1f m via %s',
    reason, tostring(track and track.name), track and track.length or -1, tostring(track and track.source)))
end

local function detach(reason)
  if not race then return end
  send({type = 'event', event = reason})
  race, track = nil, nil
  resetVehicleState()
end

-- Lap start time inside race.time, so per-frame lap time needs no extra state.
local function lapStartTime(st)
  if #st.currentTimes > 0 then return st.currentTimes[1].beginTime end
  if #st.historicTimes > 0 then return st.historicTimes[#st.historicTimes].endTime end
  return st.startTime or 0
end

local function publishFrames()
  local playerId = be:getPlayerVehicleID(0)
  local frames = {}
  for id, st in pairs(race.states) do
    local veh = getObjectByID(id)
    if veh and st.active ~= false then
      local pos = veh:getPosition()
      local vel = veh:getVelocity()
      local s, idx, off = projectS(track.points, pos, hintIdx[id])
      hintIdx[id] = idx

      -- Clear on the lap NUMBER changing: an invalidated lap may never be
      -- emitted, so clearing on emit would leak the flag into later laps.
      if dirtyLap[id] ~= st.currentLap then
        dirtyLap[id] = st.currentLap
        lapDirty[id] = false
        offRoadFrames[id] = 0
      end

      if not st.isOnRoad then
        offRoadFrames[id] = (offRoadFrames[id] or 0) + 1
      end
      if st.invalidLap or st.skippedLap then lapDirty[id] = true end

      table.insert(frames, {
        id = id,
        player = (id == playerId),
        lap = st.currentLap,
        s = s,
        prog = track.length > 0 and (s / track.length) or 0,
        off = off,
        onRoad = st.isOnRoad and true or false,
        place = st.placement,
        lapT = race.time - lapStartTime(st),
        invalid = (st.invalidLap or lapDirty[id]) and true or false,
        complete = st.complete and true or false,
        pos = {pos.x, pos.y, pos.z},
        vel = {vel.x, vel.y, vel.z},
      })
    end
  end
  if #frames > 0 then
    send({type = 'frame', raceTime = race.time, paused = isPaused(race.time), frames = frames})
  end
end

-- Lap completion has no hook of its own; watch historicTimes grow (also carries
-- per-checkpoint splits).
local function publishLaps()
  for id, st in pairs(race.states) do
    local seen = lapsSeen[id] or 0
    local total = #st.historicTimes
    if total > seen then
      for i = seen + 1, total do
        local info = st.historicTimes[i]
        local splits = {}
        for _, seg in ipairs(info.segmentTimes or {}) do
          table.insert(splits, seg.duration)
        end
        send({
          type = 'lap',
          veh = id,
          player = (id == be:getPlayerVehicleID(0)),
          lap = info.lap,
          lapTime = info.lapTime,
          beginTime = info.beginTime,
          endTime = info.endTime,
          splits = splits,
          invalid = lapDirty[id] and true or false,
          offRoadFrames = offRoadFrames[id] or 0,
          trackLengthM = track.length,
        })
      end
      lapsSeen[id] = total
      lapDirty[id] = false
      offRoadFrames[id] = 0
      hintIdx[id] = 1 -- restart the projection window at the start line
    end
  end
end

local function pollHandshake()
  if not sock then return end
  for _ = 1, 8 do
    local data = sock:receivefrom(512)
    if not data then return end
    if string.find(data, 'hello', 1, true) then
      sendSession()
      sendGeometry()
      publishSetup(true)
    end
  end
end

--------------------------------------------------------------------------------
-- extension hooks
--------------------------------------------------------------------------------

local function onExtensionLoaded()
  if not openSocket() then return false end
  nextFrameAt, nextSessionAt = 0, 0
end

local function onExtensionUnloaded()
  detach('unloaded')
  if sock then
    sock:close()
    sock = nil
  end
end

local function onUpdate(dtReal, dtSim)
  if not sock then return end
  pollHandshake()

  local t = now()
  if race and track and race.started then
    if t >= nextFrameAt then
      nextFrameAt = t + 1 / math.max(1, cfg.frameHz)
      publishFrames()
      publishLaps()
    end
  end
  if t >= nextSessionAt then
    nextSessionAt = t + 1 / math.max(0.1, cfg.sessionHz)
    mode = detectMode()
    sendSession()
    publishSetup(false)
  end
end

-- gameplay/race/race fires these for every race, whatever started it.
local function onRaceStarted(data)
  if data and data.race then attach(data.race, 'raceStarted') end
end

local function onRaceComplete(data)
  if race then
    -- The final lap lands in historicTimes in this same pass; drain before detaching.
    if track then publishLaps() end
    send({type = 'event', event = 'raceComplete', raceTime = data and data.time or race.time})
  end
  detach('raceEnded')
end

local function onRaceAborted(data)
  detach('raceAborted')
end

local function onRacePathnodeReached(data)
  if not race or not track then return end
  local pn = data and data.pathnode
  send({
    type = 'event',
    event = 'checkpoint',
    pathnodeId = pn and pn.id or nil,
    pathnodeName = pn and pn.name or nil,
    raceTime = data and data.time or race.time,
  })
end

local function onClientStartMission(levelPath)
  detach('levelLoaded')
  sessionId = sessionId + 1
  send({type = 'event', event = 'levelLoaded', level = getCurrentLevelIdentifier()})
end

local function onClientEndMission()
  detach('levelUnloaded')
end

M.onExtensionLoaded = onExtensionLoaded
M.onExtensionUnloaded = onExtensionUnloaded
M.onUpdate = onUpdate
M.onRaceStarted = onRaceStarted
M.onRaceComplete = onRaceComplete
M.onRaceAborted = onRaceAborted
M.onRacePathnodeReached = onRacePathnodeReached
M.onClientStartMission = onClientStartMission
M.onClientEndMission = onClientEndMission

-- Exposed for the console and the offline harness in check_session_lua.py.
M._internal = {
  projectS = projectS,
  buildTrack = buildTrack,
  orderedPathnodes = orderedPathnodes,
  displayValue = displayValue,
  getTrack = function() return track end,
  setConfig = function(t) for k, v in pairs(t) do cfg[k] = v end end,
}

-- exposed for the console: dump the current measurement
M.debugTrack = function()
  if not track then
    log('I', logTag, 'no track model')
    return
  end
  log('I', logTag, string.format('%s: %.1f m, %d points, %d checkpoints, source=%s, closed=%s',
    tostring(track.name), track.length, #track.points, #track.checkpoints,
    track.source, tostring(track.closed)))
end

return M
