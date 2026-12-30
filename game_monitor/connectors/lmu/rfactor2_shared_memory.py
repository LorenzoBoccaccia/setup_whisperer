# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Python mapping of rFactor 2 Shared Memory Tools.

Derived from rF2data.py in https://github.com/TonyWhitley/pyRfactor2SharedMemory
(Copyright (c) 2021 Tony Whitley — MIT License), which is auto-generated from
The Iron Wolf's rF2Data.cs in
https://github.com/TheIronWolfModding/rF2SharedMemoryMapPlugin (GPL-3.0).

The full MIT notice and upstream attribution are reproduced in
THIRD-PARTY-NOTICES.md at the repository root and must accompany any
redistribution of this file.

Modifications are part of Setup Whisperer and distributed under GPL-3.0-or-later
(see LICENSE).
"""
import ctypes
from enum import IntEnum

class rFactor2Constants:
    MAX_MAPPED_VEHICLES = 128
    MAX_MAPPED_IDS = 512
    MAX_RULES_INSTRUCTION_MSG_LEN = 96
    MAX_STATUS_MSG_LEN = 128
    MAX_HWCONTROL_NAME_LEN = 96

    MM_TELEMETRY_FILE_NAME = "$rFactor2SMMP_Telemetry$"
    MM_SCORING_FILE_NAME = "$rFactor2SMMP_Scoring$"
    MM_RULES_FILE_NAME = "$rFactor2SMMP_Rules$"
    MM_EXTENDED_FILE_NAME = "$rFactor2SMMP_Extended$"

class rF2GamePhase(IntEnum):
    Garage = 0
    WarmUp = 1
    GridWalk = 2
    Formation = 3
    Countdown = 4
    GreenFlag = 5
    FullCourseYellow = 6
    SessionStopped = 7
    SessionOver = 8
    PausedOrHeartbeat = 9

class rF2YellowFlagState(IntEnum):
    Invalid = -1
    NoFlag = 0
    Pending = 1
    PitClosed = 2
    PitLeadLap = 3
    PitOpen = 4
    LastLap = 5
    Resume = 6
    RaceHalt = 7

class rF2Control(IntEnum):
    Nobody = -1
    Player = 0
    AI = 1
    Remote = 2
    Replay = 3

class rF2Vec3(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('x', ctypes.c_double),
        ('y', ctypes.c_double),
        ('z', ctypes.c_double),
    ]

class rF2Wheel(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('mSuspensionDeflection', ctypes.c_double),
        ('mRideHeight', ctypes.c_double),
        ('mSuspForce', ctypes.c_double),
        ('mBrakeTemp', ctypes.c_double),
        ('mBrakePressure', ctypes.c_double),
        ('mRotation', ctypes.c_double),
        ('mLateralPatchVel', ctypes.c_double),
        ('mLongitudinalPatchVel', ctypes.c_double),
        ('mLateralGroundVel', ctypes.c_double),
        ('mLongitudinalGroundVel', ctypes.c_double),
        ('mCamber', ctypes.c_double),
        ('mLateralForce', ctypes.c_double),
        ('mLongitudinalForce', ctypes.c_double),
        ('mTireLoad', ctypes.c_double),
        ('mGripFract', ctypes.c_double),
        ('mPressure', ctypes.c_double),
        ('mTemperature', ctypes.c_double * 3),
        ('mWear', ctypes.c_double),
        ('mTerrainName', ctypes.c_ubyte * 16),
        ('mSurfaceType', ctypes.c_ubyte),
        ('mFlat', ctypes.c_ubyte),
        ('mDetached', ctypes.c_ubyte),
        ('mStaticUndeflectedRadius', ctypes.c_ubyte),
        ('mVerticalTireDeflection', ctypes.c_double),
        ('mWheelYLocation', ctypes.c_double),
        ('mToe', ctypes.c_double),
        ('mTireCarcassTemperature', ctypes.c_double),
        ('mTireInnerLayerTemperature', ctypes.c_double * 3),
        ('mExpansion', ctypes.c_ubyte * 24),
    ]

class rF2VehicleTelemetry(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('mID', ctypes.c_int),
        ('mDeltaTime', ctypes.c_double),
        ('mElapsedTime', ctypes.c_double),
        ('mLapNumber', ctypes.c_int),
        ('mLapStartET', ctypes.c_double),
        ('mVehicleName', ctypes.c_ubyte * 64),
        ('mTrackName', ctypes.c_ubyte * 64),
        ('mPos', rF2Vec3),
        ('mLocalVel', rF2Vec3),
        ('mLocalAccel', rF2Vec3),
        ('mOri', rF2Vec3 * 3),
        ('mLocalRot', rF2Vec3),
        ('mLocalRotAccel', rF2Vec3),
        ('mGear', ctypes.c_int),
        ('mEngineRPM', ctypes.c_double),
        ('mEngineWaterTemp', ctypes.c_double),
        ('mEngineOilTemp', ctypes.c_double),
        ('mClutchRPM', ctypes.c_double),
        ('mUnfilteredThrottle', ctypes.c_double),
        ('mUnfilteredBrake', ctypes.c_double),
        ('mUnfilteredSteering', ctypes.c_double),
        ('mUnfilteredClutch', ctypes.c_double),
        ('mFilteredThrottle', ctypes.c_double),
        ('mFilteredBrake', ctypes.c_double),
        ('mFilteredSteering', ctypes.c_double),
        ('mFilteredClutch', ctypes.c_double),
        ('mSteeringShaftTorque', ctypes.c_double),
        ('mFront3rdDeflection', ctypes.c_double),
        ('mRear3rdDeflection', ctypes.c_double),
        ('mFrontWingHeight', ctypes.c_double),
        ('mFrontRideHeight', ctypes.c_double),
        ('mRearRideHeight', ctypes.c_double),
        ('mDrag', ctypes.c_double),
        ('mFrontDownforce', ctypes.c_double),
        ('mRearDownforce', ctypes.c_double),
        ('mFuel', ctypes.c_double),
        ('mEngineMaxRPM', ctypes.c_double),
        ('mScheduledStops', ctypes.c_ubyte),
        ('mOverheating', ctypes.c_ubyte),
        ('mDetached', ctypes.c_ubyte),
        ('mHeadlights', ctypes.c_ubyte),
        ('mDentSeverity', ctypes.c_ubyte * 8),
        ('mLastImpactET', ctypes.c_double),
        ('mLastImpactMagnitude', ctypes.c_double),
        ('mLastImpactPos', rF2Vec3),
        ('mEngineTorque', ctypes.c_double),
        ('mCurrentSector', ctypes.c_int),
        ('mSpeedLimiter', ctypes.c_ubyte),
        ('mMaxGears', ctypes.c_ubyte),
        ('mFrontTireCompoundIndex', ctypes.c_ubyte),
        ('mRearTireCompoundIndex', ctypes.c_ubyte),
        ('mFuelCapacity', ctypes.c_double),
        ('mFrontFlapActivated', ctypes.c_ubyte),
        ('mRearFlapActivated', ctypes.c_ubyte),
        ('mRearFlapLegalStatus', ctypes.c_ubyte),
        ('mIgnitionStarter', ctypes.c_ubyte),
        ('mFrontTireCompoundName', ctypes.c_ubyte * 18),
        ('mRearTireCompoundName', ctypes.c_ubyte * 18),
        ('mSpeedLimiterAvailable', ctypes.c_ubyte),
        ('mAntiStallActivated', ctypes.c_ubyte),
        ('mUnused', ctypes.c_ubyte * 2),
        ('mVisualSteeringWheelRange', ctypes.c_float),
        ('mRearBrakeBias', ctypes.c_double),
        ('mTurboBoostPressure', ctypes.c_double),
        ('mPhysicsToGraphicsOffset', ctypes.c_float * 3),
        ('mPhysicalSteeringWheelRange', ctypes.c_float),
        ('mExpansion', ctypes.c_ubyte * 152),
        ('mWheels', rF2Wheel * 4),
    ]

class rF2ScoringInfo(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('mTrackName', ctypes.c_ubyte * 64),
        ('mSession', ctypes.c_int),
        ('mCurrentET', ctypes.c_double),
        ('mEndET', ctypes.c_double),
        ('mMaxLaps', ctypes.c_int),
        ('mLapDist', ctypes.c_double),
        ('pointer1', ctypes.c_ubyte * 8),
        ('mNumVehicles', ctypes.c_int),
        ('mGamePhase', ctypes.c_ubyte),
        # signed char in the LMU header: -1 means Invalid
        ('mYellowFlagState', ctypes.c_byte),
        ('mSectorFlag', ctypes.c_ubyte * 3),
        ('mStartLight', ctypes.c_ubyte),
        ('mNumRedLights', ctypes.c_ubyte),
        ('mInRealtime', ctypes.c_ubyte),
        ('mPlayerName', ctypes.c_ubyte * 32),
        ('mPlrFileName', ctypes.c_ubyte * 64),
        ('mDarkCloud', ctypes.c_double),
        ('mRaining', ctypes.c_double),
        ('mAmbientTemp', ctypes.c_double),
        ('mTrackTemp', ctypes.c_double),
        ('mWind', rF2Vec3),
        ('mMinPathWetness', ctypes.c_double),
        ('mMaxPathWetness', ctypes.c_double),
        ('mGameMode', ctypes.c_ubyte),
        ('mIsPasswordProtected', ctypes.c_ubyte),
        ('mServerPort', ctypes.c_short),
        ('mServerPublicIP', ctypes.c_int),
        ('mMaxPlayers', ctypes.c_int),
        ('mServerName', ctypes.c_ubyte * 32),
        ('mStartET', ctypes.c_float),
        ('mAvgPathWetness', ctypes.c_double),
        ('mExpansion', ctypes.c_ubyte * 200),
        ('pointer2', ctypes.c_ubyte * 8),
    ]

class rF2VehicleScoring(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('mID', ctypes.c_int),
        ('mDriverName', ctypes.c_ubyte * 32),
        ('mVehicleName', ctypes.c_ubyte * 64),
        ('mTotalLaps', ctypes.c_short),
        # signed char in the LMU header: mSector -1 = invalid, mFinishStatus -1 = dnf
        ('mSector', ctypes.c_byte),
        ('mFinishStatus', ctypes.c_byte),
        ('mLapDist', ctypes.c_double),
        ('mPathLateral', ctypes.c_double),
        ('mTrackEdge', ctypes.c_double),
        ('mBestSector1', ctypes.c_double),
        ('mBestSector2', ctypes.c_double),
        ('mBestLapTime', ctypes.c_double),
        ('mLastSector1', ctypes.c_double),
        ('mLastSector2', ctypes.c_double),
        ('mLastLapTime', ctypes.c_double),
        ('mCurSector1', ctypes.c_double),
        ('mCurSector2', ctypes.c_double),
        ('mNumPitstops', ctypes.c_short),
        ('mNumPenalties', ctypes.c_short),
        ('mIsPlayer', ctypes.c_ubyte),
        # signed char in the LMU header: -1 means Nobody
        ('mControl', ctypes.c_byte),
        ('mInPits', ctypes.c_ubyte),
        ('mPlace', ctypes.c_ubyte),
        ('mVehicleClass', ctypes.c_ubyte * 32),
        ('mTimeBehindNext', ctypes.c_double),
        ('mLapsBehindNext', ctypes.c_int),
        ('mTimeBehindLeader', ctypes.c_double),
        ('mLapsBehindLeader', ctypes.c_int),
        ('mLapStartET', ctypes.c_double),
        ('mPos', rF2Vec3),
        ('mLocalVel', rF2Vec3),
        ('mLocalAccel', rF2Vec3),
        ('mOri', rF2Vec3 * 3),
        ('mLocalRot', rF2Vec3),
        ('mLocalRotAccel', rF2Vec3),
        ('mHeadlights', ctypes.c_ubyte),
        ('mPitState', ctypes.c_ubyte),
        ('mServerScored', ctypes.c_ubyte),
        ('mIndividualPhase', ctypes.c_ubyte),
        ('mQualification', ctypes.c_int),
        ('mTimeIntoLap', ctypes.c_double),
        ('mEstimatedLapTime', ctypes.c_double),
        ('mPitGroup', ctypes.c_ubyte * 24),
        ('mFlag', ctypes.c_ubyte),
        ('mUnderYellow', ctypes.c_ubyte),
        ('mCountLapFlag', ctypes.c_ubyte),
        ('mInGarageStall', ctypes.c_ubyte),
        ('mUpgradePack', ctypes.c_ubyte * 16),
        ('mPitLapDist', ctypes.c_float),
        ('mBestLapSector1', ctypes.c_float),
        ('mBestLapSector2', ctypes.c_float),
        ('mExpansion', ctypes.c_ubyte * 48),
    ]

class rF2Telemetry(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('mVersionUpdateBegin', ctypes.c_int),
        ('mVersionUpdateEnd', ctypes.c_int),
        ('mBytesUpdatedHint', ctypes.c_int),
        ('mNumVehicles', ctypes.c_int),
        ('mVehicles', rF2VehicleTelemetry * rFactor2Constants.MAX_MAPPED_VEHICLES),
    ]

class rF2Scoring(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ('mVersionUpdateBegin', ctypes.c_int),
        ('mVersionUpdateEnd', ctypes.c_int),
        ('mBytesUpdatedHint', ctypes.c_int),
        ('mScoringInfo', rF2ScoringInfo),
        ('mVehicles', rF2VehicleScoring * rFactor2Constants.MAX_MAPPED_VEHICLES),
    ]
