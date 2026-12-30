# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest
from models.core.data_delegate import NullDataDelegate
from models.session import SessionStatus

def test_null_delegate_read_defaults():
    delegate = NullDataDelegate()
    
    assert delegate.get_session() is None
    assert delegate.get_track_info() is None
    assert delegate.get_session_status() == SessionStatus.NO_SESSION
    assert delegate.get_pit_strategy() is None
    assert delegate.get_fuel_multiplier() == 1.0
    assert delegate.get_tire_multiplier() == 1.0
    assert delegate.has_last_lap_recommendation() is False
    assert delegate.has_fast_lap_recommendation() is False
    assert delegate.get_last_lap_recommendation() == []
    assert delegate.get_fast_lap_recommendation() == []
    assert delegate.get_available_voices() == {}
    assert delegate.get_current_voice_key() is None

def test_null_delegate_write_methods_raise():
    delegate = NullDataDelegate()
    
    with pytest.raises(RuntimeError, match="Cannot set fuel multiplier"):
        delegate.set_fuel_multiplier(1.1)
        
    with pytest.raises(RuntimeError, match="Cannot set tire multiplier"):
        delegate.set_tire_multiplier(1.1)
        
    with pytest.raises(RuntimeError, match="Cannot recalculate strategy"):
        delegate.recalculate_pit_strategy()
        
    with pytest.raises(RuntimeError, match="Cannot set voice"):
        delegate.set_voice("default")
        
    with pytest.raises(RuntimeError, match="Cannot switch mode"):
        delegate.switch_support_mode()

def test_null_delegate_speak_is_silent():
    delegate = NullDataDelegate()
    delegate.speak("Hello")
