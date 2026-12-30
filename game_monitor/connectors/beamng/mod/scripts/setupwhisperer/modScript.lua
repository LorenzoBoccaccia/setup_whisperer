-- Copyright (C) 2026 Lorenzo Boccaccia
-- SPDX-License-Identifier: GPL-3.0-or-later
--
-- With an additional permission under GPLv3 section 7 for combination with
-- BeamNG.drive -- see LICENSE-EXCEPTION.md in the mod directory.

-- Auto-executed at mod load in the Game Engine VM. "manual" unload mode keeps
-- the extension alive across level loads and Ctrl+L Lua reloads.
setExtensionUnloadMode('setupwhisperer_session', 'manual')
extensions.load('setupwhisperer_session')
