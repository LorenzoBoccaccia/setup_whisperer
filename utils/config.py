# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import os
import tempfile
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

class Config:
    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file or os.path.join(
            tempfile.gettempdir(), 
            'race_engineer_config.json'
        )
        self._config = {}
        self.load()
    
    def load(self):
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                loaded = json.load(f)
                self._config.update(loaded)
            logger.info(f"Loaded config from {self.config_file}")
    
    def save(self):
        with open(self.config_file, 'w') as f:
            json.dump(self._config, f, indent=4)
        logger.info(f"Saved config to {self.config_file}")
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)
    
    def set(self, key: str, value: Any):
        self._config[key] = value
        self.save()
