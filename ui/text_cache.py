# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

from typing import Tuple, Dict
import pygame

class TextCache:
    def __init__(self) -> None:
        self._cache: Dict[Tuple[int, str, Tuple[int, int, int], bool], Tuple[pygame.Surface, Tuple[int, int]]] = {}

    def get(self, font: pygame.font.Font, text: str, color: Tuple[int, int, int], antialias: bool = True) -> Tuple[pygame.Surface, Tuple[int, int]]:
        # Ensure color is a tuple for consistent hashing
        if not isinstance(color, tuple):
             try:
                 color = tuple(color) # type: ignore
             except Exception:
                 raise TypeError(f"Color must be convertible to tuple, got {type(color)}")

        key = (id(font), text, color, antialias)
        result = self._cache.get(key)
        
        if result is None:
            # pygame exceptions bubble up.
            surf = font.render(text, antialias, color)
            size = surf.get_size()
            result = (surf, size)
            self._cache[key] = result
            
        return result
    
    def clear(self) -> None:
        self._cache.clear()
