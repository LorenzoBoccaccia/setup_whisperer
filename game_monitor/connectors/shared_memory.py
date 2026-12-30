# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Probing for Windows named shared-memory regions published by the sims."""

import ctypes
import logging
import mmap
from typing import Generic, Optional, TypeVar

logger = logging.getLogger(__name__)

_FILE_MAP_READ = 0x0004

Layout = TypeVar("Layout", bound=ctypes.Structure)


def named_mapping_exists(name: str) -> Optional[bool]:
    """Whether a named shared-memory mapping already exists.

    mmap on Windows creates the region if absent, so OpenFileMapping probes for
    an existing one first. Returns True/False on Windows, None elsewhere.
    """
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    open_file_mapping = windll.kernel32.OpenFileMappingW
    open_file_mapping.restype = ctypes.c_void_p
    open_file_mapping.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p)
    handle = open_file_mapping(_FILE_MAP_READ, False, name)
    if not handle:
        return False
    windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
    return True


class PublishedPage(Generic[Layout]):
    """A named page another program publishes, attached once it exists (retried each read)."""

    def __init__(self, name: str, layout: type[Layout]) -> None:
        self._name = name
        self._layout = layout
        self._map: Optional[mmap.mmap] = None

    def read(self) -> Optional[Layout]:
        """A copy of the page, or None while nobody publishes it."""
        if self._map is None and named_mapping_exists(self._name) is False:
            return None
        if self._map is None:
            self._map = mmap.mmap(-1, ctypes.sizeof(self._layout), self._name)
            logger.info("Shared memory page %s detected", self._name)
        return self._layout.from_buffer_copy(self._map)

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
