# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Per-pixel-alpha presentation for the overlay window on Windows via ``UpdateLayeredWindow``.

The surface's alpha channel drives transparency: background fills are
semi-transparent, traces and text opaque. Windows-only; import only when ``os.name == "nt"``.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

import numpy as np
import pygame

# UpdateLayeredWindow flags / blend constants.
_ULW_ALPHA = 0x00000002
_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_BI_RGB = 0
_DIB_RGB_COLORS = 0

# SDL's native 32-bit alpha format is ARGB8888, which on little-endian machines
# lays the channels out in memory as B, G, R, A -- exactly the order the DIB
# expects. A surface in that format therefore needs premultiplying but no
# channel swizzle, so its buffer copies into the DIB verbatim.
_BGRA_MASKS = (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class LayeredWindowCompositor:
    """Presents pygame surfaces to a Win32 window with per-pixel alpha.

    Owns the GDI resources (a memory DC and a 32-bit top-down DIB section)
    needed by ``UpdateLayeredWindow`` and rebuilds them only when the surface
    size changes. The caller is responsible for setting ``WS_EX_LAYERED`` on the
    window before the first :meth:`present`.
    """

    def __init__(self, hwnd: int) -> None:
        if not hwnd:
            raise ValueError("LayeredWindowCompositor requires a valid window handle")
        self._hwnd = hwnd
        self._gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._configure_prototypes()

        self._memdc = self._gdi32.CreateCompatibleDC(None)
        if not self._memdc:
            raise ctypes.WinError(ctypes.get_last_error())
        self._default_bmp = None  # original bitmap, restored before teardown
        self._dib = None          # current DIB section
        self._bits = None         # pointer to the DIB pixel buffer
        self._dib_view = None     # uint8 view over the DIB pixel buffer
        self._scratch = None      # uint16 per-channel products, one row per pixel
        self._size = (0, 0)

    def _configure_prototypes(self) -> None:
        gdi32, user32 = self._gdi32, self._user32
        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(_BITMAPINFO),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL
        user32.UpdateLayeredWindow.argtypes = [
            wintypes.HWND,
            wintypes.HDC,
            ctypes.POINTER(_POINT),
            ctypes.POINTER(_SIZE),
            wintypes.HDC,
            ctypes.POINTER(_POINT),
            wintypes.COLORREF,
            ctypes.POINTER(_BLENDFUNCTION),
            wintypes.DWORD,
        ]
        user32.UpdateLayeredWindow.restype = wintypes.BOOL

    def _ensure_dib(self, width: int, height: int) -> None:
        """(Re)create the DIB section when the target size changes."""
        if self._size == (width, height) and self._dib is not None:
            return

        info = _BITMAPINFO()
        header = info.bmiHeader
        header.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        header.biWidth = width
        header.biHeight = -height  # negative => top-down rows
        header.biPlanes = 1
        header.biBitCount = 32
        header.biCompression = _BI_RGB

        bits = ctypes.c_void_p()
        dib = self._gdi32.CreateDIBSection(
            self._memdc, ctypes.byref(info), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        )
        if not dib:
            raise ctypes.WinError(ctypes.get_last_error())

        previous = self._gdi32.SelectObject(self._memdc, dib)
        if self._default_bmp is None:
            self._default_bmp = previous  # keep the DC's original bitmap for teardown
        self._dib_view = None  # drop before the memory it views goes away
        if self._dib is not None:
            self._gdi32.DeleteObject(self._dib)  # previous == old DIB now deselected

        self._dib = dib
        self._bits = bits
        self._dib_view = np.frombuffer(
            (ctypes.c_uint8 * (width * height * 4)).from_address(bits.value), np.uint8
        )
        self._scratch = np.empty((width * height, 4), np.uint16)
        self._size = (width, height)

    @staticmethod
    def premultiply_into(surface: pygame.Surface, out: np.ndarray, scratch: np.ndarray) -> None:
        """Write ``surface``'s pixels into ``out`` as premultiplied BGRA for ``UpdateLayeredWindow``.

        Works in ``scratch`` so presenting a frame allocates no pixel buffer.
        """
        masks = surface.get_masks()
        if surface.get_bytesize() != 4 or masks != _BGRA_MASKS:
            raise ValueError(
                f"Layered present needs a 32-bit BGRA surface, got "
                f"{surface.get_bytesize() * 8}-bit with masks "
                f"{tuple(hex(m) for m in masks)}"
            )
        width = surface.get_width()
        if surface.get_pitch() != width * 4:
            raise ValueError(
                f"Layered present needs unpadded rows, got pitch "
                f"{surface.get_pitch()} for width {width}"
            )
        pixels = np.frombuffer(surface.get_buffer(), np.uint8).reshape(-1, 4)
        np.multiply(pixels, pixels[:, 3:], out=scratch, dtype=np.uint16)
        np.add(scratch, 127, out=scratch)
        np.floor_divide(scratch, 255, out=scratch)
        scratch[:, 3] = pixels[:, 3]
        np.copyto(out.reshape(-1, 4), scratch, casting="unsafe")

    def present(self, surface: pygame.Surface) -> None:
        """Composite ``surface`` onto the desktop honouring its per-pixel alpha."""
        width, height = surface.get_size()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid surface size for layered present: {width}x{height}")

        self._ensure_dib(width, height)
        self.premultiply_into(surface, self._dib_view, self._scratch)

        size = _SIZE(width, height)
        src_pos = _POINT(0, 0)
        blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
        ctypes.set_last_error(0)
        ok = self._user32.UpdateLayeredWindow(
            self._hwnd,
            None,               # hdcDst: use the default screen DC
            None,               # pptDst: keep the current window position
            ctypes.byref(size),
            self._memdc,
            ctypes.byref(src_pos),
            0,                  # crKey: unused with ULW_ALPHA
            ctypes.byref(blend),
            _ULW_ALPHA,
        )
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        """Release the GDI resources. Safe to call more than once."""
        if self._memdc is None:
            return
        if self._default_bmp is not None:
            self._gdi32.SelectObject(self._memdc, self._default_bmp)
            self._default_bmp = None
        self._dib_view = None  # drop before the memory it views goes away
        self._scratch = None
        if self._dib is not None:
            self._gdi32.DeleteObject(self._dib)
            self._dib = None
        self._gdi32.DeleteDC(self._memdc)
        self._memdc = None
        self._bits = None
        self._size = (0, 0)
