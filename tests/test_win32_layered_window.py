# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import tracemalloc
import unittest

import numpy as np
import pygame


def _reference_premultiplied_bgra(surface: pygame.Surface) -> bytes:
    """Premultiplied BGRA via pygame's format conversion, independent of the surface's native channel order."""
    width, height = surface.get_size()
    raw = pygame.image.tobytes(surface, "RGBA_PREMULT")
    rgba = np.frombuffer(raw, np.uint8).reshape(height, width, 4)
    return np.ascontiguousarray(rgba[:, :, (2, 1, 0, 3)]).tobytes()


def _sample_surface(width: int = 64, height: int = 48) -> pygame.Surface:
    """A surface covering opaque, transparent and partial alpha."""
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    surface.fill((10, 200, 30, 128))
    pygame.draw.rect(surface, (255, 0, 0, 255), (0, 0, 8, 8))
    pygame.draw.rect(surface, (0, 0, 255, 0), (8, 0, 8, 8))
    for i in range(width):
        pygame.draw.line(surface, (i * 3 % 256, i * 7 % 256, i * 11 % 256, i * 4 % 256), (i, 8), (i, height))
    return surface


@unittest.skipUnless(os.name == "nt", "win32_layered_window is Windows-only")
class TestToPremultipliedBgra(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        pygame.display.set_mode((8, 8))

    @classmethod
    def tearDownClass(cls):
        pygame.quit()

    @staticmethod
    def convert(surface: pygame.Surface) -> np.ndarray:
        from ui.win32_layered_window import LayeredWindowCompositor

        count = surface.get_width() * surface.get_height()
        out = np.full(count * 4, 0xAB, np.uint8)
        LayeredWindowCompositor.premultiply_into(surface, out, np.empty((count, 4), np.uint16))
        return out

    def test_matches_reference_conversion(self):
        """Channel order and premultiplication must match pygame's own answer within one unit."""
        surface = _sample_surface()
        produced = np.frombuffer(bytes(self.convert(surface)), np.uint8).astype(np.int16)
        reference = np.frombuffer(_reference_premultiplied_bgra(surface), np.uint8).astype(np.int16)

        self.assertEqual(produced.shape, reference.shape)
        largest_difference = int(np.abs(produced - reference).max())
        self.assertLessEqual(
            largest_difference,
            1,
            f"premultiplied output differs from pygame's by {largest_difference}, not a rounding step",
        )

    def test_alpha_channel_matches_the_reference_exactly(self):
        """Alpha is copied, never multiplied, so it has no rounding excuse."""
        surface = _sample_surface()
        produced = np.frombuffer(bytes(self.convert(surface)), np.uint8)
        reference = np.frombuffer(_reference_premultiplied_bgra(surface), np.uint8)
        self.assertEqual(produced[3::4].tobytes(), reference[3::4].tobytes())

    def test_fully_transparent_pixels_premultiply_to_zero(self):
        surface = pygame.Surface((4, 4), pygame.SRCALPHA)
        surface.fill((200, 100, 50, 0))
        self.assertEqual(bytes(self.convert(surface)), b"\x00" * 4 * 4 * 4)

    def test_opaque_pixel_keeps_channels_in_bgra_order(self):
        surface = pygame.Surface((1, 1), pygame.SRCALPHA)
        surface.fill((10, 200, 30, 255))
        self.assertEqual(bytes(self.convert(surface)), bytes((30, 200, 10, 255)))

    def test_does_not_mutate_the_source_surface(self):
        surface = _sample_surface()
        before = surface.get_buffer().raw
        self.convert(surface)
        self.assertEqual(surface.get_buffer().raw, before)

    def test_premultiplying_a_frame_allocates_no_frame_sized_buffer(self):
        """The work happens in the buffers handed in, so a frame presents when memory runs short; what is
        allocated is numpy's working space, a small fraction of the frame."""
        from ui.win32_layered_window import LayeredWindowCompositor

        surface = _sample_surface(640, 400)
        count = 640 * 400
        out, scratch = np.empty(count * 4, np.uint8), np.empty((count, 4), np.uint16)
        tracemalloc.start()
        LayeredWindowCompositor.premultiply_into(surface, out, scratch)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess(peak, count * 4 // 4)

    def test_rejects_surface_without_alpha(self):
        surface = pygame.Surface((4, 4))  # no SRCALPHA => alpha mask is 0
        with self.assertRaises(ValueError):
            self.convert(surface)


if __name__ == "__main__":
    unittest.main()
