# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Layout helper for computing panel rectangles in the main track window."""

from typing import NamedTuple
import pygame


class PanelRects(NamedTuple):
    header: pygame.Rect
    strategy: pygame.Rect
    player_info: pygame.Rect
    map_panel: pygame.Rect
    timing_tower: pygame.Rect
    footer_left: pygame.Rect  # Car status
    footer_right: pygame.Rect  # Detail table


class LayoutHelper:
    """Computes panel rectangles based on window dimensions."""

    HEADER_HEIGHT_PCT = 0.07
    STRATEGY_HEIGHT_PCT = 0.07
    FOOTER_HEIGHT_PCT = 0.25

    FOOTER_LEFT_WIDTH_PCT = 0.40

    TIMING_TOWER_WIDTH_PCT = 0.25

    # Player info card overlays the map's top-right corner
    PLAYER_INFO_WIDTH = 280
    PLAYER_INFO_HEIGHT = 120

    HEADER_BG = (15, 15, 17)
    STRATEGY_BG = (18, 18, 20)
    MAP_BG = (40, 40, 43)
    TIMING_TOWER_BG = (32, 32, 35)
    FOOTER_LEFT_BG = (28, 28, 30)
    FOOTER_RIGHT_BG = (28, 28, 30)

    BORDER_COLOR = (60, 60, 65)

    @staticmethod
    def compute_rects(width: int, height: int) -> PanelRects:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")

        header_height = int(height * LayoutHelper.HEADER_HEIGHT_PCT)
        strategy_height = int(height * LayoutHelper.STRATEGY_HEIGHT_PCT)
        footer_height = int(height * LayoutHelper.FOOTER_HEIGHT_PCT)

        footer_left_width = int(width * LayoutHelper.FOOTER_LEFT_WIDTH_PCT)
        timing_tower_width = int(width * LayoutHelper.TIMING_TOWER_WIDTH_PCT)

        header = pygame.Rect(0, 0, width, header_height)

        # Strategy strip spans map width only, not the timing tower
        strategy = pygame.Rect(
            0,
            header.bottom,
            width - timing_tower_width,
            strategy_height
        )

        timing_tower = pygame.Rect(
            width - timing_tower_width,
            header.bottom,
            timing_tower_width,
            height - header.bottom - footer_height
        )

        map_panel = pygame.Rect(
            0,
            strategy.bottom,
            width - timing_tower_width,
            height - strategy.bottom - footer_height
        )

        footer_left = pygame.Rect(
            0,
            height - footer_height,
            footer_left_width,
            footer_height
        )

        footer_right = pygame.Rect(
            footer_left.right,
            height - footer_height,
            width - footer_left_width,
            footer_height
        )
        
        # Clamp dimensions to fit within timing tower with padding
        max_player_info_width = timing_tower_width - 20
        max_player_info_height = timing_tower.height - 20
        player_info_width = min(LayoutHelper.PLAYER_INFO_WIDTH, max_player_info_width)
        player_info_height = min(LayoutHelper.PLAYER_INFO_HEIGHT, max_player_info_height)
        player_info = pygame.Rect(
            width - player_info_width - 10,
            header.bottom + 10,
            player_info_width,
            player_info_height,
        )

        return PanelRects(
            header=header,
            strategy=strategy,
            player_info=player_info,
            map_panel=map_panel,
            timing_tower=timing_tower,
            footer_left=footer_left,
            footer_right=footer_right,
        )

    @staticmethod
    def draw_panel_background(
        surface: pygame.Surface,
        rect: pygame.Rect,
        bg_color: tuple[int, int, int],
        border_color: tuple[int, int, int] | None = None,
    ) -> None:
        pygame.draw.rect(surface, bg_color, rect)
        if border_color:
            pygame.draw.rect(surface, border_color, rect, 1)
