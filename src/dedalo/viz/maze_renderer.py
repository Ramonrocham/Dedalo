"""Desenha um labirinto e o agente em uma Surface do pygame."""

import math

import pygame

from dedalo.maze.spec import MazeSpec
from dedalo.viz.procedural import floor_tint, mix, wall_tint
from dedalo.viz.theme import get_theme


class MazeRenderer:
    def __init__(self, theme: str = "neon", width: int = 900,
                 height: int = 700, hud_height: int = 96):
        self.theme_name = theme
        self.width = int(width)
        self.height = int(height)
        self.hud_height = int(hud_height)
        pygame.font.init()
        self.font = pygame.font.SysFont("consolas", 16)
        self.small = pygame.font.SysFont("consolas", 13)

    def layout(self, size: int) -> tuple[int, int, int]:
        margin = 20
        available_w = self.width - 2 * margin
        available_h = self.height - self.hud_height - 2 * margin
        cell = max(2, min(available_w, available_h) // max(size, 1))
        if size < 21:
            cell = min(cell, 30)
        ox = (self.width - cell * size) // 2
        oy = margin + max(0, (available_h - cell * size) // 2)
        return cell, ox, oy

    def draw(self, surface: pygame.Surface, spec: MazeSpec, core,
             show_window: bool = False, pulse: float = 0.0,
             radius: int = 3) -> None:
        theme = get_theme(self.theme_name)
        surface.fill(theme.bg)
        cell, ox, oy = self.layout(spec.size)
        surface.blit(self._cell_layer(spec, theme, cell), (ox, oy))
        self._draw_trail(surface, core, theme, cell, ox, oy)
        self._draw_goal(surface, spec, theme, cell, ox, oy, pulse)
        if show_window:
            self._draw_window(surface, core, theme, cell, ox, oy, int(radius))
        self._draw_agent(surface, core, theme, cell, ox, oy)
        self._draw_border(surface, spec, theme, cell, ox, oy)

    def _cell_layer(self, spec, theme, cell) -> pygame.Surface:
        key = (spec.seed, spec.size, theme.name, cell)
        if getattr(self, "_cells_key", None) == key:
            return self._cells_layer
        grid = spec.grid
        layer = pygame.Surface((cell * spec.size, cell * spec.size))
        layer.fill(theme.bg)
        for row in range(spec.size):
            for col in range(spec.size):
                rect = pygame.Rect(col * cell, row * cell, cell, cell)
                if grid[row, col] != 0:
                    color = wall_tint(theme.wall, spec.seed, row, col)
                    pygame.draw.rect(layer, color, rect)
                    if cell >= 8:
                        pygame.draw.line(layer, mix(color, theme.bg, 0.25),
                                         rect.topleft, rect.topright)
                else:
                    color = floor_tint(theme.floor, theme.wall, spec.seed, row, col)
                    pygame.draw.rect(layer, color, rect)
                    if cell >= 10:
                        pygame.draw.rect(layer, theme.grid_line, rect, 1)
        self._cells_key, self._cells_layer = key, layer
        return layer

    def _cell_center(self, pos, cell, ox, oy) -> tuple[int, int]:
        return ox + pos[1] * cell + cell // 2, oy + pos[0] * cell + cell // 2

    def _draw_trail(self, surface, core, theme, cell, ox, oy) -> None:
        path = getattr(core, "path", [])
        if len(path) < 2:
            return
        total = max(len(path) - 1, 1)
        width = max(2, cell // 4)
        stride = max(1, len(path) // 400)
        for index in range(0, len(path) - 1, stride):
            t = index / total
            color = mix(theme.trail_start, theme.trail_end, t)
            center = self._cell_center(path[index], cell, ox, oy)
            pygame.draw.circle(surface, color, center, width)

    def _draw_goal(self, surface, spec, theme, cell, ox, oy, pulse) -> None:
        phase = 0.5 + 0.5 * math.sin(float(pulse) * 0.35)
        center = self._cell_center(spec.goal, cell, ox, oy)
        glow_radius = int(cell * (0.28 + 0.12 * phase))
        pygame.draw.circle(surface, mix(theme.goal, theme.bg, 0.55), center,
                           max(2, int(cell * 0.46)), 1)
        pygame.draw.circle(surface, theme.goal, center, max(2, glow_radius))

    def _draw_window(self, surface, core, theme, cell, ox, oy, radius) -> None:
        row, col = core.pos
        left = ox + (col - radius) * cell
        top = oy + (row - radius) * cell
        side = (2 * radius + 1) * cell
        overlay = pygame.Surface((side, side), pygame.SRCALPHA)
        overlay.fill((*theme.accent, 22))
        surface.blit(overlay, (left, top))
        pygame.draw.rect(surface, theme.accent, (left, top, side, side), 2)

    def _draw_agent(self, surface, core, theme, cell, ox, oy) -> None:
        center = self._cell_center(core.pos, cell, ox, oy)
        pygame.draw.circle(surface, mix(theme.agent, theme.bg, 0.75), center,
                           max(3, int(cell * 0.62)))
        pygame.draw.circle(surface, mix(theme.agent, theme.bg, 0.45), center,
                           max(2, int(cell * 0.44)))
        pygame.draw.circle(surface, theme.agent, center, max(1, int(cell * 0.22)))

    def _draw_border(self, surface, spec, theme, cell, ox, oy) -> None:
        rect = pygame.Rect(ox, oy, cell * spec.size, cell * spec.size)
        pygame.draw.rect(surface, theme.accent, rect, 2)

    def draw_footer(self, surface: pygame.Surface, lines: list[str],
                    title: str = "") -> None:
        if self.hud_height <= 0:
            return
        theme = get_theme(self.theme_name)
        top = self.height - self.hud_height
        pygame.draw.rect(surface, theme.panel, (0, top, self.width, self.hud_height))
        pygame.draw.line(surface, theme.accent, (0, top), (self.width, top), 1)
        if title:
            label = self.font.render(title, True, theme.accent)
            surface.blit(label, (20, top + 10))
        for index, line in enumerate(lines[:3]):
            color = theme.text if index == 0 else theme.muted
            label = self.small.render(line, True, color)
            surface.blit(label, (20, top + 34 + index * 18))

    @staticmethod
    def to_array(surface: pygame.Surface):
        import numpy as np
        return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))
