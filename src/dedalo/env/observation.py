"""Observação local independente do tamanho do labirinto.

Proibido incluir coordenadas absolutas, tamanho do labirinto ou informação do BFS.
"""

import math

import numpy as np

from dedalo.env.core import MazeEnvCore
from dedalo.maze.solver import in_bounds

N_VEC = 7


def window_side(radius: int) -> int:
    return 2 * radius + 1


def observation_shapes(radius: int) -> dict[str, tuple[int, ...]]:
    side = window_side(radius)
    return {"window": (3, side, side), "vec": (N_VEC,), "mask": (4,)}


def build_observation(core: MazeEnvCore, radius: int) -> dict[str, np.ndarray]:
    side = window_side(radius)
    window = np.zeros((3, side, side), dtype=np.float32)
    r0, c0 = core.pos
    grid = core.grid
    size = grid.shape[0]
    goal_r, goal_c = core.goal
    for i in range(side):
        for j in range(side):
            r = r0 - radius + i
            c = c0 - radius + j
            if not (0 <= r < size and 0 <= c < size):
                window[0, i, j] = 1.0
                continue
            if grid[r, c] != 0:
                window[0, i, j] = 1.0
            window[1, i, j] = min(int(core.visits[r, c]), 4) / 4.0
            if (r, c) == (goal_r, goal_c):
                window[2, i, j] = 1.0
    vec = np.zeros(N_VEC, dtype=np.float32)
    dy, dx = goal_r - r0, goal_c - c0
    dist = math.hypot(dy, dx)
    if dist > 0:
        vec[0] = dy / dist
        vec[1] = dx / dist
    vec[2] = min(math.log1p(dist) / math.log1p(100), 1.5)
    if core.last_action >= 0:
        vec[3 + core.last_action] = 1.0
    mask = core.valid_actions().astype(np.float32)
    return {"window": window, "vec": vec, "mask": mask}
