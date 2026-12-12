"""Observação local independente do tamanho do labirinto.

Proibido incluir coordenadas absolutas, tamanho do labirinto ou informação do BFS.
"""

import math

import numpy as np

from dedalo.env.core import MazeEnvCore

N_VEC = 7
_LOG_VISITS = math.log1p(16)


def window_side(radius: int) -> int:
    return 2 * radius + 1


def observation_shapes(radius: int, obs_version: int = 1,
                       memory_radius: int = 10) -> dict[str, tuple[int, ...]]:
    side = window_side(radius)
    shapes = {"window": (3, side, side), "vec": (N_VEC,), "mask": (4,)}
    if obs_version >= 2:
        memory_side = window_side(memory_radius)
        shapes["memory"] = (3, memory_side, memory_side)
    return shapes


def _visit_value(count: int, obs_version: int) -> float:
    if obs_version >= 2:
        return min(math.log1p(int(count)) / _LOG_VISITS, 1.0)
    return min(int(count), 4) / 4.0


def _in_bounds(grid: np.ndarray, r: int, c: int) -> bool:
    size = grid.shape[0]
    return 0 <= r < size and 0 <= c < size


def _build_memory(core: MazeEnvCore, memory_radius: int) -> np.ndarray:
    side = window_side(memory_radius)
    memory = np.zeros((3, side, side), dtype=np.float32)
    r0, c0 = core.pos
    grid = core.grid
    for i in range(side):
        for j in range(side):
            r, c = r0 - memory_radius + i, c0 - memory_radius + j
            if not _in_bounds(grid, r, c):
                memory[0, i, j] = 1.0
                continue
            if core.seen_wall[r, c]:
                memory[0, i, j] = 1.0
            memory[1, i, j] = _visit_value(core.visits[r, c], 2)
            if not core.seen[r, c]:
                memory[2, i, j] = 1.0
    return memory


def build_observation(core: MazeEnvCore, radius: int, obs_version: int = 1,
                      memory_radius: int = 10) -> dict[str, np.ndarray]:
    side = window_side(radius)
    if obs_version >= 2:
        core.remember(radius)
    window = np.zeros((3, side, side), dtype=np.float32)
    r0, c0 = core.pos
    grid = core.grid
    goal_r, goal_c = core.goal
    for i in range(side):
        for j in range(side):
            r = r0 - radius + i
            c = c0 - radius + j
            if not _in_bounds(grid, r, c):
                window[0, i, j] = 1.0
                continue
            if grid[r, c] != 0:
                window[0, i, j] = 1.0
            window[1, i, j] = _visit_value(core.visits[r, c], obs_version)
            if (r, c) == (goal_r, goal_c):
                window[2, i, j] = 1.0
    vec = np.zeros(N_VEC, dtype=np.float32)
    dy = goal_r - r0
    dx = goal_c - c0
    dist = math.hypot(dy, dx)
    if dist > 0:
        vec[0] = dy / dist
        vec[1] = dx / dist
    vec[2] = min(math.log1p(dist) / math.log1p(100), 1.5)
    if core.last_action >= 0:
        vec[3 + core.last_action] = 1.0
    mask = core.valid_actions().astype(np.float32)
    obs = {"window": window, "vec": vec, "mask": mask}
    if obs_version >= 2:
        obs["memory"] = _build_memory(core, memory_radius)
    return obs
