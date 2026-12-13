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


def _window_bounds(r0: int, c0: int, radius: int, size: int):
    """Faixa válida do recorte e o deslocamento dentro da janela."""
    r_lo, r_hi = max(0, r0 - radius), min(size, r0 + radius + 1)
    c_lo, c_hi = max(0, c0 - radius), min(size, c0 + radius + 1)
    i0 = r_lo - (r0 - radius)
    j0 = c_lo - (c0 - radius)
    return r_lo, r_hi, c_lo, c_hi, i0, i0 + (r_hi - r_lo), j0, j0 + (c_hi - c_lo)


def _build_memory(core: MazeEnvCore, memory_radius: int) -> np.ndarray:
    side = window_side(memory_radius)
    memory = np.zeros((3, side, side), dtype=np.float32)
    r0, c0 = core.pos
    grid = core.grid
    r_lo, r_hi, c_lo, c_hi, i0, i1, j0, j1 = _window_bounds(
        r0, c0, memory_radius, grid.shape[0])
    memory[0, :, :] = 1.0
    memory[0, i0:i1, j0:j1] = core.seen_wall[r_lo:r_hi, c_lo:c_hi]
    visits = core.visits[r_lo:r_hi, c_lo:c_hi]
    memory[1, i0:i1, j0:j1] = np.minimum(
        np.log1p(visits) / _LOG_VISITS, 1.0)
    memory[2, i0:i1, j0:j1] = ~core.seen[r_lo:r_hi, c_lo:c_hi]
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
    r_lo, r_hi, c_lo, c_hi, i0, i1, j0, j1 = _window_bounds(
        r0, c0, radius, grid.shape[0])
    window[0, :, :] = 1.0
    window[0, i0:i1, j0:j1] = grid[r_lo:r_hi, c_lo:c_hi] != 0
    visits = core.visits[r_lo:r_hi, c_lo:c_hi]
    if obs_version >= 2:
        window[1, i0:i1, j0:j1] = np.minimum(
            np.log1p(visits) / _LOG_VISITS, 1.0)
    else:
        window[1, i0:i1, j0:j1] = np.minimum(visits, 4) / 4.0
    if r_lo <= goal_r < r_hi and c_lo <= goal_c < c_hi:
        window[2, goal_r - (r0 - radius), goal_c - (c0 - radius)] = 1.0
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
