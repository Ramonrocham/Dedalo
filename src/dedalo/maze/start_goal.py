"""Escolha de início e saída com distância mínima garantida."""

import numpy as np

from dedalo.maze.solver import bfs_distances


def choose_start_goal(grid: np.ndarray, min_dist_frac: float = 0.6,
                      rng: np.random.Generator | None = None,
                      ) -> tuple[tuple[int, int], tuple[int, int], np.ndarray]:
    """Sorteia início e uma saída a >= min_dist_frac da maior distância BFS."""
    if rng is None:
        rng = np.random.default_rng(0)
    free = np.argwhere(grid == 0)
    if len(free) == 0:
        raise ValueError("Labirinto sem células livres.")
    start = tuple(int(v) for v in free[rng.integers(len(free))])
    dist = bfs_distances(grid, start)
    reachable = dist[dist >= 0]
    max_dist = int(reachable.max()) if reachable.size else 0
    if max_dist == 0:
        return start, start, dist
    threshold = min_dist_frac * max_dist
    candidates = np.argwhere(dist >= threshold)
    goal = tuple(int(v) for v in candidates[rng.integers(len(candidates))])
    return start, goal, dist
