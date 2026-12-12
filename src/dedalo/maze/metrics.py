"""Métricas estruturais de dificuldade de um labirinto."""

import math

import numpy as np

from dedalo.maze.generator import free_neighbors
from dedalo.maze.solver import ACTIONS, bfs_distances, in_bounds


def dead_end_count(grid: np.ndarray) -> int:
    size = grid.shape[0]
    count = 0
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if grid[r, c] == 0 and free_neighbors(grid, r, c) <= 1:
                count += 1
    return count


def loop_count(grid: np.ndarray) -> int:
    """Ciclos independentes (arestas - nós + 1) do grafo de células livres."""
    free = grid == 0
    nodes = int(free.sum())
    edges = int((free[:, :-1] & free[:, 1:]).sum() + (free[:-1, :] & free[1:, :]).sum())
    return edges - nodes + 1


def _greedy_trap_score(grid: np.ndarray, start: tuple[int, int],
                       goal: tuple[int, int], dist: np.ndarray) -> float:
    """Fração do caminho ótimo percorrida por um guloso euclidiano antes de travar."""
    optimal = int(dist[goal])
    if optimal <= 0:
        return 0.0
    pos = start
    steps = 0
    limit = grid.size
    while pos != goal and steps < limit:
        r, c = pos
        current = math.dist(pos, goal)
        best = None
        for action, (dr, dc) in enumerate(ACTIONS):
            rr, cc = r + dr, c + dc
            if not in_bounds(grid, rr, cc) or grid[rr, cc] != 0:
                continue
            value = math.dist((rr, cc), goal)
            if value < current and (best is None or value < best[1]
                                    or (value == best[1] and action < best[0])):
                best = (action, value, (rr, cc))
        if best is None:
            break
        pos = best[2]
        steps += 1
    if pos == goal:
        return 0.0
    return min(1.0, steps / optimal)


def structural_metrics(grid: np.ndarray, start: tuple[int, int],
                       goal: tuple[int, int]) -> dict:
    """Métricas que fazem de 'difícil' um fato medido."""
    dist = bfs_distances(grid, start)
    free_cells = int((grid == 0).sum())
    dead_ends = dead_end_count(grid)
    optimal = int(dist[goal])
    manhattan = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    return {
        "size": int(grid.shape[0]),
        "free_cells": free_cells,
        "dead_end_density": dead_ends / max(free_cells, 1),
        "optimal_length": optimal,
        "detour_ratio": optimal / max(manhattan, 1),
        "loop_count": loop_count(grid),
        "trap_score": _greedy_trap_score(grid, start, goal, dist),
    }
