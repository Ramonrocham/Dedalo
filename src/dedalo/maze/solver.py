"""BFS: mapa de distâncias, caminho ótimo e ação do especialista."""

from collections import deque

import numpy as np

ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # cima, direita, baixo, esquerda
ACTION_NAMES = ("cima", "direita", "baixo", "esquerda")


def in_bounds(grid: np.ndarray, r: int, c: int) -> bool:
    return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]


def bfs_distances(grid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Distância em passos de start até cada célula livre; -1 = inalcançável."""
    dist = np.full(grid.shape, -1, dtype=np.int32)
    if grid[start] != 0:
        return dist
    dist[start] = 0
    queue = deque([start])
    size = grid.shape[0]
    while queue:
        r, c = queue.popleft()
        d = int(dist[r, c]) + 1
        for dr, dc in ACTIONS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < size and 0 <= cc < size and grid[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = d
                queue.append((rr, cc))
    return dist


def optimal_length(dist: np.ndarray, goal: tuple[int, int]) -> int:
    value = int(dist[goal])
    return value if value >= 0 else -1


def optimal_path(dist: np.ndarray, start: tuple[int, int],
                 goal: tuple[int, int]) -> list[tuple[int, int]]:
    """Caminho de start até goal descendo o mapa de distâncias."""
    if int(dist[goal]) < 0:
        return []
    path = [goal]
    current = goal
    while current != start:
        r, c = current
        for dr, dc in ACTIONS:
            rr, cc = r + dr, c + dc
            if in_bounds(dist, rr, cc) and dist[rr, cc] == dist[r, c] - 1:
                current = (rr, cc)
                break
        else:  # pragma: no cover - não deve acontecer com BFS válido
            break
        path.append(current)
    path.reverse()
    return path


def best_actions(grid: np.ndarray, pos: tuple[int, int], dist: np.ndarray) -> list[int]:
    """Ações que diminuem a distância em exatamente 1 (pode haver empates)."""
    if int(dist[pos]) <= 0:
        return []
    r, c = pos
    out = []
    for action, (dr, dc) in enumerate(ACTIONS):
        rr, cc = r + dr, c + dc
        if in_bounds(dist, rr, cc) and dist[rr, cc] == dist[r, c] - 1:
            out.append(action)
    return out


def optimal_action(dist: np.ndarray, pos: tuple[int, int],
                   rng: np.random.Generator | None = None) -> int:
    """Ação do especialista; empates aleatórios se rng for fornecido."""
    options = best_actions(None, pos, dist)
    if not options:
        return -1
    if rng is None:
        return options[0]
    return options[int(rng.integers(len(options)))]
