"""As 8 simetrias do quadrado, aplicadas ao labirinto, início, saída e ações."""

import numpy as np

ACTION_ROTATE_CW = (1, 2, 3, 0)   # cima->direita->baixo->esquerda
ACTION_FLIP = (0, 3, 2, 1)        # espelho horizontal troca esquerda/direita


def _rotate(grid: np.ndarray, points: list[tuple[int, int]]):
    n = grid.shape[0]
    new = np.rot90(grid, -1)  # 90 graus no sentido horário
    return new, [(c, n - 1 - r) for r, c in points]


def _flip(grid: np.ndarray, points: list[tuple[int, int]]):
    n = grid.shape[0]
    new = np.fliplr(grid)
    return new, [(r, n - 1 - c) for r, c in points]


def transform(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
              rotations: int = 0, mirror: bool = False):
    """Retorna (grid, start, goal, action_map) onde ação nova = action_map[antiga]."""
    rotations %= 4
    action_map = [0, 1, 2, 3]
    points = [start, goal]
    out = grid
    for _ in range(rotations):
        out, points = _rotate(out, points)
        action_map = [ACTION_ROTATE_CW[a] for a in action_map]
    if mirror:
        out, points = _flip(out, points)
        action_map = [ACTION_FLIP[a] for a in action_map]
    return out, points[0], points[1], action_map


def map_point(point: tuple[int, int], size: int, rotations: int = 0,
              mirror: bool = False) -> tuple[int, int]:
    """Mesma transformação de `transform`, aplicada a um ponto."""
    rotations %= 4
    r, c = point
    for _ in range(rotations):
        r, c = c, size - 1 - r
    if mirror:
        r, c = r, size - 1 - c
    return r, c


def all_symmetries(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """Gera as 8 versões: 4 rotações x (sem espelho, com espelho)."""
    for mirror in (False, True):
        for rotations in range(4):
            yield transform(grid, start, goal, rotations, mirror)
