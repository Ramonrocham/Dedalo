"""Registro de um labirinto de treino/avaliação, já com início e saída."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MazeSpec:
    grid: np.ndarray
    start: tuple[int, int]
    goal: tuple[int, int]
    size: int
    algorithm: str
    braid: float
    open_walls: float
    seed: int
    preset: str | None = None
