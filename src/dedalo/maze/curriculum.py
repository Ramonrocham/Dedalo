"""Amostrador de labirintos de treino, com currículo opcional por estágios."""

from collections import deque

import numpy as np

from dedalo.config.schema import Config
from dedalo.config.seeds import train_seed
from dedalo.maze.generator import generate_maze
from dedalo.maze.spec import MazeSpec
from dedalo.maze.start_goal import choose_start_goal


def stage_sizes(cfg: Config, stage: int) -> list[int]:
    if cfg.curriculum.enabled and cfg.curriculum.stages:
        stage = max(0, min(stage, len(cfg.curriculum.stages) - 1))
        return list(cfg.curriculum.stages[stage])
    return list(cfg.maze.train_sizes)


def max_stage(cfg: Config) -> int:
    return max(0, len(cfg.curriculum.stages) - 1) if cfg.curriculum.enabled else 0


def sample_training_maze(cfg: Config, rng: np.random.Generator,
                         stage: int = 0) -> MazeSpec:
    sizes = stage_sizes(cfg, stage)
    size = int(rng.choice(sizes))
    algorithm = str(rng.choice(cfg.maze.algorithms))
    braid = float(rng.choice(cfg.maze.train_braid))
    open_walls = float(rng.choice(cfg.maze.train_open_walls))
    seed = train_seed(rng)
    grid = generate_maze(size, algorithm, braid, open_walls, seed)
    start, goal, _ = choose_start_goal(grid, cfg.maze.min_dist_frac, rng)
    return MazeSpec(grid=grid, start=start, goal=goal, size=size,
                    algorithm=algorithm, braid=braid, open_walls=open_walls,
                    seed=seed)


class MazeSampler:
    """Sorteia labirintos de treino e controla o avanço do currículo."""

    def __init__(self, cfg: Config, rng: np.random.Generator,
                 on_advance=None, window: int = 100):
        self.cfg = cfg
        self.rng = rng
        self.stage = 0
        self.on_advance = on_advance
        self._recent: deque[bool] = deque(maxlen=window)
        self.window = window

    @property
    def sizes(self) -> list[int]:
        return stage_sizes(self.cfg, self.stage)

    def sample(self) -> MazeSpec:
        return sample_training_maze(self.cfg, self.rng, self.stage)

    def record_success(self, success: float) -> bool:
        """Registra desfecho; retorna True se o currículo avançou agora."""
        self._recent.append(float(success))
        if not self.cfg.curriculum.enabled:
            return False
        if len(self._recent) < self.window or self.stage >= max_stage(self.cfg):
            return False
        if float(np.mean(self._recent)) <= self.cfg.curriculum.advance_threshold:
            return False
        self.stage += 1
        self._recent.clear()
        if self.on_advance is not None:
            self.on_advance(self.stage)
        return True
