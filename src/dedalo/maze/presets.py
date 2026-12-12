"""Presets de dificuldade definidos na config (nunca no código)."""

import numpy as np

from dedalo.config.schema import Config, ConfigError
from dedalo.maze.generator import generate_maze
from dedalo.maze.spec import MazeSpec
from dedalo.maze.start_goal import choose_start_goal


def preset_config(cfg: Config, name: str):
    if name not in cfg.maze.presets:
        valid = ", ".join(sorted(cfg.maze.presets)) or "(nenhum)"
        raise ConfigError(f"Preset desconhecido: {name!r}. Disponíveis: {valid}.")
    return cfg.maze.presets[name]


def preset_algorithm(cfg: Config, name: str, seed: int) -> str:
    preset = preset_config(cfg, name)
    rng = np.random.default_rng(seed ^ 0x5EED)
    return preset.algorithms[int(rng.integers(len(preset.algorithms)))]


def make_preset_maze(cfg: Config, size: int, preset: str, seed: int) -> MazeSpec:
    """Cria um labirinto determinístico para avaliação/visualização."""
    params = preset_config(cfg, preset)
    algorithm = preset_algorithm(cfg, preset, seed)
    grid = generate_maze(size, algorithm, params.braid, params.open_walls, seed)
    rng = np.random.default_rng(seed ^ 0xA11CE)
    start, goal, _ = choose_start_goal(grid, cfg.maze.min_dist_frac, rng)
    return MazeSpec(grid=grid, start=start, goal=goal, size=size,
                    algorithm=algorithm, braid=params.braid,
                    open_walls=params.open_walls, seed=seed, preset=preset)
