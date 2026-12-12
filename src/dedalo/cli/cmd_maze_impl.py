"""Implementação do comando `maze` (ASCII + métricas)."""

import numpy as np

from dedalo.config.loader import load_config
from dedalo.maze.presets import make_preset_maze
from dedalo.maze.metrics import structural_metrics


def render_ascii(spec) -> str:
    chars = np.where(spec.grid == 1, "#", ".")
    chars[spec.start] = "S"
    chars[spec.goal] = "G"
    return "\n".join("".join(row) for row in chars)


def maze_command(args) -> int:
    cfg = load_config()
    spec = make_preset_maze(cfg, args.size, args.preset, args.seed)
    metrics = structural_metrics(spec.grid, spec.start, spec.goal)
    print(f"Labirinto {spec.size}x{spec.size} | preset={args.preset} | "
          f"algoritmo={spec.algorithm} | seed={spec.seed}")
    print(render_ascii(spec))
    print("\nMétricas estruturais:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:>16}: {value:.4f}")
        else:
            print(f"  {key:>16}: {value}")
    return 0
