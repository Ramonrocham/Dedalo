"""Fitness de um indivíduo da população."""

import numpy as np

from dedalo.env.batch_runner import EpisodeRecord


def episode_fitness(record: EpisodeRecord, efficiency_weight: float,
                    progress_weight: float, coverage_weight: float = 0.0,
                    wall_penalty: float = 0.0) -> float:
    if record.success:
        efficiency = record.optimal_length / max(record.steps, 1)
        value = 1.0 + efficiency_weight * efficiency
    elif record.start_dist > 0:
        value = progress_weight * (1.0 - record.best_dist / record.start_dist)
    else:
        value = 0.0
    value += coverage_weight * record.coverage
    value -= wall_penalty * (record.wall_bumps / max(record.steps, 1))
    return value


def fitness_from_records(records: list[EpisodeRecord], genome: np.ndarray,
                         efficiency_weight: float, progress_weight: float,
                         l2: float, coverage_weight: float = 0.0,
                         wall_penalty: float = 0.0) -> tuple[float, dict]:
    values = [episode_fitness(r, efficiency_weight, progress_weight,
                              coverage_weight, wall_penalty)
              for r in records]
    fitness = float(np.mean(values)) - l2 * float(np.mean(genome ** 2))
    stats = {
        "fitness": fitness,
        "success_rate": float(np.mean([r.success for r in records])),
        "steps_mean": float(np.mean([r.steps for r in records])),
        "coverage_mean": float(np.mean([r.coverage for r in records])),
        "bump_rate": float(np.mean([r.wall_bumps / max(r.steps, 1)
                                    for r in records])),
        "progress_mean": float(np.mean([1.0 - r.best_dist / max(r.start_dist, 1)
                                        for r in records])),
    }
    return fitness, stats
