"""Fitness de um indivíduo da população."""

import numpy as np

from dedalo.env.batch_runner import EpisodeRecord


def episode_fitness(record: EpisodeRecord, efficiency_weight: float,
                    progress_weight: float) -> float:
    if record.success:
        efficiency = record.optimal_length / max(record.steps, 1)
        return 1.0 + efficiency_weight * efficiency
    if record.start_dist > 0:
        return progress_weight * (1.0 - record.best_dist / record.start_dist)
    return 0.0


def fitness_from_records(records: list[EpisodeRecord], genome: np.ndarray,
                         efficiency_weight: float, progress_weight: float,
                         l2: float) -> tuple[float, dict]:
    values = [episode_fitness(r, efficiency_weight, progress_weight)
              for r in records]
    fitness = float(np.mean(values)) - l2 * float(np.mean(genome ** 2))
    stats = {
        "fitness": fitness,
        "success_rate": float(np.mean([r.success for r in records])),
        "steps_mean": float(np.mean([r.steps for r in records])),
        "progress_mean": float(np.mean([1.0 - r.best_dist / max(r.start_dist, 1)
                                        for r in records])),
    }
    return fitness, stats
