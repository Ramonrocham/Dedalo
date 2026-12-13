"""Avaliação da população em múltiplos processos, com cache por geração."""

import multiprocessing as mp

import torch

from dedalo.algorithms.evolution.fitness import fitness_from_records
from dedalo.algorithms.evolution.genome import set_genome
from dedalo.env.batch_runner import BatchRunner
from dedalo.models.factory import build_policy

_WORKER: dict = {}


def _task(task):
    genome, generation, cfg, specs = task
    torch.set_num_threads(1)
    cfg_algo = cfg.algo["evolution"]
    if _WORKER.get("generation") != generation:
        policy = build_policy(cfg)
        runner = BatchRunner(policy, cfg.env.window_radius, cfg_algo.steps_factor,
                             cfg.env.min_steps, compute_structural=False,
                             keep_path=False)
        _WORKER.update(generation=generation, policy=policy, runner=runner,
                       prepared=[runner.prepare(spec) for spec in specs])
    set_genome(_WORKER["policy"], genome)
    records = _WORKER["runner"].run_prepared(_WORKER["prepared"])
    penalty = 0.0 if cfg.env.action_masking else float(cfg_algo.wall_penalty)
    return fitness_from_records(
        records, genome, cfg_algo.efficiency_weight, cfg_algo.progress_weight,
        cfg_algo.l2, cfg_algo.coverage_weight, penalty)


class FitnessEvaluator:
    def __init__(self, cfg, workers: int):
        self.cfg = cfg
        self.workers = max(1, int(workers))
        self._pool = None
        if self.workers > 1:
            self._pool = mp.Pool(self.workers)

    def evaluate(self, genomes, generation: int, specs) -> tuple[list, list]:
        tasks = [(genome, generation, self.cfg, specs) for genome in genomes]
        if self._pool is not None:
            results = self._pool.map(_task, tasks)
        else:
            results = [_task(task) for task in tasks]
        return [r[0] for r in results], [r[1] for r in results]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
