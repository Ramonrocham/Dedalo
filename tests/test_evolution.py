import json

import numpy as np

from dedalo.algorithms.evolution.evolution import breed, evaluate_generation
from dedalo.algorithms.evolution.fitness import fitness_from_records
from dedalo.algorithms.evolution.genome import from_genome, genome_size, to_genome
from dedalo.algorithms.evolution.operators import crossover, mutate
from dedalo.algorithms.registry import create_algorithm
from dedalo.config.loader import load_config
from dedalo.config.schema import EvolutionConfig
from dedalo.env.batch_runner import EpisodeRecord
from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.run_dir import create_run_dir
from dedalo.tracking.tracker import Tracker


def _record(success, steps=10, optimal=10, best_dist=10, start_dist=10):
    return EpisodeRecord(
        size=9, preset="hard", seed=0, algorithm="dfs", success=success,
        steps=steps, truncated=not success, optimal_length=optimal,
        start_dist=start_dist, wall_bumps=0, revisit_steps=0,
        dead_end_entries=0, best_dist=best_dist, inference_ms=1.0,
        path=[], structural={})


def test_genome_roundtrip():
    policy = PolicyNet("tiny")
    genome = to_genome(policy)
    assert genome.shape == (genome_size("tiny", 3),)
    restored = from_genome(genome, "tiny", 3)
    for original, copy in zip(policy.parameters(), restored.parameters()):
        assert np.allclose(original.detach().numpy(), copy.detach().numpy())


def test_operators_shape_and_elitism():
    rng = np.random.default_rng(0)
    population = [rng.standard_normal(50).astype(np.float32) for _ in range(4)]
    fitnesses = np.array([0.1, 0.9, 0.5, 0.2])
    cfg = EvolutionConfig(population=4, elites=1, immigrants=0.0,
                          tournament_k=2, crossover_rate=0.7,
                          mutation_rate=0.1)
    next_pop = breed(population, fitnesses, cfg, rng, "tiny", 3, sigma=0.05)
    assert len(next_pop) == 4
    assert np.array_equal(next_pop[0], population[1])  # elite intacto
    assert all(g.shape == (50,) for g in next_pop)
    child = crossover(population[0], population[0].copy(), 1.0, rng)
    assert np.array_equal(child, population[0])
    mutated = mutate(population[0], 1.0, 0.1, rng)
    assert mutated.shape == population[0].shape
    assert not np.array_equal(mutated, population[0])


def test_halving_evaluates_survivors_on_more_mazes():
    class FakeEvaluator:
        def __init__(self):
            self.calls = []

        def evaluate(self, genomes, generation, specs):
            self.calls.append((len(genomes), len(specs), generation))
            return ([float(index) for index in range(len(genomes))],
                    [{"index": index} for index in range(len(genomes))])

    class Sampler:
        def sample(self):
            return None

    cfg = EvolutionConfig(population=8, mazes_per_eval=8, halving=True)
    evaluator = FakeEvaluator()
    genomes = [np.zeros(3, np.float32) + index for index in range(8)]
    fitnesses, stats = evaluate_generation(evaluator, genomes, 3, Sampler(), cfg)
    assert evaluator.calls == [(8, 2, 3), (4, 6, 301)]
    assert fitnesses[0] == 0.0 and fitnesses[4] == 3.0
    assert fitnesses[7] == 0.0 and stats[7] == {"index": 0}


def test_fitness_values():
    success = fitness_from_records([_record(True)], np.zeros(10, np.float32),
                                   0.5, 0.5, 0.0)
    assert success[0] == 1.5
    failure = fitness_from_records([_record(False, best_dist=5)],
                                   np.zeros(10, np.float32), 0.5, 0.5, 0.0)
    assert failure[0] == 0.25
    penalized = fitness_from_records([_record(True)], np.ones(10, np.float32),
                                     0.5, 0.5, 0.1)
    assert penalized[0] < 1.5


def test_evolution_es_smoke(tmp_path):
    cfg = load_config("evolution", "smoke.yaml", overrides=[
        "algo.evolution.strategy=es", "algo.evolution.population=4",
        "algo.evolution.generations=1", "algo.evolution.mazes_per_eval=2",
        "algo.evolution.workers=1", "algo.evolution.immigrants=0.0",
        "algo.evolution.val_every_generations=0", "tracking.checkpoints=1",
    ])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, "evolution", cfg.run.tag)
    tracker = Tracker(cfg, run_id, path, root, algo="evolution")
    algo = create_algorithm("evolution", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")
    assert (path / "models" / "final.pt").is_file()
    rows = [json.loads(line) for line in
            (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(row["kind"] == "train" for row in rows) == 1


def test_evolution_smoke(tmp_path):
    cfg = load_config("evolution", "smoke.yaml", overrides=[
        "algo.evolution.population=4", "algo.evolution.elites=1",
        "algo.evolution.generations=2", "algo.evolution.mazes_per_eval=2",
        "algo.evolution.workers=1", "algo.evolution.immigrants=0.0",
        "algo.evolution.val_every_generations=2", "tracking.checkpoints=2",
    ])
    root = tmp_path / "runs"
    run_id, path = create_run_dir(root, "evolution", cfg.run.tag)
    tracker = Tracker(cfg, run_id, path, root, algo="evolution")
    algo = create_algorithm("evolution", cfg, tracker, np.random.default_rng(0))
    algo.train()
    tracker.finish("completed")
    assert (path / "models" / "final.pt").is_file()
    assert (path / "models" / "ckpt_p100.pt").is_file()
    records = [json.loads(line) for line in
               (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in records if r["kind"] == "train"]
    assert len(rows) == 2
    assert {"generation", "fitness_best", "fitness_mean", "fitness_median",
            "fitness_std", "best_success", "sigma", "diversity", "gen_time_s",
            "evaluations_total"} <= set(rows[-1])
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_params"] > 0
