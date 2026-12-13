"""Laço de gerações da neuroevolução (GA ou ES, sem gradiente)."""

import os
import time

import numpy as np
import torch

from dedalo.algorithms.base import Algorithm
from dedalo.algorithms.common import PercentCheckpoints
from dedalo.algorithms.evolution.genome import from_genome, to_genome
from dedalo.algorithms.evolution.operators import (
    crossover,
    diversity,
    mutate,
    tournament_select,
)
from dedalo.algorithms.evolution.parallel import FitnessEvaluator
from dedalo.maze.curriculum import MazeSampler
from dedalo.models.policy_net import PolicyNet


def random_genome(rng: np.random.Generator, preset: str, radius: int,
                  action_masking: bool = False, obs_version: int = 1,
                  memory_radius: int = 10) -> np.ndarray:
    torch.manual_seed(int(rng.integers(2**31)))
    return to_genome(PolicyNet(preset, radius,
                               action_masking=action_masking,
                               obs_version=obs_version,
                               memory_radius=memory_radius))


def breed(population: list[np.ndarray], fitnesses: np.ndarray, cfg_algo,
          rng: np.random.Generator, preset: str, radius: int,
          sigma: float, action_masking: bool = False,
          obs_version: int = 1, memory_radius: int = 10) -> list[np.ndarray]:
    order = np.argsort(fitnesses)[::-1]
    size = len(population)
    elite_count = min(int(cfg_algo.elites), size)
    next_pop = [population[int(i)].copy() for i in order[:elite_count]]
    immigrant_count = min(int(round(cfg_algo.immigrants * size)),
                          size - len(next_pop))
    for _ in range(immigrant_count):
        next_pop.append(random_genome(rng, preset, radius, action_masking,
                                      obs_version, memory_radius))
    while len(next_pop) < size:
        a = population[tournament_select(fitnesses, cfg_algo.tournament_k, rng)]
        b = population[tournament_select(fitnesses, cfg_algo.tournament_k, rng)]
        child = crossover(a, b, cfg_algo.crossover_rate, rng)
        child = mutate(child, cfg_algo.mutation_rate, sigma, rng,
                       relative=getattr(cfg_algo, "relative_sigma", False))
        next_pop.append(child)
    return next_pop


def evaluate_generation(evaluator, genomes: list[np.ndarray], generation: int,
                        sampler, cfg_algo) -> tuple[list, list]:
    """Avalia com halving opcional: todos em poucos labirintos, metade no resto."""
    total = max(2, int(cfg_algo.mazes_per_eval))
    if not getattr(cfg_algo, "halving", False) or len(genomes) < 4:
        specs = [sampler.sample() for _ in range(total)]
        return evaluator.evaluate(genomes, generation, specs)
    first_count = max(1, total // 4)
    first = evaluator.evaluate(genomes, generation,
                               [sampler.sample() for _ in range(first_count)])
    fitnesses = np.asarray(first[0], dtype=np.float64)
    stats = list(first[1])
    order = np.argsort(fitnesses)[::-1]
    survivors = [int(index) for index in order[:max(2, len(genomes) // 2)]]
    rest_count = max(1, total - first_count)
    second = evaluator.evaluate(
        [genomes[index] for index in survivors], generation * 100 + 1,
        [sampler.sample() for _ in range(rest_count)])
    promoted = np.asarray(second[0], dtype=np.float64)
    for position, index in enumerate(survivors):
        fitnesses[index] = promoted[position]
        stats[index] = second[1][position]
    return [float(value) for value in fitnesses], stats


class Evolution(Algorithm):
    name = "evolution"

    def _policy_from(self, genome: np.ndarray) -> PolicyNet:
        return from_genome(
            genome, self.cfg.model.preset, self.cfg.env.window_radius,
            action_masking=self.cfg.env.action_masking,
            obs_version=self.cfg.obs.version,
            memory_radius=self.cfg.obs.memory_radius)

    def _initial_population(self, count: int) -> list[np.ndarray]:
        cfg_algo = self.cfg.algo["evolution"]
        base = to_genome(self.policy)
        population = [base]
        if self.init_from is not None:
            warm = min(count - 1, int(round(
                float(getattr(cfg_algo, "warm_start_fraction", 0.0)) * count)))
            while len(population) <= warm:
                population.append(mutate(
                    base, cfg_algo.mutation_rate, cfg_algo.sigma0, self.rng,
                    relative=getattr(cfg_algo, "relative_sigma", False)))
        while len(population) < count:
            population.append(random_genome(
                self.rng, self.cfg.model.preset, self.cfg.env.window_radius,
                self.cfg.env.action_masking, self.cfg.obs.version,
                self.cfg.obs.memory_radius))
        return population

    def _new_sampler(self) -> MazeSampler:
        return MazeSampler(
            self.cfg, self.rng,
            on_advance=lambda stage: self.tracker.event(
                "curriculum_advance", stage=stage))

    def _log_generation(self, generation: int, fitnesses: np.ndarray,
                        stats: list[dict], sigma: float, started: float,
                        evaluations: int, diversity_value: float) -> int:
        order = np.argsort(fitnesses)[::-1]
        best_index = int(order[0])
        best_fitness = float(fitnesses[best_index])
        self.tracker.log(
            "train", generation,
            generation=generation,
            fitness_best=best_fitness,
            fitness_mean=float(np.mean(fitnesses)),
            fitness_median=float(np.median(fitnesses)),
            fitness_std=float(np.std(fitnesses)),
            fitness_values=[round(float(value), 4) for value in fitnesses],
            best_success=float(stats[best_index]["success_rate"]),
            coverage_mean=float(stats[best_index].get("coverage_mean", 0.0)),
            sigma=sigma,
            diversity=diversity_value,
            gen_time_s=round(time.perf_counter() - started, 3),
            evaluations_total=evaluations,
        )
        return best_index

    def _train(self) -> None:
        cfg_algo = self.cfg.algo["evolution"]
        if (cfg_algo.strategy == "ga"
                and cfg_algo.elites >= cfg_algo.population):
            raise ValueError("evolution.elites deve ser menor que population.")
        if cfg_algo.strategy not in ("ga", "es"):
            raise ValueError("evolution.strategy deve ser 'ga' ou 'es'.")
        workers = (cfg_algo.workers if cfg_algo.workers > 0
                   else max(1, (os.cpu_count() or 2) - 1))
        self.tracker.echo(f"evolução {cfg_algo.strategy}: população "
                          f"{cfg_algo.population}, {cfg_algo.generations} "
                          f"gerações, {workers} workers")
        evaluator = FitnessEvaluator(self.cfg, workers)
        sampler = self._new_sampler()
        pct = PercentCheckpoints(self.tracker, cfg_algo.generations)
        try:
            if cfg_algo.strategy == "es":
                self._run_es(evaluator, sampler, cfg_algo, pct)
            else:
                self._run_ga(evaluator, sampler, cfg_algo, pct)
        finally:
            evaluator.close()

    def _run_ga(self, evaluator, sampler, cfg_algo, pct) -> None:
        population = self._initial_population(cfg_algo.population)
        sigma = cfg_algo.sigma0
        hall_fitness = float("-inf")
        best_genome = population[0].copy()
        pct.maybe_save(self._policy_from(population[0]), 0)
        for generation in range(1, cfg_algo.generations + 1):
            if self.deadline_hit():
                break
            started = time.perf_counter()
            fitnesses, stats = evaluate_generation(
                evaluator, population, generation, sampler, cfg_algo)
            fitnesses = np.asarray(fitnesses, dtype=np.float64)
            div = diversity(population, self.rng)
            best_index = self._log_generation(
                generation, fitnesses, stats, sigma, started,
                generation * cfg_algo.population * cfg_algo.mazes_per_eval, div)
            if fitnesses[best_index] > hall_fitness:
                hall_fitness = float(fitnesses[best_index])
                best_genome = population[best_index].copy()
                self.tracker.event("new_best", fitness=hall_fitness,
                                   generation=generation)
            sampler.record_success(stats[best_index]["success_rate"])
            self.policy = self._policy_from(best_genome)
            self.tracker.save_live(self.policy)
            if (cfg_algo.val_every_generations
                    and generation % cfg_algo.val_every_generations == 0):
                self.tracker.maybe_validate(self.policy, generation, force=True)
            pct.maybe_save(self.policy, generation)
            population = breed(population, fitnesses, cfg_algo, self.rng,
                               self.cfg.model.preset,
                               self.cfg.env.window_radius, sigma,
                               self.cfg.env.action_masking,
                               self.cfg.obs.version,
                               self.cfg.obs.memory_radius)
            sigma = max(cfg_algo.sigma_min, sigma * cfg_algo.sigma_decay)
            self.tracker.set_manifest(generations_completed=generation)
        self.policy = self._policy_from(best_genome)
        self.tracker.save_checkpoint(self.policy, "final")

    @staticmethod
    def _es_step(mean, noise, fitnesses, sigma, lr, generation, momentum,
                 velocity):
        gradient = np.zeros_like(mean)
        for index, direction in enumerate(noise):
            advantage = fitnesses[2 * index] - fitnesses[2 * index + 1]
            gradient += advantage * direction
        gradient /= max(len(noise) * sigma, 1e-9)
        momentum = 0.9 * momentum + 0.1 * gradient
        velocity = 0.999 * velocity + 0.001 * gradient ** 2
        m_hat = momentum / (1 - 0.9 ** generation)
        v_hat = velocity / (1 - 0.999 ** generation)
        mean = mean + lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return mean, momentum, velocity

    def _run_es(self, evaluator, sampler, cfg_algo, pct) -> None:
        mean = to_genome(self.policy)
        best_genome = mean.copy()
        best_fitness = float("-inf")
        momentum = np.zeros_like(mean)
        velocity = np.zeros_like(mean)
        sigma = float(cfg_algo.sigma0)
        lr = float(cfg_algo.es_learning_rate)
        pct.maybe_save(self._policy_from(mean), 0)
        for generation in range(1, cfg_algo.generations + 1):
            if self.deadline_hit():
                break
            started = time.perf_counter()
            specs = [sampler.sample() for _ in range(cfg_algo.mazes_per_eval)]
            pairs = max(1, cfg_algo.population // 2)
            noise = [self.rng.standard_normal(mean.shape) for _ in range(pairs)]
            candidates = []
            for direction in noise:
                candidates.append(mean + sigma * direction)
                candidates.append(mean - sigma * direction)
            fitnesses, stats = evaluator.evaluate(candidates, generation, specs)
            fitnesses = np.asarray(fitnesses, dtype=np.float64)
            div = diversity(candidates, self.rng)
            best_index = self._log_generation(
                generation, fitnesses, stats, sigma, started,
                generation * len(candidates) * cfg_algo.mazes_per_eval, div)
            if fitnesses[best_index] > best_fitness:
                best_fitness = float(fitnesses[best_index])
                best_genome = candidates[best_index].copy()
                self.tracker.event("new_best", fitness=best_fitness,
                                   generation=generation)
            mean, momentum, velocity = self._es_step(
                mean, noise, fitnesses, sigma, lr, generation, momentum,
                velocity)
            sampler.record_success(stats[best_index]["success_rate"])
            self.policy = self._policy_from(best_genome)
            self.tracker.save_live(self.policy)
            if (cfg_algo.val_every_generations
                    and generation % cfg_algo.val_every_generations == 0):
                self.tracker.maybe_validate(self.policy, generation, force=True)
            pct.maybe_save(self.policy, generation)
            self.tracker.set_manifest(generations_completed=generation)
        self.policy = self._policy_from(best_genome)
        self.tracker.save_checkpoint(self.policy, "final")
