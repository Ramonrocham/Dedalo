"""Laço de gerações da neuroevolução (sem gradiente)."""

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
        child = mutate(child, cfg_algo.mutation_rate, sigma, rng)
        next_pop.append(child)
    return next_pop


class Evolution(Algorithm):
    name = "evolution"

    def _policy_from(self, genome: np.ndarray) -> PolicyNet:
        return from_genome(
            genome, self.cfg.model.preset, self.cfg.env.window_radius,
            action_masking=self.cfg.env.action_masking,
            obs_version=self.cfg.obs.version,
            memory_radius=self.cfg.obs.memory_radius)

    def _initial_population(self, count: int) -> list[np.ndarray]:
        population = [to_genome(self.policy)]
        while len(population) < count:
            population.append(random_genome(
                self.rng, self.cfg.model.preset, self.cfg.env.window_radius,
                self.cfg.env.action_masking, self.cfg.obs.version,
                self.cfg.obs.memory_radius))
        return population

    def _train(self) -> None:
        cfg_algo = self.cfg.algo["evolution"]
        if cfg_algo.elites >= cfg_algo.population:
            raise ValueError("evolution.elites deve ser menor que population.")
        workers = (cfg_algo.workers if cfg_algo.workers > 0
                   else max(1, (os.cpu_count() or 2) - 1))
        self.tracker.echo(f"evolução: população {cfg_algo.population}, "
                          f"{cfg_algo.generations} gerações, {workers} workers")
        evaluator = FitnessEvaluator(self.cfg, workers)
        sampler = MazeSampler(
            self.cfg, self.rng,
            on_advance=lambda stage: self.tracker.event(
                "curriculum_advance", stage=stage))
        population = self._initial_population(cfg_algo.population)
        sigma = cfg_algo.sigma0
        hall_fitness = float("-inf")
        best_genome = population[0].copy()
        pct = PercentCheckpoints(self.tracker, cfg_algo.generations)
        pct.maybe_save(self._policy_from(population[0]), 0)
        try:
            for generation in range(1, cfg_algo.generations + 1):
                started = time.perf_counter()
                specs = [sampler.sample() for _ in range(cfg_algo.mazes_per_eval)]
                fitnesses, stats = evaluator.evaluate(population, generation, specs)
                fitnesses = np.asarray(fitnesses, dtype=np.float64)
                order = np.argsort(fitnesses)[::-1]
                best_index = int(order[0])
                best_fitness = float(fitnesses[best_index])
                if best_fitness > hall_fitness:
                    hall_fitness = best_fitness
                    best_genome = population[best_index].copy()
                    self.tracker.event("new_best", fitness=best_fitness,
                                       generation=generation)
                gen_time = time.perf_counter() - started
                div = diversity(population, self.rng)
                self.tracker.log(
                    "train", generation,
                    generation=generation,
                    fitness_best=best_fitness,
                    fitness_mean=float(np.mean(fitnesses)),
                    fitness_median=float(np.median(fitnesses)),
                    fitness_std=float(np.std(fitnesses)),
                    fitness_values=[round(float(value), 4) for value in fitnesses],
                    best_success=float(stats[best_index]["success_rate"]),
                    sigma=sigma,
                    diversity=div,
                    gen_time_s=round(gen_time, 3),
                    evaluations_total=generation * cfg_algo.population
                    * cfg_algo.mazes_per_eval,
                )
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
            self.policy = self._policy_from(best_genome)
            self.tracker.save_checkpoint(self.policy, "final")
        finally:
            evaluator.close()
