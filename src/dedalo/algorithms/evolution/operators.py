"""Operadores genéticos: seleção por torneio, cruzamento e mutação."""

import numpy as np


def tournament_select(fitnesses: np.ndarray, k: int,
                      rng: np.random.Generator) -> int:
    k = max(1, min(int(k), len(fitnesses)))
    contenders = rng.integers(0, len(fitnesses), size=k)
    return int(contenders[np.argmax(fitnesses[contenders])])


def crossover(parent_a: np.ndarray, parent_b: np.ndarray, rate: float,
              rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= rate:
        return parent_a.copy()
    mask = rng.random(parent_a.shape) < 0.5
    return np.where(mask, parent_a, parent_b)


def mutate(genome: np.ndarray, rate: float, sigma: float,
           rng: np.random.Generator, relative: bool = False) -> np.ndarray:
    child = genome.copy()
    if rate <= 0.0:
        return child
    mask = rng.random(child.shape) < rate
    count = int(mask.sum())
    if count:
        step = rng.normal(0.0, sigma, size=count)
        if relative:
            step = step * (np.abs(child[mask]) + 1e-2)
        child[mask] += step
    return child


def diversity(population: list[np.ndarray], rng: np.random.Generator,
              pairs: int = 20) -> float:
    if len(population) < 2:
        return 0.0
    total = 0.0
    for _ in range(pairs):
        a, b = rng.choice(len(population), size=2, replace=False)
        total += float(np.linalg.norm(population[int(a)] - population[int(b)]))
    return total / pairs
