"""Mapeia nome de algoritmo para classe, com import tardio."""

from dedalo.algorithms.base import Algorithm
from dedalo.config.schema import ConfigError


def create_algorithm(name: str, cfg, tracker, rng,
                     init_from=None) -> Algorithm:
    if name == "bc":
        from dedalo.algorithms.imitation.bc import BehaviorCloning
        cls = BehaviorCloning
    elif name == "dagger":
        from dedalo.algorithms.imitation.dagger import DAgger
        cls = DAgger
    elif name == "ppo":
        from dedalo.algorithms.ppo.ppo_train import PPOTrainer
        cls = PPOTrainer
    elif name == "evolution":
        from dedalo.algorithms.evolution.evolution import Evolution
        cls = Evolution
    else:
        raise ConfigError(f"Algoritmo desconhecido: {name!r}.")
    return cls(cfg, tracker, rng, init_from=init_from)
