"""Dataclasses tipadas de toda a configuração e validação de tipos.

Chaves desconhecidas ou tipos errados falham com mensagem clara em português.
"""

from dataclasses import dataclass, field
from typing import Union

VALID_ALGOS = ("bc", "dagger", "ppo", "evolution")
VALID_GENERATORS = ("dfs", "prim")
VALID_PRESETS = ("tiny", "small", "medium")
VALID_SHAPING = ("none", "bfs_potential")


class ConfigError(ValueError):
    """Erro de configuração com mensagem legível."""


@dataclass
class RunConfig:
    seed: int = 0
    device: str = "cpu"
    tag: str = ""


@dataclass
class PresetConfig:
    algorithms: list = field(default_factory=lambda: ["dfs", "prim"])
    braid: float = 0.0
    open_walls: float = 0.0


@dataclass
class MazeConfig:
    train_sizes: list = field(default_factory=lambda: [11, 13, 15, 17, 21])
    train_braid: list = field(default_factory=lambda: [0.0, 0.1, 0.3, 0.6])
    train_open_walls: list = field(default_factory=lambda: [0.0, 0.1])
    algorithms: list = field(default_factory=lambda: ["dfs", "prim"])
    min_dist_frac: float = 0.6
    presets: dict[str, PresetConfig] = field(default_factory=dict)


@dataclass
class RewardsConfig:
    goal: float = 1.0
    step: float = -0.005
    wall: float = -0.02
    revisit: float = -0.01
    novelty: float = 0.0


@dataclass
class ShapingConfig:
    mode: str = "bfs_potential"
    scale: float = 0.02


@dataclass
class EnvConfig:
    window_radius: int = 3
    steps_factor: float = 10.0
    min_steps: int = 100
    action_masking: bool = True
    rewards: RewardsConfig = field(default_factory=RewardsConfig)
    shaping: ShapingConfig = field(default_factory=ShapingConfig)


@dataclass
class ObsConfig:
    version: int = 1
    memory_radius: int = 10


@dataclass
class ModelConfig:
    preset: str = "small"


@dataclass
class CurriculumConfig:
    enabled: bool = True
    advance_threshold: float = 0.8
    stages: list = field(default_factory=lambda: [[7, 9, 11], [11, 15], [15, 21]])


@dataclass
class TrainConfig:
    time_budget_s: float = 0.0


@dataclass
class ValidationConfig:
    suite: str = "val_v1"
    every: Union[int, str] = "auto"


@dataclass
class TrackingConfig:
    checkpoints: int = 10
    live_save_every_s: float = 10.0


@dataclass
class VizConfig:
    theme: str = "neon"


@dataclass
class EvaluationConfig:
    benchmark: str = "benchmark_v1"
    modes: list = field(default_factory=lambda: ["deterministic", "sampled"])


@dataclass
class BCConfig:
    n_mazes: int = 5000
    noise_eps: float = 0.1
    augment: bool = True
    epochs: int = 8
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_every_epochs: int = 1
    patience: int = 3


@dataclass
class DaggerConfig:
    init_bc_mazes: int = 800
    init_bc_epochs: int = 1
    iterations: int = 15
    episodes_per_iter: int = 300
    beta0: float = 1.0
    beta_decay: float = 0.5
    epochs_per_iter: int = 3
    buffer_max: int = 1_500_000
    rollout_steps_factor: float = 6.0
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    augment: bool = True
    val_every_iteration: int = 1
    rollout_sampling: str = "stochastic"
    state_sampling: str = "recent"
    patience: int = 3


@dataclass
class PPOConfig:
    total_timesteps: int = 1_000_000
    n_envs: int = 8
    n_steps: int = 256
    batch_size: int = 512
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    ent_coef_final: float = 0.001
    vf_coef: float = 0.5
    log_every_steps: int = 4096


@dataclass
class EvolutionConfig:
    strategy: str = "ga"
    population: int = 64
    generations: int = 100
    elites: int = 4
    tournament_k: int = 3
    crossover_rate: float = 0.0
    mutation_rate: float = 0.1
    sigma0: float = 0.05
    sigma_decay: float = 0.995
    sigma_min: float = 0.005
    immigrants: float = 0.05
    mazes_per_eval: int = 24
    steps_factor: float = 6.0
    workers: int = 0
    l2: float = 1e-4
    efficiency_weight: float = 0.5
    progress_weight: float = 0.5
    coverage_weight: float = 0.2
    wall_penalty: float = 0.5
    es_learning_rate: float = 0.02
    relative_sigma: bool = False
    halving: bool = False
    warm_start_fraction: float = 0.25
    val_every_generations: int = 10


@dataclass
class SuiteSpec:
    sizes: list = field(default_factory=list)
    presets: list = field(default_factory=list)
    episodes: int = 20
    seed_range: str = "val"
    version: int = 1


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    maze: MazeConfig = field(default_factory=MazeConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    algo: dict = field(default_factory=dict)


ALGO_SCHEMAS = {
    "bc": BCConfig,
    "dagger": DaggerConfig,
    "ppo": PPOConfig,
    "evolution": EvolutionConfig,
}
