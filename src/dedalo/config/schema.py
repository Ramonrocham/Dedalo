"""Dataclasses tipadas de toda a configuração e validação de tipos.

Chaves desconhecidas ou tipos errados falham com mensagem clara em português.
"""

from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import Any, Union, get_args, get_origin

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


@dataclass
class ShapingConfig:
    mode: str = "bfs_potential"
    scale: float = 0.02


@dataclass
class EnvConfig:
    window_radius: int = 3
    steps_factor: float = 10.0
    min_steps: int = 100
    rewards: RewardsConfig = field(default_factory=RewardsConfig)
    shaping: ShapingConfig = field(default_factory=ShapingConfig)


@dataclass
class ModelConfig:
    preset: str = "small"


@dataclass
class CurriculumConfig:
    enabled: bool = True
    advance_threshold: float = 0.8
    stages: list = field(default_factory=lambda: [[7, 9, 11], [11, 15], [15, 21]])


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


@dataclass
class BCConfig:
    n_mazes: int = 8000
    noise_eps: float = 0.1
    augment: bool = True
    epochs: int = 10
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_every_epochs: int = 1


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


@dataclass
class PPOConfig:
    total_timesteps: int = 2_000_000
    n_envs: int = 8
    n_steps: int = 256
    batch_size: int = 512
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    log_every_steps: int = 4096


@dataclass
class EvolutionConfig:
    population: int = 64
    generations: int = 300
    elites: int = 4
    tournament_k: int = 3
    crossover_rate: float = 0.7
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
    model: ModelConfig = field(default_factory=ModelConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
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


def _fail(path: str, expected: str, value: Any) -> ConfigError:
    got = type(value).__name__
    return ConfigError(f"Valor inválido em '{path}': esperado {expected}, recebido {got} ({value!r}).")


def _convert(tp: Any, value: Any, path: str) -> Any:
    if tp is list:
        if not isinstance(value, list):
            raise _fail(path, "lista", value)
        return value
    if tp is dict:
        if not isinstance(value, dict):
            raise _fail(path, "dicionário", value)
        return value
    origin = get_origin(tp)
    if origin is Union:
        errors = []
        for arg in get_args(tp):
            try:
                return _convert(arg, value, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(errors[-1] if errors else f"Tipo inválido em '{path}'.")
    if origin in (list, tuple):
        if not isinstance(value, list):
            raise _fail(path, "lista", value)
        (item_type,) = get_args(tp) or (Any,)
        return [_convert(item_type, item, f"{path}[{i}]") for i, item in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise _fail(path, "dicionário", value)
        _, val_type = get_args(tp) if len(get_args(tp)) == 2 else (str, Any)
        return {str(k): _convert(val_type, v, f"{path}.{k}") for k, v in value.items()}
    if is_dataclass(tp):
        return build(tp, value, path)
    if tp is Any:
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise _fail(path, "booleano", value)
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _fail(path, "inteiro", value)
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _fail(path, "número", value)
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise _fail(path, "texto", value)
        return value
    raise ConfigError(f"Tipo não suportado em '{path}' ({tp}).")


def build(cls: type, data: Any, path: str = "config") -> Any:
    """Constrói uma dataclass de config estritamente a partir de um dict."""
    if not isinstance(data, dict):
        raise _fail(path, "dicionário", data)
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(
            f"Chave desconhecida em '{path}': {', '.join(unknown)}. "
            f"Permitidas: {', '.join(sorted(allowed))}."
        )
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _convert(f.type, data[f.name], f"{path}.{f.name}")
        elif f.default is MISSING and f.default_factory is MISSING:
            raise ConfigError(f"Chave obrigatória ausente em '{path}': {f.name}.")
    return cls(**kwargs)


def validate_config(cfg: Config) -> None:
    """Checagens semânticas que vão além dos tipos."""
    for size in cfg.maze.train_sizes:
        _check_size(size, "maze.train_sizes")
    for stage in cfg.curriculum.stages:
        for size in stage:
            _check_size(size, "curriculum.stages")
    if not cfg.maze.train_sizes:
        raise ConfigError("maze.train_sizes não pode ser vazio.")
    if not cfg.maze.algorithms or any(a not in VALID_GENERATORS for a in cfg.maze.algorithms):
        raise ConfigError(f"maze.algorithms deve conter apenas {VALID_GENERATORS}.")
    for name, preset in cfg.maze.presets.items():
        if any(a not in VALID_GENERATORS for a in preset.algorithms):
            raise ConfigError(f"maze.presets.{name}.algorithms inválido.")
        _check_unit(preset.braid, f"maze.presets.{name}.braid")
        _check_unit(preset.open_walls, f"maze.presets.{name}.open_walls")
    for value in cfg.maze.train_braid + cfg.maze.train_open_walls:
        _check_unit(value, "maze.train_braid/train_open_walls")
    if cfg.env.window_radius < 1:
        raise ConfigError("env.window_radius deve ser >= 1.")
    if cfg.env.steps_factor <= 0 or cfg.env.min_steps < 1:
        raise ConfigError("env.steps_factor e env.min_steps devem ser positivos.")
    if cfg.env.shaping.mode not in VALID_SHAPING:
        raise ConfigError(f"env.shaping.mode deve ser um de {VALID_SHAPING}.")
    if cfg.model.preset not in VALID_PRESETS:
        raise ConfigError(f"model.preset deve ser um de {VALID_PRESETS}.")
    if cfg.tracking.checkpoints < 1:
        raise ConfigError("tracking.checkpoints deve ser >= 1.")
    for name in cfg.algo:
        if name not in ALGO_SCHEMAS:
            raise ConfigError(
                f"algo.{name} desconhecido. Algoritmos válidos: {', '.join(VALID_ALGOS)}."
            )


def _check_size(size: Any, path: str) -> None:
    if not isinstance(size, int) or size < 3 or size % 2 == 0:
        raise ConfigError(f"{path}: tamanho {size!r} inválido; use inteiro ímpar >= 3.")


def _check_unit(value: Any, path: str) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ConfigError(f"{path} deve estar entre 0 e 1 (recebido {value!r}).")
