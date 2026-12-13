"""Construção estrita das dataclasses de config e checagens semânticas."""

from dataclasses import MISSING, fields, is_dataclass
from typing import Any, Union, get_args, get_origin

from dedalo.config.schema import (
    ALGO_SCHEMAS,
    Config,
    ConfigError,
    VALID_ALGOS,
    VALID_GENERATORS,
    VALID_PRESETS,
    VALID_SHAPING,
)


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
    if cfg.obs.version not in (1, 2):
        raise ConfigError("obs.version deve ser 1 ou 2.")
    if cfg.train.time_budget_s < 0:
        raise ConfigError("train.time_budget_s deve ser >= 0 (0 = sem limite).")
    if cfg.obs.memory_radius < cfg.env.window_radius:
        raise ConfigError("obs.memory_radius deve ser >= env.window_radius.")
    if cfg.env.shaping.mode not in VALID_SHAPING:
        raise ConfigError(f"env.shaping.mode deve ser um de {VALID_SHAPING}.")
    if cfg.model.preset not in VALID_PRESETS:
        raise ConfigError(f"model.preset deve ser um de {VALID_PRESETS}.")
    if getattr(cfg.algo.get("dagger"), "rollout_sampling", "stochastic") not in (
            "deterministic", "stochastic"):
        raise ConfigError("algo.dagger.rollout_sampling deve ser deterministic "
                          "ou stochastic.")
    if getattr(cfg.algo.get("dagger"), "state_sampling", "recent") not in (
            "uniform", "recent"):
        raise ConfigError("algo.dagger.state_sampling deve ser uniform ou recent.")
    evolution = cfg.algo.get("evolution")
    if evolution is not None:
        if evolution.strategy not in ("ga", "es"):
            raise ConfigError("algo.evolution.strategy deve ser 'ga' ou 'es'.")
        _check_unit(evolution.warm_start_fraction,
                    "algo.evolution.warm_start_fraction")
    if not cfg.evaluation.modes or any(
            mode not in ("deterministic", "sampled")
            for mode in cfg.evaluation.modes):
        raise ConfigError("evaluation.modes deve conter deterministic e/ou sampled.")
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
