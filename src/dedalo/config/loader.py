"""Carrega YAML, mescla default + específico + --set e valida."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from dedalo.config.schema import (
    ALGO_SCHEMAS,
    Config,
    ConfigError,
)
from dedalo.config.validation import build, validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def configs_dir() -> Path:
    """Diretório de configs: o do projeto, ou o do diretório atual."""
    root = PROJECT_ROOT / "configs"
    return root if root.is_dir() else Path.cwd() / "configs"


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Arquivo de configuração não encontrado: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} deve conter um dicionário no topo.")
    return data


def deep_merge(base: dict, extra: dict) -> dict:
    """Mescla recursivamente dicts; listas e escalares do extra substituem."""
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def apply_override(data: dict, assignment: str) -> None:
    """Aplica 'chave.sub=valor' (valor interpretado como YAML)."""
    if "=" not in assignment:
        raise ConfigError(f"--set inválido: {assignment!r}. Use chave.sub=valor.")
    raw_key, raw_value = assignment.split("=", 1)
    key = raw_key.strip()
    if not key:
        raise ConfigError(f"--set inválido: {assignment!r}.")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Valor inválido em --set {assignment!r}: {exc}") from exc
    node = data
    parts = key.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def load_config(
    algo: str | None = None,
    config_path: str | Path | list[str | Path] | None = None,
    overrides: tuple[str, ...] | list[str] = (),
) -> Config:
    """Ordem: default.yaml < config do algoritmo < --config... < --set."""
    cdir = configs_dir()
    merged = _read_yaml(cdir / "default.yaml")
    if algo is not None:
        if algo not in ALGO_SCHEMAS:
            raise ConfigError(
                f"Algoritmo desconhecido: {algo!r}. Válidos: {', '.join(ALGO_SCHEMAS)}."
            )
        merged = deep_merge(merged, _read_yaml(cdir / f"{algo}.yaml"))
    paths = (config_path if isinstance(config_path, (list, tuple))
             else [config_path] if config_path is not None else [])
    for raw_path in paths:
        extra = Path(raw_path)
        if not extra.is_absolute():
            extra = cdir / extra if (cdir / extra).is_file() else Path.cwd() / extra
        merged = deep_merge(merged, _read_yaml(extra))
    for assignment in overrides:
        apply_override(merged, assignment)
    cfg = config_from_data(merged)
    if algo is not None and algo not in cfg.algo:
        raise ConfigError(
            f"Configuração de 'algo.{algo}' ausente. Verifique configs/{algo}.yaml."
        )
    return cfg


def config_from_data(data: dict, source: str = "config") -> Config:
    cfg = build(Config, data, source)
    typed = {}
    for name, raw in cfg.algo.items():
        typed[name] = build(ALGO_SCHEMAS[name], raw, f"{source}.algo.{name}")
    cfg.algo = typed
    validate_config(cfg)
    return cfg


def load_saved_config(path: str | Path) -> Config:
    return config_from_data(_read_yaml(Path(path)), "config")


def to_dict(cfg: Config) -> dict:
    """Config resolvida em dict pronto para YAML/JSON."""
    return asdict(cfg)


def config_hash(cfg: Config) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(asdict(cfg), fh, sort_keys=False, allow_unicode=True)
