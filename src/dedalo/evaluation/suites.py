"""Geração determinística dos labirintos das suites de validação e benchmark."""

from pathlib import Path

import yaml

from dedalo.config.loader import configs_dir
from dedalo.config.schema import Config, ConfigError, SuiteSpec
from dedalo.config.validation import build
from dedalo.config.seeds import suite_seed
from dedalo.maze.presets import make_preset_maze
from dedalo.maze.spec import MazeSpec


def load_suites(path: str | Path | None = None) -> dict[str, SuiteSpec]:
    if path is None:
        path = configs_dir() / "suites.yaml"
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Arquivo de suites não encontrado: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    raw = data.get("suites", {})
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(f"{path} deve conter uma seção 'suites' não vazia.")
    return {name: build(SuiteSpec, spec, f"suites.{name}")
            for name, spec in raw.items()}


def get_suite(name: str, path: str | Path | None = None) -> SuiteSpec:
    suites = load_suites(path)
    if name not in suites:
        raise ConfigError(
            f"Suite desconhecida: {name!r}. Disponíveis: {', '.join(sorted(suites))}.")
    return suites[name]


def suite_episodes(cfg: Config, suite: SuiteSpec, quick: bool = False,
                   name: str = "") -> list[MazeSpec]:
    count = min(20, suite.episodes) if quick else suite.episodes
    episodes = []
    for size in suite.sizes:
        for preset in suite.presets:
            for index in range(count):
                seed = suite_seed(size, preset, index, suite.seed_range)
                episodes.append(make_preset_maze(cfg, size, preset, seed))
    return episodes


def suite_episodes_named(cfg: Config, name: str, quick: bool = False,
                         path: str | Path | None = None) -> list[MazeSpec]:
    return suite_episodes(cfg, get_suite(name, path), quick, name)
