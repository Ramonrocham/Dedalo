"""Criação e resolução de pastas de run: runs/NNN_algo[_tag]/."""

import re
from pathlib import Path

RUN_PATTERN = re.compile(r"^(\d{3})_")
SUBDIRS = ("models", "eval", "plots", "replays")


class RunNotFound(FileNotFoundError):
    pass


def _sanitize(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_")


def next_run_name(root: str | Path, algo: str, tag: str = "") -> tuple[str, Path]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    indices = [int(m.group(1)) for p in root.iterdir() if p.is_dir()
               for m in [RUN_PATTERN.match(p.name)] if m]
    number = max(indices, default=-1) + 1
    suffix = f"_{_sanitize(tag)}" if tag else ""
    run_id = f"{number:03d}_{algo}{suffix}"
    return run_id, root / run_id


def create_run_dir(root: str | Path, algo: str, tag: str = "") -> tuple[str, Path]:
    run_id, path = next_run_name(root, algo, tag)
    for sub in SUBDIRS:
        (path / sub).mkdir(parents=True, exist_ok=True)
    return run_id, path


def resolve_run(root: str | Path, run: str) -> Path:
    """Aceita nome exato ou prefixo numérico (ex.: '3', '003')."""
    root = Path(root)
    exact = root / run
    if exact.is_dir():
        return exact
    matches = sorted(p for p in root.iterdir()
                     if p.is_dir() and RUN_PATTERN.match(p.name)
                     and p.name.startswith(run.strip()))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise RunNotFound(f"Run não encontrada em {root}: {run!r}.")
    names = ", ".join(p.name for p in matches)
    raise RunNotFound(f"Run ambígua: {run!r} casa com {names}.")
