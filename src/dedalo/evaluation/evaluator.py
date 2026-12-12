"""Roda políticas em uma suite, agrega e grava os arquivos de avaliação."""

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from dedalo.config.loader import load_saved_config
from dedalo.config.schema import Config
from dedalo.env.batch_runner import BatchRunner, EpisodeRecord
from dedalo.evaluation.aggregate import aggregate
from dedalo.evaluation.episode_metrics import records_to_rows
from dedalo.evaluation.failure_analysis import failure_distribution
from dedalo.evaluation.suites import get_suite, suite_episodes, suite_episodes_named
from dedalo.maze.solver import optimal_action
from dedalo.models.checkpoint import load_checkpoint
from dedalo.tracking.manifest import update_manifest
from dedalo.tracking.run_dir import resolve_run


class ExpertPolicy:
    """Especialista BFS embrulhado no protocolo de lote (usado em testes/checagem)."""

    def act(self, obs: dict[str, np.ndarray], deterministic: bool = True):
        raise NotImplementedError("use act_batch com o estado do core")

    def act_batch(self, cores, dist_maps):
        return [optimal_action(dist, core.pos)
                for core, dist in zip(cores, dist_maps)]


def evaluate_policy(policy: Any, episodes: list, cfg: Config,
                    steps_factor: float | None = None,
                    min_steps: int | None = None) -> list[EpisodeRecord]:
    runner = BatchRunner(policy, cfg.env.window_radius,
                         steps_factor if steps_factor is not None else cfg.env.steps_factor,
                         min_steps if min_steps is not None else cfg.env.min_steps)
    return runner.run(episodes)


def validation_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"val_success_overall": 0.0, "val_success_by_size": {},
                "val_spl": 0.0, "val_path_ratio": 0.0}
    by_size = {}
    for size in sorted({int(r["size"]) for r in rows}):
        group = [r for r in rows if int(r["size"]) == size]
        by_size[str(size)] = sum(1 for r in group if r["success"]) / len(group)
    ratios = [r["path_ratio"] for r in rows if r.get("path_ratio") is not None]
    return {
        "val_success_overall": sum(1 for r in rows if r["success"]) / len(rows),
        "val_success_by_size": by_size,
        "val_spl": float(np.mean([r["spl"] for r in rows])),
        "val_path_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }


def make_validation_fn(cfg: Config, suite_name: str, out_path: Path):
    """Validação periódica: roda a suite e grava eval/validation.jsonl."""

    def validate(policy) -> dict:
        records = evaluate_policy(
            policy, suite_episodes_named(cfg, suite_name), cfg)
        metrics = validation_metrics(records_to_rows(records))
        record = {"t": round(time.time(), 3), "suite": suite_name,
                  "n": len(records), **metrics}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return metrics

    return validate


def _write_episodes_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def _write_cells_csv(path: Path, cells: list[dict]) -> None:
    if not cells:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(cells[0].keys()))
        writer.writeheader()
        writer.writerows(cells)


def write_eval_files(out_dir: Path, rows: list[dict], aggregates: dict,
                     suite_name: str, version: int, quick: bool,
                     records: list[EpisodeRecord] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_episodes_csv(out_dir / "final_episodes.csv", rows)
    _write_cells_csv(out_dir / "final_by_cell.csv", aggregates["cells"])
    summary = {
        "suite": suite_name,
        "benchmark_version": version,
        "quick": bool(quick),
        "n_episodes": len(rows),
        **aggregates,
    }
    if records is not None:
        summary["failures"] = failure_distribution(records)
    with (out_dir / "final_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary


def best_checkpoint(run_path: Path) -> Path:
    for name in ("best.pt", "final.pt", "live.pt"):
        candidate = run_path / "models" / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Nenhum checkpoint em {run_path / 'models'}.")


def evaluate_run(run: str | Path, suite_name: str | None = None,
                 quick: bool = False, runs_root: str | Path | None = None) -> dict:
    """Avalia a run no benchmark e grava eval/. Retorna o summary."""
    root = Path(runs_root) if runs_root is not None else Path.cwd() / "runs"
    run_path = resolve_run(root, str(run))
    cfg = load_saved_config(run_path / "config.yaml")
    suite_name = suite_name or cfg.evaluation.benchmark
    suite = get_suite(suite_name)
    policy, _ = load_checkpoint(best_checkpoint(run_path))
    episodes = suite_episodes(cfg, suite, quick)
    records = evaluate_policy(policy, episodes, cfg)
    rows = records_to_rows(records)
    aggregates = aggregate(rows, cfg.maze.train_sizes)
    summary = write_eval_files(run_path / "eval", rows, aggregates, suite_name,
                               suite.version, quick, records)
    manifest_path = run_path / "manifest.json"
    if manifest_path.is_file():
        update_manifest(manifest_path, benchmark_version=suite.version)
    return summary
