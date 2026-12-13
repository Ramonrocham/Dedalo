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
from dedalo.tracking.manifest import read_manifest, update_manifest
from dedalo.tracking.run_dir import resolve_run

MODE_DETERMINISTIC = "deterministic"
MODE_SAMPLED = "sampled"


class ExpertPolicy:
    """Especialista BFS embrulhado no protocolo de lote (usado em testes/checagem)."""

    def act(self, obs: dict[str, np.ndarray], deterministic: bool = True):
        raise NotImplementedError("use act_batch com o estado do core")

    def act_batch(self, cores, dist_maps):
        return [optimal_action(dist, core.pos)
                for core, dist in zip(cores, dist_maps)]


def evaluate_policy(policy: Any, episodes: list, cfg: Config,
                    steps_factor: float | None = None,
                    min_steps: int | None = None,
                    deterministic: bool = True) -> list[EpisodeRecord]:
    runner = BatchRunner(policy, cfg.env.window_radius,
                         steps_factor if steps_factor is not None else cfg.env.steps_factor,
                         min_steps if min_steps is not None else cfg.env.min_steps,
                         deterministic=deterministic)
    return runner.run(episodes)


def _mean(values) -> float:
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else 0.0


def validation_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"val_success_overall": 0.0, "val_success_by_size": {},
                "val_success_by_preset": {}, "val_spl": 0.0,
                "val_path_ratio": 0.0, "val_bump_rate": 0.0,
                "val_loop_rate": 0.0}
    by_size = {}
    for size in sorted({int(r["size"]) for r in rows}):
        group = [r for r in rows if int(r["size"]) == size]
        by_size[str(size)] = sum(1 for r in group if r["success"]) / len(group)
    by_preset = {}
    for preset in sorted({str(r["preset"]) for r in rows}):
        group = [r for r in rows if str(r["preset"]) == preset]
        by_preset[preset] = sum(1 for r in group if r["success"]) / len(group)
    ratios = [r["path_ratio"] for r in rows if r.get("path_ratio") is not None]
    bump_rate = _mean(r["wall_bumps"] / max(int(r["steps"]), 1) for r in rows)
    return {
        "val_success_overall": sum(1 for r in rows if r["success"]) / len(rows),
        "val_success_by_size": by_size,
        "val_success_by_preset": by_preset,
        "val_spl": float(np.mean([r["spl"] for r in rows])),
        "val_path_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "val_bump_rate": bump_rate,
        "val_loop_rate": _mean(1.0 if r.get("loop_detected") else 0.0
                               for r in rows),
    }


def make_validation_fn(cfg: Config, suite_name: str, out_path: Path):
    """Validação periódica: roda a suite e grava eval/validation.jsonl."""

    def validate(policy, **context) -> dict:
        records = evaluate_policy(
            policy, suite_episodes_named(cfg, suite_name), cfg)
        metrics = validation_metrics(records_to_rows(records))
        record = {"t": round(time.time(), 3), "suite": suite_name,
                  "n": len(records), **context, **metrics}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return metrics

    return validate


def policy_identity(run_path: Path, policy, manifest: dict | None = None) -> dict:
    manifest = manifest or read_manifest(run_path / "manifest.json")
    return {
        "run_id": manifest.get("run_id", run_path.name),
        "algo": manifest.get("algo"),
        "tag": manifest.get("tag"),
        "seed": manifest.get("seed"),
        "n_params": int(policy.n_params()),
        "obs_version": int(getattr(policy, "obs_version", 1)),
        "action_masking": bool(getattr(policy, "action_masking", False)),
        "duration_s": manifest.get("duration_s"),
        "env_steps": manifest.get("env_steps_total"),
        "config_hash": manifest.get("config_hash"),
    }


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


def write_eval_files(out_dir: Path, rows: list[dict], cells: list[dict],
                     summary: dict, identity: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_episodes_csv(out_dir / "final_episodes.csv", rows)
    _write_cells_csv(out_dir / "final_by_cell.csv", cells)
    (out_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(identity, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def best_checkpoint(run_path: Path) -> Path:
    for name in ("best.pt", "final.pt", "live.pt"):
        candidate = run_path / "models" / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Nenhum checkpoint em {run_path / 'models'}.")


def _run_mode(policy, episodes, cfg, mode: str) -> tuple[list[dict], dict]:
    deterministic = mode == MODE_DETERMINISTIC
    records = evaluate_policy(policy, episodes, cfg, deterministic=deterministic)
    rows = records_to_rows(records)
    for row in rows:
        row["mode"] = mode
    aggregates = aggregate(rows, cfg.maze.train_sizes)
    for cell in aggregates["cells"]:
        cell["mode"] = mode
    aggregates["failures"] = failure_distribution(records)
    aggregates["n_episodes"] = len(rows)
    aggregates["success_overall"] = (sum(1 for r in rows if r["success"])
                                     / len(rows)) if rows else 0.0
    return rows, aggregates


def evaluate_run(run: str | Path, suite_name: str | None = None,
                 quick: bool = False, runs_root: str | Path | None = None) -> dict:
    """Avalia a run no benchmark (determinístico e amostrado) e grava eval/."""
    root = Path(runs_root) if runs_root is not None else Path.cwd() / "runs"
    run_path = resolve_run(root, str(run))
    cfg = load_saved_config(run_path / "config.yaml")
    suite_name = suite_name or cfg.evaluation.benchmark
    suite = get_suite(suite_name)
    policy, _ = load_checkpoint(best_checkpoint(run_path))
    episodes = suite_episodes(cfg, suite, quick)
    modes = list(cfg.evaluation.modes)
    rows: list[dict] = []
    cells: list[dict] = []
    mode_results: dict[str, dict] = {}
    for mode in modes:
        mode_rows, aggregates = _run_mode(policy, episodes, cfg, mode)
        rows.extend(mode_rows)
        cells.extend(aggregates["cells"])
        mode_results[mode] = aggregates
    primary = mode_results.get(MODE_DETERMINISTIC, next(iter(mode_results.values())))
    identity = policy_identity(run_path, policy)
    summary = {
        "suite": suite_name,
        "benchmark_version": suite.version,
        "quick": bool(quick),
        "n_episodes": primary["n_episodes"],
        "n_episodes_total": len(rows),
        "identity": identity,
        "cells": primary["cells"],
        "generalization": primary["generalization"],
        "failures": primary["failures"],
        "modes": mode_results,
    }
    write_eval_files(run_path / "eval", rows, cells, summary, identity)
    manifest_path = run_path / "manifest.json"
    if manifest_path.is_file():
        update_manifest(manifest_path, benchmark_version=suite.version,
                        obs_version=identity["obs_version"],
                        action_masking=identity["action_masking"])
    return summary
