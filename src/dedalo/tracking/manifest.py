"""manifest.json: identidade, ambiente e status da run."""

import json
from datetime import datetime, timezone
from pathlib import Path

from dedalo.tracking.system_info import git_commit, hardware_info, library_versions


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_manifest(run_id: str, algo: str, tag: str, config_hash: str,
                   command: str, seed: int, n_params: int,
                   model_preset: str, parent_run: str | None = None) -> dict:
    return {
        "run_id": run_id,
        "algo": algo,
        "tag": tag,
        "status": "running",
        "started_at": now_iso(),
        "ended_at": None,
        "duration_s": None,
        "command": command,
        "seed": int(seed),
        "git_commit": git_commit(),
        "n_params": int(n_params),
        "model_preset": model_preset,
        "env_steps_total": 0,
        "samples_total": 0,
        "expert_queries_total": 0,
        "hardware": hardware_info(),
        "versions": library_versions(),
        "config_hash": config_hash,
        "parent_run": parent_run,
        "benchmark_version": None,
        "time_budget_s": 0.0,
        "stop_reason": "running",
        "epochs_completed": 0,
        "iterations_completed": 0,
        "generations_completed": 0,
        "timesteps_actual": 0,
    }


def write_manifest(path: str | Path, manifest: dict) -> None:
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    tmp.replace(path)


def read_manifest(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def update_manifest(path: str | Path, **fields) -> dict:
    manifest = read_manifest(path)
    manifest.update(fields)
    write_manifest(path, manifest)
    return manifest
