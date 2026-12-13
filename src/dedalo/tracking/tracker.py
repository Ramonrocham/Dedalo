"""API única usada pelos algoritmos para registrar tudo da run."""

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

from dedalo.config.loader import config_hash, save_config
from dedalo.config.schema import Config
from dedalo.models.checkpoint import save_checkpoint as save_ckpt
from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.manifest import build_manifest, now_iso, update_manifest, write_manifest
from dedalo.tracking.registry import upsert_run


class Tracker:
    def __init__(self, cfg: Config, run_id: str, run_path: str | Path,
                 root: str | Path, algo: str = "", command: str = "",
                 parent_run: str | None = None,
                 validation_fn: Callable[[PolicyNet], dict] | None = None):
        self.cfg = cfg
        self.run_id = run_id
        self.path = Path(run_path)
        self.root = Path(root)
        self.validation_fn = validation_fn
        self.step = 0
        self._t0 = time.perf_counter()
        self._finished = False
        self._last_val_step = -(10**18)
        self._best_val = -1.0
        self._live_last = 0.0
        self._csv_fields = ["t", "step", "kind"]
        self._csv_rows: list[dict] = []

        self.manifest = build_manifest(
            run_id=run_id, algo=algo, tag=cfg.run.tag,
            config_hash=config_hash(cfg), command=command,
            seed=cfg.run.seed, n_params=0, model_preset=cfg.model.preset,
            parent_run=parent_run,
        )
        self.manifest_path = self.path / "manifest.json"
        write_manifest(self.manifest_path, self.manifest)
        save_config(cfg, self.path / "config.yaml")
        (self.path / "log.txt").touch()
        self.jsonl_path = self.path / "metrics.jsonl"
        self.jsonl_path.touch()
        self.csv_path = self.path / "metrics.csv"
        self._rewrite_csv()
        self._upsert_registry("running")

    # -- utilidades ---------------------------------------------------------
    def elapsed(self) -> float:
        return time.perf_counter() - self._t0

    def echo(self, message: str) -> None:
        stamp = f"[{self.elapsed():7.1f}s]"
        print(f"{stamp} {message}", flush=True)
        with (self.path / "log.txt").open("a", encoding="utf-8") as fh:
            fh.write(f"{stamp} {message}\n")

    def set_manifest(self, **fields) -> None:
        self.manifest = update_manifest(self.manifest_path, **fields)
        self._upsert_registry(str(self.manifest.get("status", "running")))

    # -- métricas -----------------------------------------------------------
    def _rewrite_csv(self) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self._csv_fields,
                                    extrasaction="ignore")
            writer.writeheader()
            for row in self._csv_rows:
                writer.writerow(row)

    def log(self, kind: str, step: int, **metrics: Any) -> dict:
        self.step = int(step)
        record = {"t": round(self.elapsed(), 3), "step": int(step),
                  "kind": kind, **metrics}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        row = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                   else v) for k, v in record.items()}
        new_fields = [k for k in row if k not in self._csv_fields]
        self._csv_rows.append(row)
        if new_fields:
            self._csv_fields.extend(new_fields)
            self._rewrite_csv()
        else:
            with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._csv_fields,
                                        extrasaction="ignore")
                writer.writerow(row)
        return record

    def event(self, name: str, **data: Any) -> dict:
        return self.log("event", self.step, event=name, **data)

    # -- checkpoints e validação --------------------------------------------
    def _meta(self, extra: dict | None = None) -> dict:
        meta = {
            "algo": self.manifest.get("algo"),
            "step": self.step,
            "config_hash": self.manifest.get("config_hash"),
        }
        if extra:
            meta.update(extra)
        return meta

    def save_checkpoint(self, policy: PolicyNet, tag: str,
                        meta: dict | None = None) -> Path:
        path = self.path / "models" / f"{tag}.pt"
        save_ckpt(path, policy, self._meta(meta))
        self.event("checkpoint_saved", checkpoint=tag)
        return path

    def save_live(self, policy: PolicyNet) -> bool:
        interval = float(self.cfg.tracking.live_save_every_s)
        now = time.perf_counter()
        if now - self._live_last < interval:
            return False
        self._live_last = now
        save_ckpt(self.path / "models" / "live.pt", policy, self._meta())
        return True

    def _policy_identity(self, policy: PolicyNet) -> dict:
        return {
            "run_id": self.run_id,
            "algo": self.manifest.get("algo"),
            "tag": self.manifest.get("tag"),
            "seed": self.cfg.run.seed,
            "n_params": int(policy.n_params()),
            "obs_version": int(getattr(policy, "obs_version", 1)),
            "action_masking": bool(getattr(policy, "action_masking", False)),
            "duration_s": round(self.elapsed(), 3),
            "env_steps": self.manifest.get("env_steps_total"),
            "config_hash": self.manifest.get("config_hash"),
        }

    def maybe_validate(self, policy: PolicyNet, step: int,
                       force: bool = False) -> dict | None:
        if self.validation_fn is None:
            return None
        every = self.cfg.validation.every
        if not force and isinstance(every, int) and step - self._last_val_step < every:
            return None
        metrics = self.validation_fn(
            policy, step=int(step), elapsed_s=round(self.elapsed(), 3),
            **self._policy_identity(policy))
        self._last_val_step = int(step)
        self.log("val", step, **metrics)
        value = float(metrics.get("val_success_overall", 0.0))
        if value > self._best_val:
            self._best_val = value
            self.save_checkpoint(policy, "best", {"val_metrics": metrics})
            self.event("new_best", val_success=value)
        return metrics

    # -- encerramento -------------------------------------------------------
    def _upsert_registry(self, status: str) -> None:
        upsert_run(self.root, {
            "run_id": self.run_id,
            "algo": self.manifest.get("algo"),
            "tag": self.manifest.get("tag"),
            "status": status,
            "started_at": self.manifest.get("started_at"),
            "duration_s": self.manifest.get("duration_s") or "",
            "final_success": self.manifest.get("final_success", ""),
            "n_params": self.manifest.get("n_params"),
        })

    def finish(self, status: str = "completed",
               final_success: float | None = None, **extra) -> None:
        if self._finished:
            return
        self._finished = True
        fields = {"status": status, "ended_at": now_iso(),
                  "duration_s": round(self.elapsed(), 3)}
        if final_success is not None:
            fields["final_success"] = round(float(final_success), 4)
        fields.update(extra)
        self.manifest = update_manifest(self.manifest_path, **fields)
        self._upsert_registry(status)
