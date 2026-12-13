"""Implementação de `train`: cria a run, treina, avalia e gera relatórios."""

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from dedalo.algorithms.common import resolve_init_checkpoint
from dedalo.algorithms.registry import create_algorithm
from dedalo.config.loader import load_config
from dedalo.evaluation.evaluator import make_validation_fn
from dedalo.tracking.run_dir import create_run_dir, resolve_run
from dedalo.tracking.tracker import Tracker


def _command_line() -> str:
    return " ".join([sys.executable, "-m", "dedalo", *sys.argv[1:]])


def _init_path(run: str | None, root: Path) -> str | None:
    if not run:
        return None
    run_path = resolve_run(root, run)
    path = resolve_init_checkpoint(run_path)
    if path is None:
        raise FileNotFoundError(f"A run {run!r} não tem checkpoint para inicializar.")
    return path


def _start_watch(run_id: str):
    env = {**os.environ, "PYGAME_HIDE_SUPPORT_PROMPT": "1"}
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "dedalo", "watch-train", run_id],
            cwd=Path.cwd(), env=env)
    except OSError as exc:
        print(f"Não foi possível abrir a janela ao vivo: {exc}")
        return None


def _evaluate(run_id: str, runs_root: Path) -> float | None:
    from dedalo.evaluation.evaluator import evaluate_run

    summary = evaluate_run(run_id, runs_root=runs_root)
    return summary.get("generalization", {}).get("success_train_range")


def _report_and_record(run_id: str) -> None:
    from dedalo.reporting.summary import report_command
    from dedalo.viz.record_command import record_command

    record_command(run_id)
    report_command(run_id)


def _train_one(cfg, args, root: Path, init_from: str | None) -> Path:
    parent = args.resume or args.init_from
    run_id, run_path = create_run_dir(root, args.algo, cfg.run.tag)
    validation = make_validation_fn(cfg, cfg.validation.suite,
                                    run_path / "eval" / "validation.jsonl")
    tracker = Tracker(cfg, run_id, run_path, root, algo=args.algo,
                      command=_command_line(), parent_run=parent,
                      validation_fn=validation)
    watch = _start_watch(run_id) if args.watch else None
    try:
        algo = create_algorithm(args.algo, cfg, tracker,
                                np.random.default_rng(cfg.run.seed),
                                init_from=init_from)
        tracker.echo(f"run {run_id}: {args.algo}")
        algo.train()
    except KeyboardInterrupt:
        tracker.finish("interrupted")
        raise
    except Exception:
        tracker.finish("failed")
        raise
    finally:
        if watch is not None:
            watch.terminate()
            try:
                watch.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watch.kill()
    if args.no_post:
        tracker.finish("completed")
    else:
        try:
            final_success = _evaluate(run_id, root)
        except Exception:
            tracker.finish("failed")
            raise
        tracker.finish("completed", final_success=final_success)
        try:
            _report_and_record(run_id)
        except Exception:
            from dedalo.tracking.manifest import update_manifest

            update_manifest(tracker.manifest_path, status="failed")
            raise
    print(f"Run concluída: {run_path}")
    return run_path


def _seed_list(args, cfg) -> list[int]:
    seeds = getattr(args, "seeds", None)
    if seeds:
        if args.seed is not None:
            raise ValueError("Use --seed ou --seeds, não os dois.")
        return [int(seed) for seed in seeds]
    return [int(args.seed) if args.seed is not None else int(cfg.run.seed)]


def train_command(args) -> int:
    cfg = load_config(args.algo, args.config, args.overrides)
    if args.tag is not None:
        cfg.run.tag = args.tag
    root = Path.cwd() / "runs"
    init_from = _init_path(args.resume or args.init_from, root)
    seeds = _seed_list(args, cfg)
    for seed in seeds:
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.run.seed = seed
        if len(seeds) > 1:
            suffix = f"{cfg.run.tag or 'seed'}_s{seed}"
            seed_cfg.run.tag = suffix
        _train_one(seed_cfg, args, root, init_from)
    return 0
