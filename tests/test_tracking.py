import csv
import json

import pytest

from dedalo.config.loader import load_config
from dedalo.models.policy_net import PolicyNet
from dedalo.tracking.registry import COLUMNS
from dedalo.tracking.run_dir import create_run_dir, resolve_run
from dedalo.tracking.tracker import Tracker


def _tracker(tmp_path, validation_fn=None, overrides=()):
    root = tmp_path / "runs"
    cfg = load_config("bc", overrides=["run.tag=teste", *overrides])
    run_id, path = create_run_dir(root, "bc", cfg.run.tag)
    tracker = Tracker(cfg, run_id, path, root, algo="bc", command="teste",
                      validation_fn=validation_fn)
    tracker.set_manifest(n_params=42, model_preset=cfg.model.preset)
    return tracker, root, path


def test_run_dir_increments_and_resolves(tmp_path):
    root = tmp_path / "runs"
    id1, p1 = create_run_dir(root, "bc", "a")
    id2, p2 = create_run_dir(root, "ppo")
    assert id1 == "000_bc_a" and id2 == "001_ppo"
    assert p1.is_dir() and (p2 / "models").is_dir()
    assert resolve_run(root, "001") == p2
    with pytest.raises(FileNotFoundError):
        resolve_run(root, "999")


def test_tracker_files_and_metrics(tmp_path):
    tracker, root, path = _tracker(tmp_path)
    tracker.echo("mensagem")
    tracker.log("train", 1, loss=0.5, action_acc=0.7)
    tracker.log("train", 2, loss=0.4, action_acc=0.8,
                val_success_by_size={"7": 0.9})
    tracker.event("curriculum_advance", stage=1)
    tracker.finish("completed", final_success=0.75)

    for name in ("config.yaml", "manifest.json", "log.txt", "metrics.jsonl",
                 "metrics.csv"):
        assert (path / name).is_file(), name
    lines = (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert records[0]["kind"] == "train"
    assert records[2]["event"] == "curriculum_advance"
    assert all("t" in r and "step" in r for r in records)

    with (path / "metrics.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[1]["val_success_by_size"] == '{"7": 0.9}'

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["final_success"] == 0.75
    assert manifest["duration_s"] >= 0
    assert manifest["n_params"] == 42
    assert "hardware" in manifest and "versions" in manifest

    with (root / "index.csv").open(encoding="utf-8") as fh:
        index = list(csv.DictReader(fh))
    assert len(index) == 1
    assert set(index[0]) == set(COLUMNS)
    assert index[0]["status"] == "completed"
    assert index[0]["final_success"] == "0.75"


def test_maybe_validate_saves_best(tmp_path):
    calls = []

    def fake_validate(policy, **context):
        calls.append(policy)
        return {"val_success_overall": 0.4 if len(calls) == 1 else 0.3,
                "val_spl": 0.2, "val_path_ratio": 1.5,
                "val_success_by_size": {"11": 0.5}}

    tracker, _, path = _tracker(tmp_path, fake_validate)
    policy = PolicyNet("tiny")
    tracker.maybe_validate(policy, 10)
    tracker.maybe_validate(policy, 20)
    assert (path / "models" / "best.pt").is_file()
    records = [json.loads(line) for line in
               (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["kind"] == "val" for r in records) == 2
    assert sum(r.get("event") == "new_best" for r in records) == 1


def test_maybe_validate_rate_limit(tmp_path):
    def fake_validate(policy, **context):
        return {"val_success_overall": 0.4}

    tracker, _, _ = _tracker(tmp_path, fake_validate,
                             overrides=["validation.every=10"])
    policy = PolicyNet("tiny")
    tracker.maybe_validate(policy, 5)
    tracker.maybe_validate(policy, 8)
    tracker.maybe_validate(policy, 15)
    records = [json.loads(line) for line in
               (tracker.path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["kind"] == "val" for r in records) == 2


def test_checkpoints_and_live(tmp_path):
    tracker, _, path = _tracker(tmp_path)
    policy = PolicyNet("tiny")
    tracker.save_checkpoint(policy, "ckpt_p000")
    assert (path / "models" / "ckpt_p000.pt").is_file()
    assert tracker.save_live(policy) is True
    assert (path / "models" / "live.pt").is_file()
    assert tracker.save_live(policy) is False  # limitado por live_save_every_s
