import json
from pathlib import Path

from dedalo.cli.main import main
from dedalo.tracking.run_dir import resolve_run


def test_train_cli_creates_complete_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main([
        "train", "--algo", "bc", "--config", "smoke.yaml",
        "--set", "algo.bc.n_mazes=2", "--set", "algo.bc.epochs=1",
        "--set", "algo.bc.batch_size=8", "--set", "algo.bc.val_every_epochs=0",
        "--set", "maze.train_sizes=[7]", "--no-post", "--tag", "cli",
    ])
    assert code == 0
    run_path = resolve_run(Path.cwd() / "runs", "000_bc_cli")
    assert (run_path / "config.yaml").is_file()
    assert (run_path / "manifest.json").is_file()
    assert (run_path / "models" / "final.pt").is_file()
    assert (run_path / "metrics.jsonl").is_file()
    assert (run_path / "metrics.csv").is_file()


def test_train_cli_multiseed_creates_one_run_per_seed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main([
        "train", "--algo", "bc", "--config", "smoke.yaml",
        "--set", "algo.bc.n_mazes=2", "--set", "algo.bc.epochs=1",
        "--set", "algo.bc.batch_size=8", "--set", "algo.bc.val_every_epochs=0",
        "--set", "maze.train_sizes=[7]", "--no-post", "--tag", "multi",
        "--seeds", "0", "1",
    ])
    assert code == 0
    root = Path.cwd() / "runs"
    for index, seed in enumerate((0, 1)):
        run_path = resolve_run(root, f"{index:03d}_bc_multi_s{seed}")
        manifest = json.loads((run_path / "manifest.json").read_text(
            encoding="utf-8"))
        assert manifest["seed"] == seed
        assert (run_path / "models" / "final.pt").is_file()
