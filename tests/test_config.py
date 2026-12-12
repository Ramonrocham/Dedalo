import pytest

from dedalo.config.loader import ConfigError, load_config, to_dict
from dedalo.config.seeds import (
    BENCH_BASE,
    VAL_BASE,
    in_range,
    ranges_disjoint,
    suite_seed,
    train_seed,
)


def test_load_default():
    cfg = load_config()
    assert cfg.run.device == "cpu"
    assert cfg.model.preset == "small"
    assert cfg.maze.train_sizes == [11, 13, 15, 17, 21]
    assert set(cfg.maze.presets) == {"easy", "medium", "hard"}
    assert cfg.env.shaping.mode == "bfs_potential"


def test_algo_config_merged_and_typed():
    cfg = load_config("bc")
    assert "bc" in cfg.algo
    assert cfg.algo["bc"].epochs == 10
    cfg2 = load_config("ppo")
    assert cfg2.algo["ppo"].n_envs == 8


def test_override_set():
    cfg = load_config("bc", overrides=["run.seed=7", "algo.bc.epochs=3",
                                       "maze.train_sizes=[7, 9]"])
    assert cfg.run.seed == 7
    assert cfg.algo["bc"].epochs == 3
    assert cfg.maze.train_sizes == [7, 9]


def test_unknown_key_fails():
    with pytest.raises(ConfigError, match="Chave desconhecida"):
        load_config(overrides=["run.naoexiste=1"])


def test_wrong_type_fails():
    with pytest.raises(ConfigError, match="Valor inválido"):
        load_config(overrides=["run.seed=abc"])


def test_even_size_fails():
    with pytest.raises(ConfigError, match="ímpar"):
        load_config(overrides=["maze.train_sizes=[8, 10]"])


def test_unknown_algo_fails():
    with pytest.raises(ConfigError, match="Algoritmo desconhecido"):
        load_config("xyz")


def test_smoke_merges_algo_sections():
    cfg = load_config("evolution", "smoke.yaml")
    assert cfg.model.preset == "tiny"
    assert cfg.algo["evolution"].population == 8
    assert cfg.tracking.checkpoints == 2


def test_to_dict_roundtrip_shape():
    data = to_dict(load_config("bc"))
    assert data["algo"]["bc"]["n_mazes"] == 8000


def test_seed_ranges_disjoint():
    assert ranges_disjoint()
    rng = __import__("numpy").random.default_rng(0)
    for _ in range(100):
        assert in_range(train_seed(rng), "train")
    for idx in range(50):
        val = suite_seed(21, "hard", idx, "val")
        bench = suite_seed(21, "hard", idx, "bench")
        assert in_range(val, "val") and in_range(bench, "bench")
        assert val != bench
        assert val >= VAL_BASE and bench >= BENCH_BASE
