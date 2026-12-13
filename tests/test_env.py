import math

import numpy as np
import pytest

from dedalo.config.loader import load_config
from dedalo.env.batch_runner import BatchRunner
from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.gym_env import MazeGymEnv
from dedalo.env.observation import build_observation
from dedalo.env.rewards import RewardCalculator
from dedalo.maze.curriculum import MazeSampler
from dedalo.maze.generator import generate_maze
from dedalo.maze.presets import make_preset_maze
from dedalo.maze.solver import ACTIONS, bfs_distances, optimal_action


def _open_arena(size, start, goal, max_steps=100):
    grid = np.ones((size, size), dtype=np.int8)
    grid[1:-1, 1:-1] = 0
    return MazeEnvCore(grid, start, goal, max_steps), grid


def test_wall_keeps_position_and_counts_step():
    core, _ = _open_arena(7, (1, 1), (5, 5))
    events = core.step(0)  # cima: parede
    assert events["wall"] and core.pos == (1, 1)
    assert core.steps == 1 and core.wall_bumps == 1
    events = core.step(1)  # direita: livre
    assert not events["wall"] and core.pos == (1, 2)
    assert core.steps == 2


def test_success_and_truncation():
    core, _ = _open_arena(7, (1, 1), (1, 5), max_steps=6)
    for _ in range(4):
        events = core.step(1)
    assert events["success"] and core.done and not core.truncated
    assert core.steps == 4

    core2, _ = _open_arena(7, (1, 1), (5, 5), max_steps=5)
    for _ in range(5):
        events = core2.step(1)
    assert events["truncated"] and core2.done and not core2.success


def test_max_steps_helper():
    assert max_steps_for(10, 10, 100) == 100
    assert max_steps_for(20, 10, 100) == 200
    assert max_steps_for(0, 10, 50) == 50


def test_observation_shapes_identical_across_sizes():
    shapes = []
    for size in (7, 61):
        center = size // 2
        core, _ = _open_arena(size, (center, center), (center, center + 2))
        obs = build_observation(core, 3)
        shapes.append((obs["window"].shape, obs["vec"].shape, obs["mask"].shape))
        assert obs["window"].shape == (3, 7, 7)
        assert obs["vec"].shape == (7,)
        assert obs["mask"].shape == (4,)
    assert shapes[0] == shapes[1]


def test_observation_equal_when_local_view_is_equal():
    """Mesma janela local e mesma relação com a saída => observação idêntica."""
    observations = []
    for size in (9, 61):
        center = size // 2
        core, _ = _open_arena(size, (center, center), (center, center + 2))
        observations.append(build_observation(core, 3))
    assert np.allclose(observations[0]["window"], observations[1]["window"])
    assert np.allclose(observations[0]["vec"], observations[1]["vec"])


def test_observation_has_no_absolute_info_and_goal_marker():
    core, _ = _open_arena(21, (10, 10), (10, 12))
    obs = build_observation(core, 3)
    assert obs["window"][2].sum() == 1.0
    assert obs["window"][0].sum() == 0.0  # janela totalmente livre
    assert obs["vec"][2] > 0

    core2, _ = _open_arena(21, (10, 10), (10, 17))  # saída fora da janela
    obs2 = build_observation(core2, 3)
    assert obs2["window"][2].sum() == 0.0


def test_observation_last_action_one_hot():
    core, _ = _open_arena(7, (3, 3), (1, 3))
    core.step(0)
    obs = build_observation(core, 3)
    assert obs["vec"][3:].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert obs["vec"][0] < 0  # saída acima


def test_observation_v2_memory_and_log_visits():
    core, _ = _open_arena(21, (10, 10), (10, 18))
    obs = build_observation(core, 3, 2, 10)
    assert obs["window"].shape == (3, 7, 7)
    assert obs["memory"].shape == (3, 21, 21)
    assert obs["memory"][2].sum() > 0  # há células ainda desconhecidas
    center = obs["window"][1, 3, 3]
    assert 0.0 < center < 1.0  # visitas em escala log, sem saturar em 4
    for _ in range(12):
        core.step(1)
        core.step(3)
    obs2 = build_observation(core, 3, 2, 10)
    assert obs2["window"][1, 3, 3] < 1.0
    assert obs2["window"][1, 3, 3] >= center


def test_observation_v2_does_not_leak_unseen_walls():
    core, grid = _open_arena(21, (10, 10), (10, 18))
    before = build_observation(core, 3, 2, 10)
    grid[10, 15] = 1  # parede distante, nunca vista pelo agente
    after = build_observation(core, 3, 2, 10)
    for key in ("window", "vec", "mask", "memory"):
        assert np.array_equal(before[key], after[key])


def _reference_observation(core, radius, version, memory_radius):
    """Implementação de referência (laços) usada só no teste de equivalência."""
    size = core.grid.shape[0]
    side = 2 * radius + 1
    window = np.zeros((3, side, side), dtype=np.float32)
    r0, c0 = core.pos
    goal_r, goal_c = core.goal
    for i in range(side):
        for j in range(side):
            r, c = r0 - radius + i, c0 - radius + j
            if not (0 <= r < size and 0 <= c < size):
                window[0, i, j] = 1.0
                continue
            if core.grid[r, c] != 0:
                window[0, i, j] = 1.0
            count = int(core.visits[r, c])
            window[1, i, j] = (min(math.log1p(count) / math.log1p(16), 1.0)
                               if version >= 2 else min(count, 4) / 4.0)
            if (r, c) == (goal_r, goal_c):
                window[2, i, j] = 1.0
    memory = None
    if version >= 2:
        mside = 2 * memory_radius + 1
        memory = np.zeros((3, mside, mside), dtype=np.float32)
        for i in range(mside):
            for j in range(mside):
                r, c = r0 - memory_radius + i, c0 - memory_radius + j
                if not (0 <= r < size and 0 <= c < size):
                    memory[0, i, j] = 1.0
                    continue
                if core.seen_wall[r, c]:
                    memory[0, i, j] = 1.0
                memory[1, i, j] = min(
                    math.log1p(int(core.visits[r, c])) / math.log1p(16), 1.0)
                if not core.seen[r, c]:
                    memory[2, i, j] = 1.0
    return window, memory


@pytest.mark.parametrize("size,start", [(7, (1, 1)), (21, (10, 10)),
                                        (61, (30, 30))])
def test_vectorized_observation_matches_reference(size, start):
    core, _ = _open_arena(size, start, (size - 2, size - 2))
    rng = np.random.default_rng(0)
    for _ in range(20):
        for version in (1, 2):
            obs = build_observation(core, 3, version, 10)
            window, memory = _reference_observation(core, 3, version, 10)
            assert np.allclose(obs["window"], window, atol=1e-6)
            if version >= 2:
                assert np.allclose(obs["memory"], memory, atol=1e-6)
        core.step(int(rng.integers(4)))
        if core.done:
            core.reset()


def test_valid_actions_and_masked_random_has_no_wall_bumps():
    core, grid = _open_arena(7, (1, 1), (5, 5))
    assert core.valid_actions().tolist() == [False, True, True, False]
    core.step(1)
    assert core.valid_actions().tolist() == [False, True, True, True]

    class MaskedRandom:
        def __init__(self, seed=0):
            self.rng = np.random.default_rng(seed)

        def act(self, obs, deterministic=True):
            out = []
            for mask in obs["mask"]:
                valid = np.flatnonzero(mask > 0.5)
                out.append(int(self.rng.choice(valid)))
            return np.asarray(out)

    cfg = load_config()
    specs = [make_preset_maze(cfg, 7, "hard", seed)
             for seed in range(1000)]
    records = BatchRunner(MaskedRandom(), 3, 4, 40).run(specs)
    assert len(records) == 1000
    assert all(record.wall_bumps == 0 for record in records)


def test_reward_calculator():
    grid = np.ones((7, 7), dtype=np.int8)
    grid[1:6, 1:6] = 0
    cfg = load_config().env
    dist = bfs_distances(grid, (5, 5))  # distância até a saída
    calc = RewardCalculator(cfg, dist, gamma=0.99)
    success = {"success": True, "wall": False, "revisit": False}
    assert calc.compute(success, (5, 5), (5, 5)) == pytest.approx(1.0 - 0.005)
    wall = {"success": False, "wall": True, "revisit": False}
    expected = -0.005 - 0.02 + 0.99 * (-0.02 * 4) - (-0.02 * 4)
    assert calc.compute(wall, (3, 3), (3, 3)) == pytest.approx(expected)
    approach = {"success": False, "wall": False, "revisit": False}
    r = calc.compute(approach, (4, 5), (5, 5))
    assert r > 0  # shaping positivo ao se aproximar

    cfg.rewards.novelty = 0.5
    novelty = calc.compute(approach, (4, 5), (4, 4))
    cfg.rewards.novelty = 0.0
    baseline = calc.compute(approach, (4, 5), (4, 4))
    assert novelty - baseline == pytest.approx(0.5)
    revisit = {"success": False, "wall": False, "revisit": True}
    assert calc.compute(revisit, (4, 5), (4, 4)) < novelty


def test_gym_env_deterministic_and_solvable():
    cfg = load_config("ppo", "smoke.yaml")
    env1 = MazeGymEnv(cfg, seed=5)
    env2 = MazeGymEnv(cfg, seed=5)
    obs1, info1 = env1.reset(seed=5)
    obs2, info2 = env2.reset(seed=5)
    assert info1["seed"] == info2["seed"]
    assert np.allclose(obs1["window"], obs2["window"])
    assert np.allclose(obs1["vec"], obs2["vec"])
    assert np.allclose(obs1["memory"], obs2["memory"])

    dist_goal = bfs_distances(env1.spec.grid, env1.spec.goal)
    step = 0
    while not env1.core.done and step < 500:
        action = optimal_action(dist_goal, env1.core.pos)
        obs, reward, terminated, truncated, info = env1.step(action)
        step += 1
        assert obs["window"].shape == (3, 7, 7)
    assert terminated and info["success"]
    assert reward >= 1.0 - 0.01


class _RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, deterministic=True):
        n = obs["window"].shape[0]
        return self.rng.integers(0, 4, size=n)


class _ExpertPolicy:
    def act(self, obs, deterministic=True):  # pragma: no cover - usa act_batch
        raise NotImplementedError

    def act_batch(self, cores, dist_maps):
        return [optimal_action(d, c.pos) for c, d in zip(cores, dist_maps)]


def test_batch_runner_random_and_expert():
    cfg = load_config()
    sampler = MazeSampler(cfg, np.random.default_rng(3))
    specs = [sampler.sample() for _ in range(3)]
    records = BatchRunner(_RandomPolicy(), 3, 4, 50).run(specs)
    assert len(records) == 3
    for rec in records:
        assert rec.steps <= max_steps_for(rec.optimal_length, 4, 50)
        assert set(rec.structural) >= {"dead_end_density", "trap_score", "loop_count"}

    expert_records = BatchRunner(_ExpertPolicy(), 3, 10, 100).run(specs)
    assert all(rec.success for rec in expert_records)
    assert all(rec.steps == rec.optimal_length for rec in expert_records)
