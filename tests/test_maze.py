import numpy as np
import pytest

from dedalo.config.loader import load_config
from dedalo.maze.curriculum import MazeSampler, stage_sizes
from dedalo.maze.generator import MazeError, generate_maze
from dedalo.maze.metrics import structural_metrics
from dedalo.maze.solver import (
    ACTIONS,
    best_actions,
    bfs_distances,
    optimal_action,
    optimal_path,
)
from dedalo.maze.start_goal import choose_start_goal
from dedalo.maze.transforms import map_point, transform


def _first_free(grid):
    r, c = np.argwhere(grid == 0)[0]
    return int(r), int(c)


def test_border_solid_and_connected():
    for size in (7, 11, 21):
        for algo in ("dfs", "prim"):
            grid = generate_maze(size, algo, 0.0, 0.0, seed=size)
            assert (grid[0, :] == 1).all() and (grid[-1, :] == 1).all()
            assert (grid[:, 0] == 1).all() and (grid[:, -1] == 1).all()
            dist = bfs_distances(grid, _first_free(grid))
            assert (dist[grid == 0] >= 0).all()


def test_deterministic_by_seed():
    a = generate_maze(15, "dfs", 0.3, 0.1, seed=42)
    b = generate_maze(15, "dfs", 0.3, 0.1, seed=42)
    c = generate_maze(15, "dfs", 0.3, 0.1, seed=43)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_perfect_maze_has_no_loops():
    for size in (7, 11, 21):
        for algo in ("dfs", "prim"):
            grid = generate_maze(size, algo, 0.0, 0.0, seed=5)
            start, goal, _ = choose_start_goal(grid, 0.5, np.random.default_rng(1))
            assert structural_metrics(grid, start, goal)["loop_count"] == 0


def test_braid_creates_loops():
    grid = generate_maze(21, "dfs", 1.0, 0.0, seed=7)
    start, goal, _ = choose_start_goal(grid, 0.5, np.random.default_rng(1))
    assert structural_metrics(grid, start, goal)["loop_count"] > 0


def test_invalid_params():
    with pytest.raises(MazeError):
        generate_maze(10, "dfs")
    with pytest.raises(MazeError):
        generate_maze(11, "kruskal")
    with pytest.raises(MazeError):
        generate_maze(11, "dfs", braid=2.0)


def test_start_goal_min_distance():
    for seed in range(5):
        grid = generate_maze(21, "dfs", 0.3, 0.0, seed=seed)
        start, goal, dist = choose_start_goal(grid, 0.6, np.random.default_rng(seed))
        assert grid[start] == 0 and grid[goal] == 0
        max_dist = int(dist[dist >= 0].max())
        assert int(dist[goal]) >= 0.6 * max_dist


def test_bfs_known_maze():
    grid = np.ones((7, 7), dtype=np.int8)
    grid[1, 1:6] = 0
    grid[1:6, 5] = 0
    start, goal = (1, 1), (5, 5)
    dist = bfs_distances(grid, start)
    assert int(dist[goal]) == 8
    path = optimal_path(dist, start, goal)
    assert path[0] == start and path[-1] == goal and len(path) == 9
    dist_goal = bfs_distances(grid, goal)
    assert optimal_action(dist_goal, (1, 3)) == 1   # direita
    assert optimal_action(dist_goal, (4, 5)) == 2   # baixo
    metrics = structural_metrics(grid, start, goal)
    assert metrics["optimal_length"] == 8
    assert metrics["loop_count"] == 0
    assert metrics["detour_ratio"] == pytest.approx(1.0)
    assert metrics["trap_score"] == 0.0


def test_optimal_action_always_reduces_distance():
    grid = generate_maze(15, "prim", 0.25, 0.0, seed=3)
    start, goal, _ = choose_start_goal(grid, 0.6, np.random.default_rng(3))
    dist_goal = bfs_distances(grid, goal)
    for r, c in np.argwhere(grid == 0):
        pos = (int(r), int(c))
        if pos == goal:
            continue
        action = optimal_action(dist_goal, pos)
        assert action >= 0
        dr, dc = ACTIONS[action]
        assert dist_goal[r + dr, c + dc] == dist_goal[r, c] - 1


def test_symmetry_equivariance_of_expert():
    grid = generate_maze(11, "dfs", 0.2, 0.0, seed=9)
    start, goal, dist = choose_start_goal(grid, 0.6, np.random.default_rng(9))
    dist_goal = bfs_distances(grid, goal)
    size = grid.shape[0]
    for mirror in (False, True):
        for rotations in range(4):
            g2, s2, goal2, amap = transform(grid, start, goal, rotations, mirror)
            dist2 = bfs_distances(g2, goal2)
            assert int(dist2[s2]) == int(dist_goal[start])
            for r, c in np.argwhere(grid == 0):
                pos = (int(r), int(c))
                if pos == goal:
                    continue
                pos2 = map_point(pos, size, rotations, mirror)
                original = set(best_actions(grid, pos, dist_goal))
                transformed = set(best_actions(g2, pos2, dist2))
                assert transformed == {amap[a] for a in original}


def test_structural_metrics_sane():
    grid = generate_maze(21, "prim", 0.1, 0.05, seed=11)
    start, goal, _ = choose_start_goal(grid, 0.6, np.random.default_rng(11))
    m = structural_metrics(grid, start, goal)
    assert 0.0 <= m["dead_end_density"] <= 1.0
    assert 0.0 <= m["trap_score"] <= 1.0
    assert m["optimal_length"] > 0
    assert m["detour_ratio"] >= 1.0
    assert m["loop_count"] >= 0
    assert m["free_cells"] == int((grid == 0).sum())


def test_curriculum_advances_and_disables():
    cfg = load_config("bc", overrides=["curriculum.enabled=true",
                                       "curriculum.stages=[[9], [11]]",
                                       "curriculum.advance_threshold=0.5"])
    sampler = MazeSampler(cfg, np.random.default_rng(0), window=5)
    assert stage_sizes(cfg, 0) == [9]
    spec = sampler.sample()
    assert spec.size == 9
    advanced = [sampler.record_success(True) for _ in range(5)]
    assert advanced[-1] is True
    assert sampler.stage == 1
    assert sampler.sample().size == 11

    cfg_off = load_config("bc", overrides=["curriculum.enabled=false"])
    sampler_off = MazeSampler(cfg_off, np.random.default_rng(0), window=5)
    for _ in range(20):
        assert sampler_off.record_success(True) is False
    assert sampler_off.stage == 0
