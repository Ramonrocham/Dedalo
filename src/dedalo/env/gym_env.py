"""Wrapper gymnasium do MazeEnvCore, usado pelo PPO."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from dedalo.config.schema import Config
from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.observation import build_observation, observation_shapes
from dedalo.env.rewards import RewardCalculator
from dedalo.maze.curriculum import sample_training_maze
from dedalo.maze.solver import bfs_distances


class MazeGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Config, seed: int = 0, stage_value=None,
                 gamma: float = 0.99):
        super().__init__()
        self.cfg = cfg
        self.radius = cfg.env.window_radius
        shapes = observation_shapes(self.radius, cfg.obs.version,
                                    cfg.obs.memory_radius)
        low = {"window": -2.0, "vec": -2.0, "mask": 0.0, "memory": 0.0}
        high = {"window": 2.0, "vec": 2.0, "mask": 1.0, "memory": 1.0}
        self.observation_space = spaces.Dict({
            key: spaces.Box(low[key], high[key], shape=shape, dtype=np.float32)
            for key, shape in shapes.items()
        })
        self.action_space = spaces.Discrete(4)
        self.stage_value = stage_value
        self.gamma = gamma
        self._base_seed = int(seed)
        self._episode = 0
        self.spec = None
        self.core = None

    def _sample_stage(self) -> int:
        return int(self.stage_value.value) if self.stage_value is not None else 0

    def action_masks(self) -> np.ndarray:
        """Máscara usada pelo MaskablePPO; chamada depois do reset."""
        if self.core is None:
            return np.ones(4, dtype=bool)
        return self.core.valid_actions()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._base_seed = int(seed)
        rng = np.random.default_rng(self._base_seed * 1_000_003 + self._episode)
        self._episode += 1
        spec = sample_training_maze(self.cfg, rng, self._sample_stage())
        dist_start = bfs_distances(spec.grid, spec.start)
        optimal = int(dist_start[spec.goal])
        self._optimal = optimal
        self.spec = spec
        self.core = MazeEnvCore(spec.grid, spec.start, spec.goal,
                                max_steps_for(optimal, self.cfg.env.steps_factor,
                                              self.cfg.env.min_steps))
        self._dist_goal = bfs_distances(spec.grid, spec.goal)
        self._reward = RewardCalculator(self.cfg.env, self._dist_goal, self.gamma)
        obs = self._observation()
        info = {"size": spec.size, "optimal_length": optimal, "seed": spec.seed}
        return obs, info

    def _observation(self) -> dict[str, np.ndarray]:
        return build_observation(self.core, self.radius, self.cfg.obs.version,
                                 self.cfg.obs.memory_radius)

    def step(self, action):
        before = self.core.pos
        events = self.core.step(int(action))
        reward = self._reward.compute(events, before, self.core.pos)
        terminated = bool(events["success"])
        truncated = bool(events["truncated"])
        info = {
            "success": terminated,
            "truncated": truncated,
            "steps": self.core.steps,
            "revisit": bool(events["revisit"]),
            "wall": bool(events["wall"]),
            "size": self.spec.size,
            "optimal_length": self._optimal,
            "seed": self.spec.seed,
        }
        return (self._observation(), reward, terminated, truncated, info)
