"""Coleta de demonstrações e buffer de dados para imitação."""

from dataclasses import dataclass

import numpy as np

from dedalo.config.schema import Config
from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.observation import build_observation
from dedalo.maze.curriculum import MazeSampler
from dedalo.maze.generator import generate_maze
from dedalo.maze.solver import bfs_distances, optimal_action
from dedalo.maze.spec import MazeSpec
from dedalo.maze.start_goal import choose_start_goal
from dedalo.maze.transforms import all_symmetries


@dataclass
class DemoChunk:
    windows: np.ndarray   # (T, 3, side, side) uint8 (canal 1 em níveis 0..4)
    vecs: np.ndarray      # (T, 7) float32
    labels: np.ndarray    # (T,) int64


class DemoDataset:
    """Amostras em chunks compactos; observações são desquantizadas no batch."""

    def __init__(self, radius: int):
        self.radius = int(radius)
        self.chunks: list[DemoChunk] = []
        self.total = 0
        self._starts = np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        return self.total

    def add_chunk(self, chunk: DemoChunk) -> None:
        if len(chunk.labels) == 0:
            return
        self.chunks.append(chunk)
        self.total += len(chunk.labels)
        self._starts = np.cumsum([0] + [len(c.labels) for c in self.chunks])

    def truncate(self, max_samples: int) -> None:
        """Descarta amostras antigas até caber em max_samples."""
        while self.total > max_samples and self.chunks:
            excess = self.total - max_samples
            first = self.chunks[0]
            if len(first.labels) <= excess:
                self.chunks.pop(0)
                self.total -= len(first.labels)
            else:
                keep = len(first.labels) - excess
                self.chunks[0] = DemoChunk(first.windows[-keep:],
                                           first.vecs[-keep:],
                                           first.labels[-keep:])
                self.total = max_samples
        self._starts = np.cumsum([0] + [len(c.labels) for c in self.chunks])

    def sample_batch(self, batch_size: int, rng: np.random.Generator):
        indices = rng.integers(0, self.total, size=batch_size)
        chunk_ids = np.searchsorted(self._starts, indices, side="right") - 1
        offsets = indices - self._starts[chunk_ids]
        side = 2 * self.radius + 1
        windows = np.empty((batch_size, 3, side, side), dtype=np.float32)
        vecs = np.empty((batch_size, 7), dtype=np.float32)
        labels = np.empty(batch_size, dtype=np.int64)
        for cid in np.unique(chunk_ids):
            mask = chunk_ids == cid
            chunk = self.chunks[int(cid)]
            windows[mask] = chunk.windows[offsets[mask]]
            vecs[mask] = chunk.vecs[offsets[mask]]
            labels[mask] = chunk.labels[offsets[mask]]
        windows[:, 1] /= 4.0
        masks = np.ones((batch_size, 4), dtype=np.float32)
        center = self.radius
        for action, (dr, dc) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
            masks[:, action] = (windows[:, 0, center + dr, center + dc] <= 0.5)
        return {"window": windows, "vec": vecs, "mask": masks}, labels


def quantize_observation(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    window = np.empty_like(obs["window"], dtype=np.uint8)
    window[0] = obs["window"][0] > 0.5
    window[1] = np.rint(obs["window"][1] * 4.0).astype(np.uint8)
    window[2] = obs["window"][2] > 0.5
    return window, obs["vec"].astype(np.float32)


def collect_expert_episode(spec: MazeSpec, cfg: Config, rng: np.random.Generator,
                           noise_eps: float = 0.0,
                           steps_factor: float | None = None,
                           ) -> tuple[list, list, list]:
    """Executa o especialista (com ruído na execução, não no rótulo)."""
    dist_start = bfs_distances(spec.grid, spec.start)
    optimal = int(dist_start[spec.goal])
    dist_goal = bfs_distances(spec.grid, spec.goal)
    factor = cfg.env.steps_factor if steps_factor is None else steps_factor
    core = MazeEnvCore(spec.grid, spec.start, spec.goal,
                       max_steps_for(optimal, factor, cfg.env.min_steps))
    windows, vecs, labels = [], [], []
    while not core.done:
        obs = build_observation(core, cfg.env.window_radius)
        label = optimal_action(dist_goal, core.pos, rng)
        if label < 0:
            break
        window, vec = quantize_observation(obs)
        windows.append(window)
        vecs.append(vec)
        labels.append(label)
        action = int(rng.integers(4)) if rng.random() < noise_eps else label
        core.step(action)
    return windows, vecs, labels


def collect_expert_maze(spec: MazeSpec, cfg: Config, rng: np.random.Generator,
                        noise_eps: float, augment: bool) -> DemoChunk:
    windows, vecs, labels = [], [], []
    variants = (all_symmetries(spec.grid, spec.start, spec.goal)
                if augment else [(spec.grid, spec.start, spec.goal, None)])
    for grid, start, goal, _action_map in variants:
        variant = MazeSpec(grid=grid, start=start, goal=goal, size=spec.size,
                           algorithm=spec.algorithm, braid=spec.braid,
                           open_walls=spec.open_walls, seed=spec.seed,
                           preset=spec.preset)
        w, v, lab = collect_expert_episode(variant, cfg, rng, noise_eps)
        windows.extend(w)
        vecs.extend(v)
        labels.extend(lab)
    if not labels:
        side = 2 * cfg.env.window_radius + 1
        return DemoChunk(np.zeros((0, 3, side, side), np.uint8),
                         np.zeros((0, 7), np.float32), np.zeros(0, np.int64))
    return DemoChunk(np.stack(windows), np.stack(vecs),
                     np.asarray(labels, dtype=np.int64))


def collect_expert_dataset(cfg: Config, n_mazes: int, rng: np.random.Generator,
                           noise_eps: float, augment: bool,
                           tracker=None) -> DemoDataset:
    dataset = DemoDataset(cfg.env.window_radius)
    sampler = MazeSampler(cfg, rng)
    step = max(1, n_mazes // 10)
    for index in range(n_mazes):
        spec = sampler.sample()
        dataset.add_chunk(collect_expert_maze(spec, cfg, rng, noise_eps, augment))
        if tracker is not None and (index + 1) % step == 0:
            tracker.echo(f"coleta: {index + 1}/{n_mazes} labirintos, "
                         f"{len(dataset)} amostras")
    return dataset
