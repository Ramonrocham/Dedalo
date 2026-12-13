"""Coleta de demonstrações e buffer de dados para imitação."""

import zlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from dedalo.config.schema import Config
from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.observation import build_observation
from dedalo.maze.curriculum import MazeSampler
from dedalo.maze.solver import best_actions, bfs_distances
from dedalo.maze.spec import MazeSpec
from dedalo.maze.transforms import all_symmetries

_MEMORY_CACHE_CHUNKS = 8


@dataclass
class DemoChunk:
    windows: np.ndarray   # (T, 3, side, side) uint8 (canal 1 quantizado)
    vecs: np.ndarray      # (T, 7) float32
    labels: np.ndarray    # (T,) int64
    memories: bytes | None = None
    targets: np.ndarray | None = None  # (T, 4) uint8 com ações ótimas empatadas


def pack_memory(memory: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(memory, dtype=np.uint8)
    return zlib.compress(raw.tobytes(), level=6)


def unpack_memory(blob: bytes, count: int, radius: int) -> np.ndarray:
    side = 2 * int(radius) + 1
    raw = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
    return raw.reshape(count, 3, side, side)


class DemoDataset:
    """Amostras em chunks compactos; observações são desquantizadas no batch."""

    def __init__(self, radius: int, obs_version: int = 1,
                 memory_radius: int = 10):
        self.radius = int(radius)
        self.obs_version = int(obs_version)
        self.memory_radius = int(memory_radius)
        self.chunks: list[DemoChunk] = []
        self.total = 0
        self._starts = np.zeros(0, dtype=np.int64)
        self._cache: OrderedDict[int, tuple[DemoChunk, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return self.total

    def add_chunk(self, chunk: DemoChunk) -> None:
        if len(chunk.labels) == 0:
            return
        if self.obs_version >= 2 and chunk.memories is None:
            raise ValueError("Dataset v2 exige chunks com memória comprimida.")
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
                memories = None
                if first.memories is not None:
                    full = unpack_memory(first.memories, len(first.labels),
                                         self.memory_radius)
                    memories = pack_memory(full[-keep:])
                targets = (first.targets[-keep:]
                           if first.targets is not None else None)
                self.chunks[0] = DemoChunk(first.windows[-keep:],
                                           first.vecs[-keep:],
                                           first.labels[-keep:], memories,
                                           targets)
                self.total = max_samples
        self._cache.clear()
        self._starts = np.cumsum([0] + [len(c.labels) for c in self.chunks])

    def _memory_for(self, chunk_id: int) -> np.ndarray:
        chunk = self.chunks[chunk_id]
        entry = self._cache.get(id(chunk))
        if entry is not None and entry[0] is chunk:
            self._cache.move_to_end(id(chunk))
            return entry[1]
        memory = unpack_memory(chunk.memories, len(chunk.labels),
                               self.memory_radius)
        self._cache[id(chunk)] = (chunk, memory)
        while len(self._cache) > _MEMORY_CACHE_CHUNKS:
            self._cache.popitem(last=False)
        return memory

    def _sample_indices(self, batch_size: int, rng: np.random.Generator,
                        chunk_weights: np.ndarray | None):
        if chunk_weights is None:
            indices = rng.integers(0, self.total, size=batch_size)
            chunk_ids = np.searchsorted(self._starts, indices, side="right") - 1
            return chunk_ids, indices - self._starts[chunk_ids]
        sizes = np.asarray([len(chunk.labels) for chunk in self.chunks],
                           dtype=np.float64)
        weights = np.asarray(chunk_weights, dtype=np.float64) * sizes
        if weights.sum() <= 0:
            weights = sizes
        probabilities = weights / weights.sum()
        chunk_ids = rng.choice(len(self.chunks), size=batch_size,
                               p=probabilities)
        offsets = np.asarray(
            [rng.integers(0, int(sizes[cid])) for cid in chunk_ids],
            dtype=np.int64)
        return chunk_ids, offsets

    def _masks_from_windows(self, windows: np.ndarray) -> np.ndarray:
        masks = np.ones((len(windows), 4), dtype=np.float32)
        center = self.radius
        for action, (dr, dc) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
            masks[:, action] = (windows[:, 0, center + dr, center + dc] <= 0.5)
        return masks

    def sample_batch(self, batch_size: int, rng: np.random.Generator,
                     chunk_weights: np.ndarray | None = None):
        chunk_ids, offsets = self._sample_indices(batch_size, rng, chunk_weights)
        side = 2 * self.radius + 1
        windows = np.empty((batch_size, 3, side, side), dtype=np.float32)
        vecs = np.empty((batch_size, 7), dtype=np.float32)
        labels = np.empty(batch_size, dtype=np.int64)
        memory = None
        if self.obs_version >= 2:
            mside = 2 * self.memory_radius + 1
            memory = np.zeros((batch_size, 3, mside, mside), dtype=np.float32)
        has_targets = any(chunk.targets is not None for chunk in self.chunks)
        targets = (np.zeros((batch_size, 4), dtype=np.float32)
                   if has_targets else None)
        for cid in np.unique(chunk_ids):
            selected = chunk_ids == cid
            chunk = self.chunks[int(cid)]
            windows[selected] = chunk.windows[offsets[selected]]
            vecs[selected] = chunk.vecs[offsets[selected]]
            labels[selected] = chunk.labels[offsets[selected]]
            if memory is not None:
                memory[selected] = (self._memory_for(int(cid))[offsets[selected]]
                                    / 255.0)
            if targets is not None and chunk.targets is not None:
                targets[selected] = chunk.targets[offsets[selected]]
        windows[:, 1] /= 255.0 if self.obs_version >= 2 else 4.0
        obs = {"window": windows, "vec": vecs,
               "mask": self._masks_from_windows(windows)}
        if memory is not None:
            obs["memory"] = memory
        if targets is not None:
            obs["targets"] = targets / np.maximum(targets.sum(axis=1,
                                                              keepdims=True), 1.0)
        return obs, labels


def quantize_observation(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    window = np.empty_like(obs["window"], dtype=np.uint8)
    window[0] = obs["window"][0] > 0.5
    scale = 255.0 if "memory" in obs else 4.0
    window[1] = np.rint(obs["window"][1] * scale).astype(np.uint8)
    window[2] = obs["window"][2] > 0.5
    memory = None
    if "memory" in obs:
        memory = np.rint(obs["memory"] * 255.0).astype(np.uint8)
    return window, obs["vec"].astype(np.float32), memory


def collect_expert_episode(spec: MazeSpec, cfg: Config, rng: np.random.Generator,
                           noise_eps: float = 0.0,
                           steps_factor: float | None = None,
                           ) -> tuple[list, list, list, list | None, list]:
    """Executa o especialista (com ruído na execução, não no rótulo)."""
    dist_start = bfs_distances(spec.grid, spec.start)
    optimal = int(dist_start[spec.goal])
    dist_goal = bfs_distances(spec.grid, spec.goal)
    factor = cfg.env.steps_factor if steps_factor is None else steps_factor
    core = MazeEnvCore(spec.grid, spec.start, spec.goal,
                       max_steps_for(optimal, factor, cfg.env.min_steps))
    windows, vecs, labels, memories, targets = [], [], [], [], []
    while not core.done:
        obs = build_observation(core, cfg.env.window_radius, cfg.obs.version,
                                cfg.obs.memory_radius)
        options = best_actions(None, core.pos, dist_goal)
        if not options:
            break
        target = np.zeros(4, dtype=np.uint8)
        target[options] = 1
        label = int(options[int(rng.integers(len(options)))])
        window, vec, memory = quantize_observation(obs)
        windows.append(window)
        vecs.append(vec)
        labels.append(label)
        targets.append(target)
        if memory is not None:
            memories.append(memory)
        action = int(rng.integers(4)) if rng.random() < noise_eps else label
        core.step(action)
    return (windows, vecs, labels,
            memories if cfg.obs.version >= 2 else None, targets)


def collect_expert_maze(spec: MazeSpec, cfg: Config, rng: np.random.Generator,
                        noise_eps: float, augment: bool) -> DemoChunk:
    windows, vecs, labels, memories, targets = [], [], [], [], []
    variants = (all_symmetries(spec.grid, spec.start, spec.goal)
                if augment else [(spec.grid, spec.start, spec.goal, None)])
    for grid, start, goal, _action_map in variants:
        variant = MazeSpec(grid=grid, start=start, goal=goal, size=spec.size,
                           algorithm=spec.algorithm, braid=spec.braid,
                           open_walls=spec.open_walls, seed=spec.seed,
                           preset=spec.preset)
        w, v, lab, mem, tgt = collect_expert_episode(variant, cfg, rng,
                                                     noise_eps)
        windows.extend(w)
        vecs.extend(v)
        labels.extend(lab)
        targets.extend(tgt)
        if mem is not None:
            memories.extend(mem)
    if not labels:
        side = 2 * cfg.env.window_radius + 1
        empty = DemoChunk(np.zeros((0, 3, side, side), np.uint8),
                          np.zeros((0, 7), np.float32), np.zeros(0, np.int64),
                          targets=np.zeros((0, 4), np.uint8))
        if cfg.obs.version >= 2:
            mside = 2 * cfg.obs.memory_radius + 1
            empty.memories = pack_memory(np.zeros((0, 3, mside, mside), np.uint8))
        return empty
    memories_blob = (pack_memory(np.stack(memories))
                     if cfg.obs.version >= 2 else None)
    return DemoChunk(np.stack(windows), np.stack(vecs),
                     np.asarray(labels, dtype=np.int64), memories_blob,
                     np.stack(targets))


def collect_expert_dataset(cfg: Config, n_mazes: int, rng: np.random.Generator,
                           noise_eps: float, augment: bool,
                           tracker=None, deadline=None) -> DemoDataset:
    dataset = DemoDataset(cfg.env.window_radius, cfg.obs.version,
                          cfg.obs.memory_radius)
    sampler = MazeSampler(cfg, rng)
    step = max(1, n_mazes // 10)
    for index in range(n_mazes):
        if deadline is not None and deadline.expired():
            if tracker is not None:
                tracker.echo(f"coleta interrompida pelo orçamento em "
                             f"{index}/{n_mazes} labirintos")
            break
        spec = sampler.sample()
        dataset.add_chunk(collect_expert_maze(spec, cfg, rng, noise_eps, augment))
        if tracker is not None and (index + 1) % step == 0:
            tracker.echo(f"coleta: {index + 1}/{n_mazes} labirintos, "
                         f"{len(dataset)} amostras")
    return dataset
