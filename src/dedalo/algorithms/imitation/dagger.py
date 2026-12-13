"""DAgger: iterativamente visitar estados da política e rotulá-los com o BFS."""

import numpy as np

from dedalo.algorithms.base import Algorithm
from dedalo.algorithms.common import PercentCheckpoints
from dedalo.algorithms.imitation.dataset import (
    DemoChunk,
    DemoDataset,
    collect_expert_dataset,
    pack_memory,
    quantize_observation,
)
from dedalo.algorithms.imitation.trainer import train_epochs
from dedalo.env.core import MazeEnvCore, max_steps_for
from dedalo.env.observation import build_observation
from dedalo.maze.curriculum import MazeSampler
from dedalo.maze.solver import best_actions, bfs_distances


def _empty_chunk(cfg) -> DemoChunk:
    radius = cfg.env.window_radius
    side = 2 * radius + 1
    chunk = DemoChunk(np.zeros((0, 3, side, side), np.uint8),
                      np.zeros((0, 7), np.float32), np.zeros(0, np.int64),
                      targets=np.zeros((0, 4), np.uint8))
    if cfg.obs.version >= 2:
        mside = 2 * cfg.obs.memory_radius + 1
        chunk.memories = pack_memory(np.zeros((0, 3, mside, mside), np.uint8))
    return chunk


def _expert_target(dist_goal, pos, rng):
    options = best_actions(None, pos, dist_goal)
    if not options:
        return None, -1
    target = np.zeros(4, dtype=np.uint8)
    target[options] = 1
    label = int(options[int(rng.integers(len(options)))])
    return target, label


def _make_chunks(cfg, windows, vecs, labels, targets, memories):
    chunks = []
    for index in range(len(labels)):
        if not labels[index]:
            chunks.append(_empty_chunk(cfg))
            continue
        blob = (pack_memory(np.stack(memories[index]))
                if cfg.obs.version >= 2 else None)
        chunks.append(DemoChunk(
            np.stack(windows[index]), np.stack(vecs[index]),
            np.asarray(labels[index], dtype=np.int64), blob,
            np.stack(targets[index])))
    return chunks


def _prepare_cores(specs, cfg, steps_factor: float):
    cores, dist_goals = [], []
    for spec in specs:
        dist_start = bfs_distances(spec.grid, spec.start)
        optimal = int(dist_start[spec.goal])
        cores.append(MazeEnvCore(spec.grid, spec.start, spec.goal,
                                 max_steps_for(optimal, steps_factor,
                                               cfg.env.min_steps)))
        dist_goals.append(bfs_distances(spec.grid, spec.goal))
    return cores, dist_goals


def collect_rollouts(policy, specs, beta: float, cfg, rng,
                     steps_factor: float, deterministic: bool = True):
    """Episódios em lockstep misturando política e especialista."""
    radius = cfg.env.window_radius
    cores, dist_goals = _prepare_cores(specs, cfg, steps_factor)
    n = len(specs)
    windows = [[] for _ in range(n)]
    vecs = [[] for _ in range(n)]
    labels = [[] for _ in range(n)]
    targets = [[] for _ in range(n)]
    memories = [[] for _ in range(n)]
    successes = [False] * n
    steps = [0] * n
    matches = 0
    queries = 0
    active = list(range(n))
    while active:
        observations = [
            build_observation(cores[i], radius, cfg.obs.version,
                              cfg.obs.memory_radius)
            for i in active
        ]
        batch = {key: np.stack([o[key] for o in observations])
                 for key in observations[0]}
        actions = np.asarray(
            policy.act(batch, deterministic=deterministic)).reshape(-1)
        for k, idx in enumerate(active):
            target, label = _expert_target(dist_goals[idx], cores[idx].pos, rng)
            if target is None:
                successes[idx] = cores[idx].success
                cores[idx].done = True
                continue
            window, vec, memory = quantize_observation(observations[k])
            windows[idx].append(window)
            vecs[idx].append(vec)
            labels[idx].append(label)
            targets[idx].append(target)
            matches += int(int(actions[k]) == label)
            queries += 1
            if memory is not None:
                memories[idx].append(memory)
            action = label if rng.random() < beta else int(actions[k])
            cores[idx].step(action)
            steps[idx] += 1
            if cores[idx].done:
                successes[idx] = cores[idx].success
        active = [i for i in active if not cores[i].done]
    chunks = _make_chunks(cfg, windows, vecs, labels, targets, memories)
    agreement = matches / max(queries, 1)
    return chunks, successes, int(sum(steps)), agreement


class DAgger(Algorithm):
    name = "dagger"

    def _initial_bc(self, cfg_algo) -> DemoDataset | None:
        dataset = collect_expert_dataset(
            self.cfg, cfg_algo.init_bc_mazes, self.rng, 0.0, True,
            self.tracker, self.deadline)
        if len(dataset) == 0:
            self.stop_reason = "time_budget"
            self.tracker.event("empty_dataset", reason="time_budget")
            self.tracker.set_manifest(iterations_completed=0)
            self.tracker.save_checkpoint(self.policy, "final")
            return None
        train_epochs(self.policy, dataset, cfg_algo.init_bc_epochs,
                     cfg_algo.batch_size, cfg_algo.lr,
                     cfg_algo.weight_decay, self.rng, self.cfg.run.device)
        self.tracker.echo(f"BC inicial: {len(dataset)} amostras")
        return dataset

    def _train(self) -> None:
        cfg_algo = self.cfg.algo["dagger"]
        dataset = DemoDataset(self.cfg.env.window_radius, self.cfg.obs.version,
                              self.cfg.obs.memory_radius)
        if self.init_from is None:
            dataset = self._initial_bc(cfg_algo)
            if dataset is None:
                return
        sampler = MazeSampler(
            self.cfg, self.rng,
            on_advance=lambda stage: self.tracker.event(
                "curriculum_advance", stage=stage))
        state = {"beta": cfg_algo.beta0, "expert_queries": 0, "env_steps": 0,
                 "best": -1.0, "bad": 0, "iterations_done": 0}
        pct = PercentCheckpoints(self.tracker, cfg_algo.iterations)
        pct.maybe_save(self.policy, 0)
        for iteration in range(1, cfg_algo.iterations + 1):
            if self.deadline_hit():
                break
            self._run_iteration(dataset, sampler, cfg_algo, iteration, state,
                                pct)
            state["iterations_done"] = iteration
            if state["bad"] >= int(cfg_algo.patience):
                self.tracker.event("early_stop", iteration=iteration,
                                   best_val=state["best"])
                break
        self.dataset = dataset
        self.tracker.set_manifest(epochs_completed=state["iterations_done"],
                                  iterations_completed=state["iterations_done"])
        self.tracker.save_checkpoint(self.policy, "final")

    def _fit(self, dataset, cfg_algo) -> list[dict]:
        weights = None
        if cfg_algo.state_sampling == "recent" and len(dataset.chunks) > 0:
            weights = np.arange(1, len(dataset.chunks) + 1, dtype=np.float64)
        history: list[dict] = []
        train_epochs(self.policy, dataset, cfg_algo.epochs_per_iter,
                     cfg_algo.batch_size, cfg_algo.lr,
                     cfg_algo.weight_decay, self.rng, self.cfg.run.device,
                     on_epoch=lambda _e, stats: history.append(stats),
                     should_stop=lambda _stats: self.deadline_hit(),
                     chunk_weights=weights)
        return history

    def _maybe_validate(self, cfg_algo, iteration: int, state: dict) -> None:
        if not (cfg_algo.val_every_iteration
                and iteration % cfg_algo.val_every_iteration == 0):
            return
        metrics = self.tracker.maybe_validate(self.policy, iteration,
                                              force=True)
        if metrics is None:
            return
        success = float(metrics.get("val_success_overall", 0.0))
        if success > state["best"] + 1e-9:
            state["best"] = success
            state["bad"] = 0
        else:
            state["bad"] += 1

    def _run_iteration(self, dataset, sampler, cfg_algo, iteration: int,
                       state: dict, pct) -> None:
        specs = [sampler.sample() for _ in range(cfg_algo.episodes_per_iter)]
        deterministic = cfg_algo.rollout_sampling == "deterministic"
        chunks, successes, steps, agreement = collect_rollouts(
            self.policy, specs, state["beta"], self.cfg, self.rng,
            cfg_algo.rollout_steps_factor, deterministic)
        for chunk in chunks:
            dataset.add_chunk(chunk)
        dataset.truncate(cfg_algo.buffer_max)
        state["expert_queries"] += sum(len(c.labels) for c in chunks)
        state["env_steps"] += steps
        for success in successes:
            sampler.record_success(success)
        history = self._fit(dataset, cfg_algo)
        loss = float(np.mean([h["loss"] for h in history]))
        acc = float(np.mean([h["action_acc"] for h in history]))
        holdout = float(np.mean([h.get("holdout_acc", 0.0) for h in history]))
        rollout_success = float(np.mean(successes))
        self.tracker.log("train", iteration, iteration=iteration,
                         beta=state["beta"],
                         rollout_success=rollout_success,
                         on_policy_success=rollout_success,
                         expert_agreement=agreement,
                         state_sampling=cfg_algo.state_sampling,
                         buffer_size=len(dataset), loss=loss,
                         action_acc=acc, expert_queries=state["expert_queries"],
                         holdout_acc=holdout)
        self.tracker.set_manifest(samples_total=len(dataset),
                                  expert_queries_total=state["expert_queries"],
                                  env_steps_total=state["env_steps"])
        self.tracker.save_live(self.policy)
        self._maybe_validate(cfg_algo, iteration, state)
        pct.maybe_save(self.policy, iteration)
        state["beta"] *= cfg_algo.beta_decay
