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


def collect_rollouts(policy, specs, beta: float, cfg, rng,
                     steps_factor: float, deterministic: bool = True):
    """Episódios em lockstep misturando política e especialista."""
    radius = cfg.env.window_radius
    cores, dist_goals = [], []
    for spec in specs:
        dist_start = bfs_distances(spec.grid, spec.start)
        optimal = int(dist_start[spec.goal])
        cores.append(MazeEnvCore(spec.grid, spec.start, spec.goal,
                                 max_steps_for(optimal, steps_factor,
                                               cfg.env.min_steps)))
        dist_goals.append(bfs_distances(spec.grid, spec.goal))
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
            obs = observations[k]
            options = best_actions(None, cores[idx].pos, dist_goals[idx])
            if not options:
                successes[idx] = cores[idx].success
                cores[idx].done = True
                continue
            target = np.zeros(4, dtype=np.uint8)
            target[options] = 1
            label = int(options[int(rng.integers(len(options)))])
            window, vec, memory = quantize_observation(obs)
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
    chunks = []
    for i in range(n):
        if labels[i]:
            blob = (pack_memory(np.stack(memories[i]))
                    if cfg.obs.version >= 2 else None)
            chunks.append(DemoChunk(np.stack(windows[i]), np.stack(vecs[i]),
                                    np.asarray(labels[i], dtype=np.int64), blob,
                                    np.stack(targets[i])))
        else:
            chunks.append(_empty_chunk(cfg))
    agreement = matches / max(queries, 1)
    return chunks, successes, int(sum(steps)), agreement


class DAgger(Algorithm):
    name = "dagger"

    def _train(self) -> None:
        cfg_algo = self.cfg.algo["dagger"]
        dataset = DemoDataset(self.cfg.env.window_radius, self.cfg.obs.version,
                              self.cfg.obs.memory_radius)
        if self.init_from is None:
            dataset = collect_expert_dataset(
                self.cfg, cfg_algo.init_bc_mazes, self.rng, 0.0, True,
                self.tracker, self.deadline)
            if len(dataset) == 0:
                self.stop_reason = "time_budget"
                self.tracker.event("empty_dataset", reason="time_budget")
                self.tracker.set_manifest(iterations_completed=0)
                self.tracker.save_checkpoint(self.policy, "final")
                return
            train_epochs(self.policy, dataset, cfg_algo.init_bc_epochs,
                         cfg_algo.batch_size, cfg_algo.lr,
                         cfg_algo.weight_decay, self.rng, self.cfg.run.device)
            self.tracker.echo(f"BC inicial: {len(dataset)} amostras")
        sampler = MazeSampler(
            self.cfg, self.rng,
            on_advance=lambda stage: self.tracker.event(
                "curriculum_advance", stage=stage))
        beta = cfg_algo.beta0
        expert_queries = 0
        env_steps = 0
        iterations_done = 0
        control = {"best": -1.0, "bad": 0}
        pct = PercentCheckpoints(self.tracker, cfg_algo.iterations)
        pct.maybe_save(self.policy, 0)
        for iteration in range(1, cfg_algo.iterations + 1):
            if self.deadline_hit():
                break
            specs = [sampler.sample() for _ in range(cfg_algo.episodes_per_iter)]
            deterministic = cfg_algo.rollout_sampling == "deterministic"
            chunks, successes, steps, agreement = collect_rollouts(
                self.policy, specs, beta, self.cfg, self.rng,
                cfg_algo.rollout_steps_factor, deterministic)
            for chunk in chunks:
                dataset.add_chunk(chunk)
            dataset.truncate(cfg_algo.buffer_max)
            expert_queries += sum(len(c.labels) for c in chunks)
            env_steps += steps
            for success in successes:
                sampler.record_success(success)
            weights = None
            if (cfg_algo.state_sampling == "recent"
                    and len(dataset.chunks) > 0):
                weights = np.arange(1, len(dataset.chunks) + 1,
                                    dtype=np.float64)
            history = []
            train_epochs(self.policy, dataset, cfg_algo.epochs_per_iter,
                         cfg_algo.batch_size, cfg_algo.lr,
                         cfg_algo.weight_decay, self.rng, self.cfg.run.device,
                         on_epoch=lambda _e, stats: history.append(stats),
                         should_stop=lambda _stats: self.deadline_hit(),
                         chunk_weights=weights)
            loss = float(np.mean([h["loss"] for h in history]))
            acc = float(np.mean([h["action_acc"] for h in history]))
            rollout_success = float(np.mean(successes))
            self.tracker.log("train", iteration, iteration=iteration, beta=beta,
                             rollout_success=rollout_success,
                             on_policy_success=rollout_success,
                             expert_agreement=agreement,
                             state_sampling=cfg_algo.state_sampling,
                             buffer_size=len(dataset), loss=loss,
                             action_acc=acc, expert_queries=expert_queries,
                             holdout_acc=float(np.mean(
                                 [h.get("holdout_acc", 0.0) for h in history])))
            self.tracker.set_manifest(samples_total=len(dataset),
                                      expert_queries_total=expert_queries,
                                      env_steps_total=env_steps)
            self.tracker.save_live(self.policy)
            metrics = None
            if (cfg_algo.val_every_iteration
                    and iteration % cfg_algo.val_every_iteration == 0):
                metrics = self.tracker.maybe_validate(self.policy, iteration,
                                                      force=True)
            if metrics is not None:
                success = float(metrics.get("val_success_overall", 0.0))
                if success > control["best"] + 1e-9:
                    control["best"] = success
                    control["bad"] = 0
                else:
                    control["bad"] += 1
            pct.maybe_save(self.policy, iteration)
            beta *= cfg_algo.beta_decay
            iterations_done = iteration
            if control["bad"] >= int(cfg_algo.patience):
                self.tracker.event("early_stop", iteration=iteration,
                                   best_val=control["best"])
                break
        self.dataset = dataset
        self.tracker.set_manifest(epochs_completed=iterations_done,
                                  iterations_completed=iterations_done)
        self.tracker.save_checkpoint(self.policy, "final")
