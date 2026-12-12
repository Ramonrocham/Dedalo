"""Behavior Cloning: aprender a imitar o especialista BFS."""

import time

from dedalo.algorithms.base import Algorithm
from dedalo.algorithms.common import PercentCheckpoints
from dedalo.algorithms.imitation.dataset import collect_expert_dataset
from dedalo.algorithms.imitation.trainer import train_epochs


class BehaviorCloning(Algorithm):
    name = "bc"

    def _train(self) -> None:
        cfg_algo = self.cfg.algo["bc"]
        started = time.perf_counter()
        dataset = collect_expert_dataset(
            self.cfg, cfg_algo.n_mazes, self.rng, cfg_algo.noise_eps,
            cfg_algo.augment, self.tracker)
        self.dataset = dataset
        collect_s = time.perf_counter() - started
        self.tracker.echo(f"dataset pronto: {len(dataset)} amostras "
                          f"({collect_s:.1f}s de coleta)")
        self.tracker.event("dataset_ready", samples=len(dataset),
                           seconds=round(collect_s, 2))
        self.tracker.set_manifest(samples_total=len(dataset),
                                  expert_queries_total=len(dataset),
                                  env_steps_total=len(dataset))
        pct = PercentCheckpoints(self.tracker, cfg_algo.epochs)
        pct.maybe_save(self.policy, 0)

        def on_epoch(epoch: int, stats: dict) -> None:
            self.tracker.log("train", epoch, epoch=epoch, loss=stats["loss"],
                             action_acc=stats["action_acc"],
                             samples_seen=stats["samples_seen"])
            self.tracker.save_live(self.policy)
            if cfg_algo.val_every_epochs and epoch % cfg_algo.val_every_epochs == 0:
                self.tracker.maybe_validate(self.policy, epoch, force=True)
            pct.maybe_save(self.policy, epoch)

        train_epochs(self.policy, dataset, cfg_algo.epochs, cfg_algo.batch_size,
                     cfg_algo.lr, cfg_algo.weight_decay, self.rng,
                     self.cfg.run.device, on_epoch)
        self.tracker.save_checkpoint(self.policy, "final")
