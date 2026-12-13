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
            cfg_algo.augment, self.tracker, self.deadline)
        self.dataset = dataset
        collect_s = time.perf_counter() - started
        self.tracker.echo(f"dataset pronto: {len(dataset)} amostras "
                          f"({collect_s:.1f}s de coleta)")
        self.tracker.event("dataset_ready", samples=len(dataset),
                           seconds=round(collect_s, 2))
        self.tracker.set_manifest(samples_total=len(dataset),
                                  expert_queries_total=len(dataset),
                                  env_steps_total=len(dataset))
        if len(dataset) == 0:
            self.stop_reason = "time_budget"
            self.tracker.event("empty_dataset", reason="time_budget")
            self.tracker.set_manifest(epochs_completed=0)
            self.tracker.save_checkpoint(self.policy, "final")
            return
        pct = PercentCheckpoints(self.tracker, cfg_algo.epochs)
        pct.maybe_save(self.policy, 0)

        control = {"best": -1.0, "bad": 0, "stop": False}

        def on_epoch(epoch: int, stats: dict) -> None:
            self.tracker.log("train", epoch, epoch=epoch, loss=stats["loss"],
                             action_acc=stats["action_acc"],
                             holdout_acc=stats.get("holdout_acc"),
                             samples_seen=stats["samples_seen"])
            self.tracker.save_live(self.policy)
            metrics = None
            if cfg_algo.val_every_epochs and epoch % cfg_algo.val_every_epochs == 0:
                metrics = self.tracker.maybe_validate(self.policy, epoch,
                                                      force=True)
            if metrics is not None:
                success = float(metrics.get("val_success_overall", 0.0))
                if success > control["best"] + 1e-9:
                    control["best"] = success
                    control["bad"] = 0
                else:
                    control["bad"] += 1
                    control["stop"] = control["bad"] >= int(cfg_algo.patience)
            pct.maybe_save(self.policy, epoch)
            if control["stop"]:
                self.tracker.event("early_stop", epoch=epoch,
                                   best_val=control["best"])

        history = train_epochs(
            self.policy, dataset, cfg_algo.epochs, cfg_algo.batch_size,
            cfg_algo.lr, cfg_algo.weight_decay, self.rng,
            self.cfg.run.device, on_epoch,
            should_stop=lambda _stats: (control["stop"]
                                        or self.deadline_hit()))
        self.tracker.set_manifest(epochs_completed=len(history))
        self.tracker.save_checkpoint(self.policy, "final")
