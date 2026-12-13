"""Callbacks do PPO: métricas, validação, checkpoints e curriculum."""

import math

from stable_baselines3.common.callbacks import BaseCallback

from dedalo.algorithms.common import PercentCheckpoints
from dedalo.algorithms.ppo.sb3_export import export_policy


class TrackerCallback(BaseCallback):
    """Ponte entre o SB3 e o tracker do projeto."""

    def __init__(self, tracker, cfg, sampler, stage_value, log_every_steps: int,
                 val_every_steps: int, verbose: int = 0,
                 ent_coef_start: float | None = None,
                 ent_coef_end: float | None = None, deadline=None):
        super().__init__(verbose)
        self.tracker = tracker
        self.cfg = cfg
        self.sampler = sampler
        self.stage_value = stage_value
        self.log_every_steps = max(1, int(log_every_steps))
        self.val_every_steps = max(1, int(val_every_steps))
        self.pct = PercentCheckpoints(tracker, cfg.algo["ppo"].total_timesteps)
        self.policy = None
        self._last_logged_step = 0
        self._last_val_step = 0
        self._interval_episodes = 0
        self._interval_successes = 0
        self._interval_returns: list[float] = []
        self._interval_lengths: list[int] = []
        self._entropy = None
        self.deadline = deadline
        self.stopped_by_deadline = False
        if ent_coef_start is not None and ent_coef_end is not None:
            from dedalo.algorithms.ppo.ppo_train import entropy_schedule

            self._entropy = entropy_schedule(ent_coef_start, ent_coef_end)

    # -- ciclo de vida ------------------------------------------------------
    def _on_training_start(self) -> None:
        if self._entropy is not None:
            self.model.ent_coef = float(self._entropy(1.0))
        self.policy = export_policy(self.model, self.cfg)
        self.pct.maybe_save(self.policy, 0)
        self.tracker.set_manifest(env_steps_total=0, samples_total=0,
                                  expert_queries_total=0)
        self.tracker.echo("PPO: início do treino")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones")
        for index, info in enumerate(infos):
            done = bool(dones[index]) if dones is not None else False
            episode = info.get("episode")
            if not done and episode is None:
                continue
            success = bool(info.get("success", False))
            self._interval_episodes += 1
            self._interval_successes += int(success)
            if episode is not None:
                self._interval_returns.append(float(episode.get("r", 0.0)))
                self._interval_lengths.append(int(episode.get("l", 0)))
            self.sampler.record_success(success)
        self.stage_value.value = int(self.sampler.stage)
        if self.deadline is not None and self.deadline.expired():
            self.stopped_by_deadline = True
            return False
        return True

    def after_update(self) -> None:
        """Chamado pelo PPO logo depois de cada atualização de gradiente."""
        if self._entropy is not None:
            total = max(int(self.cfg.algo["ppo"].total_timesteps), 1)
            remaining = 1.0 - self.num_timesteps / total
            self.model.ent_coef = float(self._entropy(max(remaining, 0.0)))
        metrics = self._collect_metrics()
        self._last_metrics = metrics
        if self.num_timesteps - self._last_logged_step >= self.log_every_steps:
            self._write_log(metrics)

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_logged_step:
            metrics = getattr(self, "_last_metrics", None) or self._collect_metrics()
            self._write_log(metrics)

    # -- métricas -----------------------------------------------------------
    def _logger_value(self, key: str, default: float = 0.0) -> float:
        value = self.model.logger.name_to_value.get(key, default)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float(default)
        return number if math.isfinite(number) else float(default)

    def _collect_metrics(self) -> dict:
        episodes = max(self._interval_episodes, 1)
        returns = self._interval_returns
        lengths = self._interval_lengths
        elapsed = max(self.tracker.elapsed(), 1e-9)
        return {
            "timesteps": int(self.num_timesteps),
            "ep_rew_mean": (sum(returns) / len(returns)) if returns else 0.0,
            "ep_len_mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
            "train_success": self._interval_successes / episodes
            if self._interval_episodes else 0.0,
            "entropy": -self._logger_value("train/entropy_loss"),
            "approx_kl": self._logger_value("train/approx_kl"),
            "clip_fraction": self._logger_value("train/clip_fraction"),
            "explained_variance": self._logger_value("train/explained_variance"),
            "policy_loss": self._logger_value("train/policy_gradient_loss"),
            "value_loss": self._logger_value("train/value_loss"),
            "fps": self.num_timesteps / elapsed,
        }

    def _write_log(self, metrics: dict) -> None:
        step = int(self.num_timesteps)
        self.policy = export_policy(self.model, self.cfg)
        self.tracker.log("train", step, **metrics)
        self.tracker.set_manifest(env_steps_total=step, samples_total=step)
        self.pct.maybe_save(self.policy, step)
        self.tracker.save_live(self.policy)
        if step - self._last_val_step >= self.val_every_steps:
            self.tracker.maybe_validate(self.policy, step, force=True)
            self._last_val_step = step
        self._last_logged_step = step
        self._interval_episodes = 0
        self._interval_successes = 0
        self._interval_returns = []
        self._interval_lengths = []

    @property
    def current_policy(self):
        return self.policy
