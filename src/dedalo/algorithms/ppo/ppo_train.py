"""Monta o PPO do SB3 com a mesma rede do projeto e registra tudo no tracker."""

import multiprocessing as mp
import os
from functools import partial

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from dedalo.algorithms.base import Algorithm
from dedalo.algorithms.ppo.callbacks import TrackerCallback
from dedalo.algorithms.ppo.sb3_adapter import copy_policy_weights, policy_kwargs
from dedalo.algorithms.ppo.sb3_export import export_policy
from dedalo.env.gym_env import MazeGymEnv
from dedalo.maze.curriculum import MazeSampler


class TrackedPPO(MaskablePPO):
    """PPO que avisa o callback depois de cada atualização de gradiente."""

    def train(self) -> None:
        super().train()
        callback = getattr(self, "tracker_callback", None)
        if callback is not None:
            callback.after_update()


def linear_schedule(initial: float):
    def schedule(progress_remaining: float) -> float:
        return float(initial) * float(progress_remaining)

    return schedule


def entropy_schedule(start: float, end: float):
    """Entropia cai linearmente de start (início) até end (fim)."""
    def schedule(progress_remaining: float) -> float:
        return float(end) + (float(start) - float(end)) * float(progress_remaining)

    return schedule


def _make_env(cfg, seed: int, stage_value, gamma: float):
    return MazeGymEnv(cfg, seed=seed, stage_value=stage_value, gamma=gamma)


def make_vec_env(cfg, seed: int, n_envs: int, stage_value, gamma: float):
    """SubprocVecEnv no Linux; DummyVecEnv no Windows (spawn do SB3)."""
    env_fns = [partial(_make_env, cfg, seed + rank, stage_value, gamma)
               for rank in range(max(1, int(n_envs)))]
    if len(env_fns) > 1 and os.name != "nt":
        venv = SubprocVecEnv(env_fns)
    else:
        venv = DummyVecEnv(env_fns)
    return VecMonitor(venv)


class PPOTrainer(Algorithm):
    name = "ppo"

    def _train(self) -> None:
        cfg_algo = self.cfg.algo["ppo"]
        stage_value = mp.Value("i", 0, lock=False)
        sampler = MazeSampler(
            self.cfg, self.rng,
            on_advance=lambda stage: self.tracker.event(
                "curriculum_advance", stage=stage))
        venv = make_vec_env(self.cfg, self.cfg.run.seed, cfg_algo.n_envs,
                            stage_value, cfg_algo.gamma)
        try:
            model = TrackedPPO(
                "MultiInputPolicy", venv,
                learning_rate=linear_schedule(cfg_algo.lr),
                n_steps=cfg_algo.n_steps,
                batch_size=cfg_algo.batch_size,
                n_epochs=cfg_algo.n_epochs,
                gamma=cfg_algo.gamma,
                gae_lambda=cfg_algo.gae_lambda,
                clip_range=cfg_algo.clip_range,
                ent_coef=cfg_algo.ent_coef,
                vf_coef=cfg_algo.vf_coef,
                policy_kwargs=policy_kwargs(self.cfg),
                verbose=0,
                seed=self.cfg.run.seed,
                device=self.cfg.run.device,
            )
            if self.init_from is not None:
                copy_policy_weights(self.policy, model.policy)
                self.tracker.echo("PPO inicializado com pesos de outra run")
            val_every = (self.cfg.validation.every
                         if isinstance(self.cfg.validation.every, int)
                         else max(1, cfg_algo.total_timesteps
                                  // max(1, self.cfg.tracking.checkpoints)))
            callback = TrackerCallback(
                self.tracker, self.cfg, sampler, stage_value,
                cfg_algo.log_every_steps, val_every,
                ent_coef_start=cfg_algo.ent_coef,
                ent_coef_end=cfg_algo.ent_coef_final,
                deadline=self.deadline)
            model.tracker_callback = callback
            model.learn(total_timesteps=cfg_algo.total_timesteps,
                        callback=callback, progress_bar=False)
            self.policy = export_policy(model, self.cfg)
            if callback.stopped_by_deadline:
                self.stop_reason = "time_budget"
            self.tracker.set_manifest(env_steps_total=int(model.num_timesteps),
                                      samples_total=int(model.num_timesteps),
                                      expert_queries_total=0,
                                      timesteps_actual=int(model.num_timesteps))
            self.tracker.save_checkpoint(self.policy, "final")
        finally:
            venv.close()
