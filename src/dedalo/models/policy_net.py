"""PolicyNet: encoder + cabeça de política (+ valor, usada só pelo PPO)."""

from typing import Protocol

import numpy as np
import torch
import torch.nn as nn

from dedalo.models.encoder import Encoder

N_ACTIONS = 4


class Policy(Protocol):
    def act(self, obs: dict[str, np.ndarray], deterministic: bool = True) -> np.ndarray:
        ...


class PolicyNet(nn.Module):
    def __init__(self, preset: str = "small", window_radius: int = 3,
                 with_value: bool = False, action_masking: bool = False,
                 obs_version: int = 1, memory_radius: int = 10):
        super().__init__()
        self.encoder = Encoder(preset, window_radius, obs_version=obs_version,
                               memory_radius=memory_radius)
        self.with_value = bool(with_value)
        self.action_masking = bool(action_masking)
        self.policy_head = nn.Linear(self.encoder.out_dim, N_ACTIONS)
        self.value_head = nn.Linear(self.encoder.out_dim, 1) if with_value else None

    @property
    def obs_version(self) -> int:
        return self.encoder.obs_version

    @property
    def memory_radius(self) -> int:
        return self.encoder.memory_radius

    def _masked_logits(self, logits: torch.Tensor, mask) -> torch.Tensor:
        if not self.action_masking or mask is None:
            return logits
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
        if mask_t.ndim == 1:
            mask_t = mask_t.unsqueeze(0)
        if mask_t.shape[0] == 1 and logits.shape[0] > 1:
            mask_t = mask_t.expand_as(logits)
        empty = ~mask_t.any(dim=-1, keepdim=True)
        mask_t = torch.where(empty, torch.ones_like(mask_t), mask_t)
        return logits.masked_fill(~mask_t, -1e9)

    def forward(self, window: torch.Tensor, vec: torch.Tensor,
                memory: torch.Tensor | None = None, mask=None):
        features = self.encoder(window, vec, memory)
        logits = self._masked_logits(self.policy_head(features), mask)
        value = self.value_head(features) if self.value_head is not None else None
        return logits, value

    def features(self, window: torch.Tensor, vec: torch.Tensor,
                 memory: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(window, vec, memory)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def arch(self) -> dict:
        return {
            "preset": self.encoder.preset,
            "window_radius": self.encoder.window_radius,
            "with_value": self.with_value,
            "action_masking": self.action_masking,
            "obs_version": self.obs_version,
            "memory_radius": self.memory_radius,
        }

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray], deterministic: bool = True):
        window = np.asarray(obs["window"], dtype=np.float32)
        vec = np.asarray(obs["vec"], dtype=np.float32)
        mask = obs.get("mask")
        memory = obs.get("memory")
        unbatched = window.ndim == 3
        if unbatched:
            window = window[None]
            vec = vec[None]
            if memory is not None:
                memory = memory[None]
        logits, _ = self.forward(
            torch.from_numpy(window), torch.from_numpy(vec),
            None if memory is None else torch.from_numpy(np.asarray(memory,
                                                                    np.float32)),
            mask=mask)
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        out = actions.cpu().numpy()
        return int(out[0]) if unbatched else out
