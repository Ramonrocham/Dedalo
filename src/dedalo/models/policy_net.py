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
                 with_value: bool = False):
        super().__init__()
        self.encoder = Encoder(preset, window_radius)
        self.with_value = bool(with_value)
        self.policy_head = nn.Linear(self.encoder.out_dim, N_ACTIONS)
        self.value_head = nn.Linear(self.encoder.out_dim, 1) if with_value else None

    def forward(self, window: torch.Tensor, vec: torch.Tensor):
        features = self.encoder(window, vec)
        logits = self.policy_head(features)
        value = self.value_head(features) if self.value_head is not None else None
        return logits, value

    def features(self, window: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        return self.encoder(window, vec)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def arch(self) -> dict:
        return {
            "preset": self.encoder.preset,
            "window_radius": self.encoder.window_radius,
            "with_value": self.with_value,
        }

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray], deterministic: bool = True):
        window = np.asarray(obs["window"], dtype=np.float32)
        vec = np.asarray(obs["vec"], dtype=np.float32)
        unbatched = window.ndim == 3
        if unbatched:
            window = window[None]
            vec = vec[None]
        logits, _ = self.forward(torch.from_numpy(window), torch.from_numpy(vec))
        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        out = actions.cpu().numpy()
        return int(out[0]) if unbatched else out
