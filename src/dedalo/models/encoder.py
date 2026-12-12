"""CNN da janela local + MLP do vetor, produzindo um vetor de features."""

import torch
import torch.nn as nn

from dedalo.models.presets import get_preset


class Encoder(nn.Module):
    def __init__(self, preset: str = "small", window_radius: int = 3,
                 vec_dim: int = 7, vec_hidden: int = 32,
                 obs_version: int = 1, memory_radius: int = 10):
        super().__init__()
        cfg = get_preset(preset)
        self.preset = preset
        self.window_radius = int(window_radius)
        self.obs_version = int(obs_version)
        self.memory_radius = int(memory_radius)
        side = 2 * self.window_radius + 1
        self.conv = nn.Sequential(
            nn.Conv2d(3, cfg.c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(cfg.c1, cfg.c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(cfg.c2 * side * side, cfg.hidden),
            nn.ReLU(),
        )
        self.vec_net = nn.Sequential(
            nn.Linear(vec_dim, vec_hidden),
            nn.ReLU(),
        )
        self.memory_conv = self._build_memory_branch() if obs_version >= 2 else None
        memory_dim = 48 if self.memory_conv is not None else 0
        self.out = nn.Sequential(
            nn.Linear(cfg.hidden + vec_hidden + memory_dim, cfg.hidden),
            nn.ReLU(),
        )
        self.out_dim = cfg.hidden

    @staticmethod
    def _build_memory_branch() -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 48),
            nn.ReLU(),
        )

    def forward(self, window: torch.Tensor, vec: torch.Tensor,
                memory: torch.Tensor | None = None) -> torch.Tensor:
        parts = [self.conv(window), self.vec_net(vec)]
        if self.memory_conv is not None:
            if memory is None:
                raise ValueError("Observação v2 exige o tensor 'memory'.")
            parts.append(self.memory_conv(memory))
        return self.out(torch.cat(parts, dim=-1))
