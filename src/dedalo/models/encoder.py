"""CNN da janela local + MLP do vetor, produzindo um vetor de features."""

import torch
import torch.nn as nn

from dedalo.models.presets import get_preset


class Encoder(nn.Module):
    def __init__(self, preset: str = "small", window_radius: int = 3,
                 vec_dim: int = 7, vec_hidden: int = 32):
        super().__init__()
        cfg = get_preset(preset)
        self.preset = preset
        self.window_radius = int(window_radius)
        side = 2 * window_radius + 1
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
        self.out = nn.Sequential(
            nn.Linear(cfg.hidden + vec_hidden, cfg.hidden),
            nn.ReLU(),
        )
        self.out_dim = cfg.hidden

    def forward(self, window: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        features = torch.cat([self.conv(window), self.vec_net(vec)], dim=-1)
        return self.out(features)
