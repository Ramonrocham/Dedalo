"""Extrator de features do SB3 que reutiliza o Encoder da PolicyNet."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from dedalo.models.encoder import Encoder


class SB3MazeExtractor(BaseFeaturesExtractor):
    """Encoda a observação dict (window, vec) com o mesmo Encoder do projeto."""

    def __init__(self, observation_space, preset: str = "small",
                 window_radius: int = 3, obs_version: int = 1,
                 memory_radius: int = 10):
        super().__init__(observation_space, features_dim=1)
        self.encoder = Encoder(preset, window_radius, obs_version=obs_version,
                               memory_radius=memory_radius)
        self._features_dim = self.encoder.out_dim

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(observations["window"], observations["vec"],
                            observations.get("memory"))


def policy_kwargs(cfg) -> dict:
    return {
        "features_extractor_class": SB3MazeExtractor,
        "features_extractor_kwargs": {
            "preset": cfg.model.preset,
            "window_radius": cfg.env.window_radius,
            "obs_version": cfg.obs.version,
            "memory_radius": cfg.obs.memory_radius,
        },
        "net_arch": [],
    }


def copy_policy_weights(policy_net, sb3_policy) -> None:
    """Copia encoder e cabeça de política para o modelo SB3."""
    encoder_state = {
        key.split("encoder.", 1)[1]: value
        for key, value in policy_net.state_dict().items()
        if key.startswith("encoder.")
    }
    sb3_policy.features_extractor.encoder.load_state_dict(encoder_state)
    action_state = {
        key.split("policy_head.", 1)[1]: value
        for key, value in policy_net.state_dict().items()
        if key.startswith("policy_head.")
    }
    sb3_policy.action_net.load_state_dict(action_state)
    if policy_net.value_head is not None and hasattr(sb3_policy, "value_net"):
        value_state = {
            key.split("value_head.", 1)[1]: value
            for key, value in policy_net.state_dict().items()
            if key.startswith("value_head.")
        }
        sb3_policy.value_net.load_state_dict(value_state)
