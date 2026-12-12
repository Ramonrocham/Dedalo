"""Construção de PolicyNet a partir da config resolvida."""

from dedalo.config.schema import Config
from dedalo.models.policy_net import PolicyNet


def build_policy(cfg: Config, with_value: bool = False) -> PolicyNet:
    """Cria a rede com os recursos de observação e máscara da config."""
    return PolicyNet(
        preset=cfg.model.preset,
        window_radius=cfg.env.window_radius,
        with_value=with_value,
        action_masking=cfg.env.action_masking,
        obs_version=cfg.obs.version,
        memory_radius=cfg.obs.memory_radius,
    )
