"""Converte o modelo SB3 de volta para a PolicyNet padrão do projeto."""

import torch

from dedalo.models.factory import build_policy
from dedalo.models.policy_net import PolicyNet


def export_policy(model, cfg) -> PolicyNet:
    """Copia encoder e cabeça de ação do SB3 para uma PolicyNet avaliável."""
    policy = build_policy(cfg)
    state = {}
    for key, value in model.policy.features_extractor.encoder.state_dict().items():
        state[f"encoder.{key}"] = value.detach().cpu().clone()
    state["policy_head.weight"] = model.policy.action_net.weight.detach().cpu().clone()
    state["policy_head.bias"] = model.policy.action_net.bias.detach().cpu().clone()
    policy.load_state_dict(state)
    policy.eval()
    return policy


@torch.no_grad()
def sb3_logits(model, observations) -> torch.Tensor:
    """Logits do ator SB3 para um batch de observações dict."""
    tensor_obs, _ = model.policy.obs_to_tensor(observations)
    features = model.policy.extract_features(tensor_obs)
    latent = model.policy.mlp_extractor.forward_actor(features)
    return model.policy.action_net(latent)


@torch.no_grad()
def policy_logits(policy: PolicyNet, observations) -> torch.Tensor:
    window = torch.as_tensor(observations["window"], dtype=torch.float32)
    vec = torch.as_tensor(observations["vec"], dtype=torch.float32)
    memory = observations.get("memory")
    memory = (torch.as_tensor(memory, dtype=torch.float32)
              if memory is not None else None)
    logits, _ = policy(window, vec, memory=memory)
    return logits
