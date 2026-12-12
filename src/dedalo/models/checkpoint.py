"""Formato único de checkpoint: carregar só exige o arquivo .pt."""

import os
from pathlib import Path

import torch

from dedalo.models.policy_net import PolicyNet

FORMAT_VERSION = 1


def save_checkpoint(path: str | Path, policy: PolicyNet, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "arch": policy.arch(),
        "state_dict": policy.state_dict(),
        "meta": dict(meta),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[PolicyNet, dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"Checkpoint com formato {version!r}; esperado {FORMAT_VERSION}.")
    arch = payload["arch"]
    policy = PolicyNet(preset=arch["preset"],
                       window_radius=int(arch["window_radius"]),
                       with_value=bool(arch.get("with_value", False)),
                       action_masking=bool(arch.get("action_masking", False)),
                       obs_version=int(arch.get("obs_version", 1)),
                       memory_radius=int(arch.get("memory_radius", 10)))
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("meta", {}))
