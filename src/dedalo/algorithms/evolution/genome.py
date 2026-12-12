"""PolicyNet <-> vetor plano de pesos."""

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from dedalo.models.policy_net import PolicyNet


def to_genome(policy: PolicyNet) -> np.ndarray:
    vector = parameters_to_vector(policy.parameters()).detach().cpu()
    return vector.numpy().astype(np.float32)


def set_genome(policy: PolicyNet, genome: np.ndarray) -> PolicyNet:
    tensor = torch.from_numpy(np.asarray(genome, dtype=np.float32))
    vector_to_parameters(tensor, policy.parameters())
    return policy


def from_genome(genome: np.ndarray, preset: str, window_radius: int,
                with_value: bool = False, action_masking: bool = False,
                obs_version: int = 1, memory_radius: int = 10) -> PolicyNet:
    policy = PolicyNet(preset, window_radius, with_value=with_value,
                       action_masking=action_masking, obs_version=obs_version,
                       memory_radius=memory_radius)
    set_genome(policy, genome)
    policy.eval()
    return policy


def genome_size(preset: str, window_radius: int, with_value: bool = False,
                action_masking: bool = False, obs_version: int = 1,
                memory_radius: int = 10) -> int:
    return PolicyNet(preset, window_radius, with_value=with_value,
                     action_masking=action_masking, obs_version=obs_version,
                     memory_radius=memory_radius).n_params()
