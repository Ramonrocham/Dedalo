"""Laço supervisionado compartilhado por BC e DAgger."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from dedalo.algorithms.imitation.dataset import DemoDataset
from dedalo.models.policy_net import PolicyNet


def train_epochs(policy: PolicyNet, dataset: DemoDataset, epochs: int,
                 batch_size: int, lr: float, weight_decay: float,
                 rng: np.random.Generator, device: str = "cpu",
                 on_epoch=None) -> list[dict]:
    if len(dataset) == 0:
        raise RuntimeError("Dataset vazio: colete demonstrações antes de treinar.")
    policy.to(device)
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    batches_per_epoch = max(1, math.ceil(len(dataset) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * batches_per_epoch))
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        seen = 0
        for _ in range(batches_per_epoch):
            obs, labels = dataset.sample_batch(batch_size, rng)
            window = torch.from_numpy(obs["window"]).to(device)
            vec = torch.from_numpy(obs["vec"]).to(device)
            target = torch.from_numpy(labels).to(device)
            mask = torch.from_numpy(obs["mask"]).to(device)
            memory = (torch.from_numpy(obs["memory"]).to(device)
                      if "memory" in obs else None)
            logits, _ = policy(window, vec, memory=memory, mask=mask)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            n = len(labels)
            total_loss += float(loss.item()) * n
            correct += int((logits.argmax(dim=-1) == target).sum().item())
            seen += n
        stats = {"epoch": epoch, "loss": total_loss / max(seen, 1),
                 "action_acc": correct / max(seen, 1),
                 "samples_seen": epoch * len(dataset)}
        history.append(stats)
        if on_epoch is not None:
            on_epoch(epoch, stats)
    policy.eval()
    return history
