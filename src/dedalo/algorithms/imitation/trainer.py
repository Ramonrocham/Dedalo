"""Laço supervisionado compartilhado por BC e DAgger."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from dedalo.algorithms.imitation.dataset import DemoDataset
from dedalo.models.policy_net import PolicyNet


def _batch_tensors(obs: dict, labels: np.ndarray, device: str) -> dict:
    batch = {
        "window": torch.from_numpy(obs["window"]).to(device),
        "vec": torch.from_numpy(obs["vec"]).to(device),
        "mask": torch.from_numpy(obs["mask"]).to(device),
        "labels": torch.from_numpy(labels).to(device),
    }
    if "memory" in obs:
        batch["memory"] = torch.from_numpy(obs["memory"]).to(device)
    if "targets" in obs:
        batch["targets"] = torch.from_numpy(obs["targets"]).to(device)
    return batch


def _loss_and_accuracy(policy: PolicyNet, batch: dict) -> tuple:
    logits, _ = policy(batch["window"], batch["vec"],
                       memory=batch.get("memory"), mask=batch["mask"])
    if "targets" in batch:
        loss = -(batch["targets"] * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        predicted = logits.argmax(dim=-1, keepdim=True)
        hits = batch["targets"].gather(1, predicted).squeeze(1) > 0
        correct = int(hits.sum().item())
    else:
        loss = F.cross_entropy(logits, batch["labels"])
        correct = int((logits.argmax(dim=-1) == batch["labels"]).sum().item())
    return loss, correct


@torch.no_grad()
def _evaluate_batch(policy: PolicyNet, batch: dict,
                    batch_size: int) -> dict:
    policy.eval()
    total_loss = 0.0
    correct = 0
    for start in range(0, len(batch["labels"]), batch_size):
        chunk = {key: value[start:start + batch_size]
                 for key, value in batch.items()}
        loss, hits = _loss_and_accuracy(policy, chunk)
        n = len(chunk["labels"])
        total_loss += float(loss.item()) * n
        correct += hits
    policy.train()
    n = max(len(batch["labels"]), 1)
    return {"holdout_loss": total_loss / n, "holdout_acc": correct / n}


def train_epochs(policy: PolicyNet, dataset: DemoDataset, epochs: int,
                 batch_size: int, lr: float, weight_decay: float,
                 rng: np.random.Generator, device: str = "cpu",
                 on_epoch=None, should_stop=None,
                 chunk_weights: np.ndarray | None = None) -> list[dict]:
    if len(dataset) == 0:
        raise RuntimeError("Dataset vazio: colete demonstrações antes de treinar.")
    policy.to(device)
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    batches_per_epoch = max(1, math.ceil(len(dataset) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * batches_per_epoch))
    holdout_obs, holdout_labels = dataset.sample_batch(
        min(len(dataset), max(256, batch_size * 2)), rng)
    holdout = _batch_tensors(holdout_obs, holdout_labels, device)
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        seen = 0
        for _ in range(batches_per_epoch):
            obs, labels = dataset.sample_batch(batch_size, rng, chunk_weights)
            batch = _batch_tensors(obs, labels, device)
            loss, hits = _loss_and_accuracy(policy, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            n = len(labels)
            total_loss += float(loss.item()) * n
            correct += hits
            seen += n
        stats = {"epoch": epoch, "loss": total_loss / max(seen, 1),
                 "action_acc": correct / max(seen, 1),
                 "samples_seen": epoch * len(dataset)}
        stats.update(_evaluate_batch(policy, holdout, batch_size))
        history.append(stats)
        if on_epoch is not None:
            on_epoch(epoch, stats)
        if should_stop is not None and should_stop(stats):
            break
    policy.eval()
    return history
