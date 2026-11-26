"""Training step implementations."""

from dataclasses import dataclass
from typing import List
import torch
import torch.nn as nn
from torch import Tensor

from model import LoRAMLP


@dataclass
class StepOutput:
    """Output from a training step."""
    loss: Tensor                          # scalar, ready for .backward()
    per_rank_logits: List[Tensor]         # len K, each [B, n_classes]


def build_rank_mask(ranks: List[int], r_max: int, device: torch.device) -> Tensor:
    """
    Build mask for batched forward pass.
    Returns [K, r_max] where mask[k, j] = 1.0 iff j < ranks[k]
    """
    K = len(ranks)
    idx = torch.arange(r_max, device=device)          # [r_max]
    r_t = torch.tensor(ranks, device=device)          # [K]
    return (idx.unsqueeze(0) < r_t.unsqueeze(1)).float()  # [K, r_max]


def step_multi_forward(
    model: LoRAMLP,
    x: Tensor,
    y: Tensor,
    ranks: List[int],
    weights: List[float],
    criterion: nn.Module,
) -> StepOutput:
    """
    Implementation 1: Multiple separate forward passes.
    """
    total_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
    per_rank_logits = []
    
    for k, r in enumerate(ranks):
        logits_k = model.forward_single(x, r)  # [B, n_classes]
        loss_k = criterion(logits_k, y)
        total_loss = total_loss + weights[k] * loss_k
        per_rank_logits.append(logits_k.detach())
    
    return StepOutput(total_loss, per_rank_logits)


def step_batch_sequential(
    model: LoRAMLP,
    x: Tensor,
    y: Tensor,
    ranks: List[int],
    weights: List[float],
    criterion: nn.Module,
) -> StepOutput:
    """
    Implementation 2: Batch expanded outside model, sequential per-rank.
    """
    K = len(ranks)
    B, d = x.shape
    
    # Pre-expand x (no data copy with expand)
    x_rep = x.unsqueeze(0).expand(K, -1, -1)  # [K, B, d]
    
    total_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
    per_rank_logits = []
    
    for k, r in enumerate(ranks):
        logits_k = model.forward_single(x_rep[k], r)  # [B, n_classes]
        loss_k = criterion(logits_k, y)
        total_loss = total_loss + weights[k] * loss_k
        per_rank_logits.append(logits_k.detach())
    
    return StepOutput(total_loss, per_rank_logits)


def step_batch_masked(
    model: LoRAMLP,
    x: Tensor,
    y: Tensor,
    ranks: List[int],
    weights: List[float],
    criterion: nn.Module,
) -> StepOutput:
    """
    Implementation 3: Single batched forward using mask trick.
    """
    K = len(ranks)
    B, d = x.shape
    r_max = model.blocks[0].r_max
    
    # Pre-expand and build mask
    x_rep = x.unsqueeze(0).expand(K, -1, -1)  # [K, B, d]
    mask = build_rank_mask(ranks, r_max, x.device)  # [K, r_max]
    
    # Single forward through model (no rank loop)
    logits_all = model.forward_batched_masked(x_rep, mask)  # [K, B, n_classes]
    
    # Split and accumulate loss
    total_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
    per_rank_logits = []
    
    for k in range(K):
        logits_k = logits_all[k]  # [B, n_classes]
        loss_k = criterion(logits_k, y)
        total_loss = total_loss + weights[k] * loss_k
        per_rank_logits.append(logits_k.detach())
    
    return StepOutput(total_loss, per_rank_logits)


def step_single_sample(
    model: LoRAMLP,
    x: Tensor,
    y: Tensor,
    ranks: List[int],
    weights: List[float],
    criterion: nn.Module,
) -> StepOutput:
    """
    Implementation 4: DyLoRA-style baseline. Single randomly sampled rank per step.
    """
    k = torch.randint(0, len(ranks), (1,)).item()
    r = ranks[k]
    
    logits = model.forward_single(x, r)  # [B, n_classes]
    loss = criterion(logits, y)
    
    # Return logits only for sampled rank; None for others
    per_rank_logits = [None] * len(ranks)
    per_rank_logits[k] = logits.detach()
    
    return StepOutput(loss, per_rank_logits)
