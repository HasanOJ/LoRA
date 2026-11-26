"""LoRA model components."""

import torch
import torch.nn as nn
import torch.nn.init as init
from torch import Tensor
from typing import Tuple, List

from config import ExperimentConfig


class LoRABlock(nn.Module):
    """Single LoRA-adapted linear layer."""
    
    def __init__(self, d: int, r_max: int):
        super().__init__()
        self.d = d
        self.r_max = r_max
        
        # Frozen base weight
        W0 = torch.empty(d, d)
        init.kaiming_uniform_(W0)
        self.register_buffer('W0', W0)
        
        # Trainable LoRA matrices
        self.A = nn.Parameter(torch.empty(r_max, d))
        self.B = nn.Parameter(torch.zeros(d, r_max))
        
        # Initialize A
        init.kaiming_uniform_(self.A)
        
        self.scaling = 1.0 / r_max

    def forward_single(self, x: Tensor, r: int) -> Tensor:
        """
        Single rank forward pass.
        x: [B, d]
        Returns: [B, d]
        """
        # Base forward pass
        out = x @ self.W0.T  # [B, d]
        
        # LoRA delta
        down = x @ self.A[:r, :].T  # [B, r]
        up = down @ self.B[:, :r].T  # [B, d]
        
        return out + up * self.scaling

    def forward_masked(self, x_rep: Tensor, mask: Tensor) -> Tensor:
        """
        Batched forward using mask trick. Computes full r_max projection,
        then zeros out unused dimensions with mask.
        
        x_rep: [K, B, d]
        mask: [K, r_max], where mask[k, j] = 1 iff j < ranks[k]
        Returns: [K, B, d]
        """
        K, B, d = x_rep.shape
        
        # Base forward: [K, B, d]
        frozen = x_rep @ self.W0.T
        
        # Full down projection: [K, B, r_max]
        down = x_rep @ self.A.T
        
        # Apply mask to zero out unused ranks
        # mask: [K, r_max] -> [K, 1, r_max] for broadcasting over B
        masked_down = down * mask.unsqueeze(1)
        
        # Up projection: [K, B, d]
        up = masked_down @ self.B.T
        
        return frozen + up * self.scaling


class LoRAMLP(nn.Module):
    """Multi-layer LoRA-adapted MLP with classification head."""
    
    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg
        
        # LoRA blocks
        self.blocks = nn.ModuleList([
            LoRABlock(cfg.d, cfg.r_max) for _ in range(cfg.n_layers)
        ])
        
        # Classification head (not LoRA-adapted)
        self.head = nn.Linear(cfg.d, cfg.n_classes, bias=True)

    def forward_single(self, x: Tensor, r: int) -> Tensor:
        """
        Single rank forward pass through all blocks and head.
        x: [B, d]
        Returns logits: [B, n_classes]
        """
        for block in self.blocks:
            x = block.forward_single(x, r)
            x = torch.nn.functional.gelu(x)
        
        logits = self.head(x)
        return logits

    def forward_batched_seq(self, x_rep: Tensor, ranks: List[int]) -> Tensor:
        """
        Batched forward with Python loop over ranks (sequential).
        x_rep: [K, B, d]
        ranks: list of K ranks
        Returns: [K, B, n_classes]
        """
        K, B, d = x_rep.shape
        outputs = []
        
        for k, r in enumerate(ranks):
            x_k = x_rep[k]  # [B, d]
            
            # Pass through all blocks with rank r
            for block in self.blocks:
                x_k = block.forward_single(x_k, r)
                x_k = torch.nn.functional.gelu(x_k)
            
            # Apply head
            logits_k = self.head(x_k)  # [B, n_classes]
            outputs.append(logits_k)
        
        return torch.stack(outputs, dim=0)  # [K, B, n_classes]

    def forward_batched_masked(self, x_rep: Tensor, mask: Tensor) -> Tensor:
        """
        Batched forward using mask trick (no Python loop over ranks).
        x_rep: [K, B, d]
        mask: [K, r_max]
        Returns: [K, B, n_classes]
        """
        K, B, d = x_rep.shape
        x_batched = x_rep  # [K, B, d]
        
        # Pass through all blocks using masked forward
        for block in self.blocks:
            x_batched = block.forward_masked(x_batched, mask)  # [K, B, d]
            x_batched = torch.nn.functional.gelu(x_batched)
        
        # Apply head to all K outputs at once
        # Reshape to [K*B, d], apply head, reshape back
        K, B, d = x_batched.shape
        x_flat = x_batched.reshape(K * B, d)
        logits_flat = self.head(x_flat)  # [K*B, n_classes]
        logits_batched = logits_flat.reshape(K, B, -1)  # [K, B, n_classes]
        
        return logits_batched

    def lora_params(self) -> List[Tuple[str, Tensor]]:
        """
        Returns list of (name, param) for all A and B matrices.
        """
        params = []
        for i, block in enumerate(self.blocks):
            params.append((f"block{i}.A", block.A))
            params.append((f"block{i}.B", block.B))
        return params
