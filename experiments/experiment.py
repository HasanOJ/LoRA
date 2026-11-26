"""Equivalence checking and benchmarking."""

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Callable

import torch
import torch.nn as nn

from config import ExperimentConfig
from model import LoRAMLP
from steps import (
    step_multi_forward, step_batch_sequential, step_batch_masked,
    step_single_sample, StepOutput
)


@dataclass
class EquivalenceResult:
    """Results of equivalence check."""
    loss_diff: Dict[str, float]        # impl2_vs_impl1, impl3_vs_impl1
    logit_diff: Dict[str, float]       # max over all K ranks
    grad_diff_A: Dict[str, float]      # max over all layers
    grad_diff_B: Dict[str, float]      # max over all layers
    passed: bool


@dataclass
class BenchmarkRow:
    """Single benchmark row."""
    name: str
    fwd_ms: float
    fwd_bwd_ms: float
    peak_mem_mb: Optional[float]


@dataclass
class BenchmarkResult:
    """Benchmark results."""
    rows: List[BenchmarkRow]


def check_equivalence(cfg: ExperimentConfig) -> EquivalenceResult:
    """Check equivalence of three multi-term implementations."""
    
    # Set seeds
    torch.manual_seed(cfg.seed)
    model = LoRAMLP(cfg).to(cfg.device)
    
    # Create frozen reference
    model_ref = copy.deepcopy(model)
    model_ref.eval()
    
    # Create fixed batch
    torch.manual_seed(cfg.seed + 1)
    B = cfg.batch_size
    x = torch.randn(B, cfg.d, device=cfg.device)
    y = torch.randint(0, cfg.n_classes, (B,), device=cfg.device)
    
    criterion = nn.CrossEntropyLoss(reduction="mean")
    weights = cfg.get_weights()
    ranks = cfg.ranks
    
    step_fns = [
        ("multi_forward", step_multi_forward),
        ("batch_sequential", step_batch_sequential),
        ("batch_masked", step_batch_masked),
    ]
    
    results_by_impl = {}
    
    for name, step_fn in step_fns:
        # Reset to reference
        model.load_state_dict(model_ref.state_dict())
        model.zero_grad()
        
        # Forward + backward
        output = step_fn(model, x, y, ranks, weights, criterion)
        output.loss.backward()
        
        # Capture results
        results_by_impl[name] = {
            "loss": output.loss.item(),
            "logits": output.per_rank_logits,
            "grads": {}
        }
        
        for param_name, param in model.lora_params():
            if param.grad is not None:
                results_by_impl[name]["grads"][param_name] = param.grad.clone()
    
    # Single-sample sanity check: sample 10 times, print mean rank
    sample_ranks = []
    for _ in range(10):
        model.load_state_dict(model_ref.state_dict())
        model.zero_grad()
        output = step_single_sample(model, x, y, ranks, weights, criterion)
        for k, logits in enumerate(output.per_rank_logits):
            if logits is not None:
                sample_ranks.append(ranks[k])
                break
    
    print(f"Single-sample sanity check: sampled ranks {sample_ranks}, mean={sum(sample_ranks)/len(sample_ranks):.1f}")
    
    # Compute diffs
    ref_results = results_by_impl["multi_forward"]
    
    loss_diff = {}
    logit_diff = {}
    
    for impl_name in ["batch_sequential", "batch_masked"]:
        comp_name = f"{impl_name}_vs_multi_forward"
        
        # Loss diff
        loss_diff[comp_name] = abs(
            results_by_impl[impl_name]["loss"] - ref_results["loss"]
        )
        
        # Logit diff
        max_logit_diff = 0.0
        for k in range(len(ranks)):
            ref_logits = ref_results["logits"][k]
            cmp_logits = results_by_impl[impl_name]["logits"][k]
            diff = (ref_logits - cmp_logits).abs().max().item()
            max_logit_diff = max(max_logit_diff, diff)
        
        logit_diff[comp_name] = max_logit_diff
    
    # Grad diffs
    grad_diff_A = {}
    grad_diff_B = {}
    
    for impl_name in ["batch_sequential", "batch_masked"]:
        comp_name = f"{impl_name}_vs_multi_forward"
        grad_diff_A[comp_name] = 0.0
        grad_diff_B[comp_name] = 0.0
        
        for param_name in ref_results["grads"]:
            ref_grad = ref_results["grads"][param_name]
            cmp_grad = results_by_impl[impl_name]["grads"][param_name]
            
            diff = (ref_grad - cmp_grad).abs().max().item()
            
            if ".A" in param_name:
                grad_diff_A[comp_name] = max(grad_diff_A[comp_name], diff)
            elif ".B" in param_name:
                grad_diff_B[comp_name] = max(grad_diff_B[comp_name], diff)
    
    # Check if passed
    passed = True
    for v in list(loss_diff.values()) + list(logit_diff.values()) + \
             list(grad_diff_A.values()) + list(grad_diff_B.values()):
        if v > cfg.atol:
            passed = False
            break
    
    return EquivalenceResult(
        loss_diff=loss_diff,
        logit_diff=logit_diff,
        grad_diff_A=grad_diff_A,
        grad_diff_B=grad_diff_B,
        passed=passed
    )


def run_benchmark(cfg: ExperimentConfig) -> BenchmarkResult:
    """Benchmark all four implementations."""
    
    torch.manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed + 1)
    B = cfg.batch_size
    x = torch.randn(B, cfg.d, device=cfg.device)
    y = torch.randint(0, cfg.n_classes, (B,), device=cfg.device)
    
    criterion = nn.CrossEntropyLoss(reduction="mean")
    weights = cfg.get_weights()
    ranks = cfg.ranks
    
    step_fns = [
        ("multi_forward", step_multi_forward),
        ("batch_sequential", step_batch_sequential),
        ("batch_masked", step_batch_masked),
        ("single_sample", step_single_sample),
    ]
    
    rows = []
    
    for name, step_fn in step_fns:
        torch.manual_seed(cfg.seed)
        model = LoRAMLP(cfg).to(cfg.device)
        
        # Warmup
        for _ in range(cfg.warmup_steps):
            output = step_fn(model, x, y, ranks, weights, criterion)
        
        # Forward-only timing
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(cfg.benchmark_steps):
            output = step_fn(model, x, y, ranks, weights, criterion)
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t0) / cfg.benchmark_steps * 1000
        
        # Forward + backward timing with memory tracking
        torch.manual_seed(cfg.seed)
        model = LoRAMLP(cfg).to(cfg.device)
        
        if cfg.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step_idx in range(cfg.benchmark_steps):
            # For single_sample, cycle through ranks in round-robin
            if name == "single_sample":
                torch.manual_seed(cfg.seed + 2 + step_idx)
            
            model.zero_grad()
            output = step_fn(model, x, y, ranks, weights, criterion)
            output.loss.backward()
        
        if cfg.device == "cuda":
            torch.cuda.synchronize()
        fwd_bwd_ms = (time.perf_counter() - t0) / cfg.benchmark_steps * 1000
        
        peak_mem_mb = None
        if cfg.device == "cuda":
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_mem_mb = peak_mem
        
        rows.append(BenchmarkRow(
            name=name,
            fwd_ms=fwd_ms,
            fwd_bwd_ms=fwd_bwd_ms,
            peak_mem_mb=peak_mem_mb
        ))
    
    return BenchmarkResult(rows=rows)


def print_results(equiv_result: EquivalenceResult, benchmark_result: BenchmarkResult, cfg: ExperimentConfig):
    """Print equivalence and benchmark results."""
    
    print("\n" + "="*60)
    print("=== Equivalence Check ===")
    print("="*60)
    
    # Equivalence table
    print(f"{'Metric':<20} {'batch_seq vs multi':<20} {'batch_masked vs multi':<20}")
    print("-" * 60)
    
    for comp_name in ["batch_sequential_vs_multi_forward", "batch_masked_vs_multi_forward"]:
        comp_short = "batch_seq" if "batch_seq" in comp_name else "batch_masked"
        
    for metric, data in [
        ("loss_diff", equiv_result.loss_diff),
        ("logit_diff", equiv_result.logit_diff),
        ("grad_diff_A", equiv_result.grad_diff_A),
        ("grad_diff_B", equiv_result.grad_diff_B),
    ]:
        vals = list(data.values()) if isinstance(data, dict) else [data]
        print(f"{metric:<20} {vals[0]:<20.3e} {vals[1]:<20.3e}")
    
    print("-" * 60)
    print(f"PASSED: {equiv_result.passed}")
    
    print("\n" + "="*60)
    print(f"=== Benchmark (device={cfg.device}, steps={cfg.benchmark_steps}) ===")
    print("="*60)
    
    # Benchmark table
    print(f"{'Implementation':<20} {'fwd (ms)':<15} {'fwd+bwd (ms)':<15} {'peak mem (MB)':<15}")
    print("-" * 65)
    
    for row in benchmark_result.rows:
        mem_str = f"{row.peak_mem_mb:.1f}" if row.peak_mem_mb is not None else "N/A"
        print(f"{row.name:<20} {row.fwd_ms:<15.3f} {row.fwd_bwd_ms:<15.3f} {mem_str:<15}")
