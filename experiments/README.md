# MatLoRA — Matryoshka Multi-Term Loss for LoRA Adapters

## Project Summary

**MatLoRA** experiments with applying Matryoshka Representation Learning (MRL) to LoRA adapter training. Standard LoRA trains at a single fixed rank; DyLoRA randomly samples a rank per step. We propose training all K ranks simultaneously with a multi-term loss, where each rank's classifier contributes a gradient at every step. Because the base model is frozen, the overhead falls only on small adapter matrices, making this practically feasible.

This codebase verifies **equivalence** of three candidate implementations and **benchmarks** their performance to select the fastest equivalent approach for later accuracy experiments.

---

## Quick Start

`ash
# Install dependencies
pip install torch

# Run with defaults (CPU, 3 layers, ranks [1,2,4,8])
python main.py

# Run on GPU with custom configuration
python main.py --device cuda --d 256 --n_layers 6

# Run only equivalence check or benchmark
python main.py --equivalence_only
python main.py --benchmark_only
`

---

## The Four Implementations

### 1. step_multi_forward (Reference)
K separate forward passes through the full model, one per rank. Simple and clearly correct.

`
for r in ranks:
    logits = model.forward_single(x, r)
    loss += weight[r] * criterion(logits, y)
`

### 2. step_batch_sequential (Batched input, sequential forward)
Pre-expand input to [K, B, d], then loop over ranks calling orward_single on each slice. Mathematically identical to (1) but establishes the pattern for future use with a shared frozen trunk.

### 3. step_batch_masked (Single batched forward, mask trick)
Single forward pass through all K ranks using element-wise masking. The model computes the full r_max projection once, then zeros out unused dimensions via mask before the up-projection. Gradients still flow through all active parameters.

### 4. step_single_sample (DyLoRA baseline)
Randomly sample one rank per step and compute loss only for that rank. This is the DyLoRA-style approach; we include it for comparison.

---

## What "Equivalence" Means

The codebase verifies that implementations (1), (2), and (3) produce:

- **Identical loss values** (within floating-point tolerance)
- **Identical per-rank logits** (before softmax)
- **Identical gradients** for all A and B matrices across all layers

This is critical: the mask trick must not just produce the same *loss*, but the same *gradient signal* for each rank. If gradients differ, the model will train differently.

### Why This Matters

- **Correctness**: if gradients don't match, the mask approach trains a different model
- **Reproducibility**: we need confidence that optimizations don't silently break semantics
- **Foundation**: once equivalence is verified, we can safely use the fastest implementation in training experiments

---

## Expected Output

`
============================================================
Configuration:
============================================================
Model: d=128, n_layers=3, r_max=8, n_classes=10
Ranks: [1, 2, 4, 8]
Weights: [0.25, 0.25, 0.25, 0.25]
Batch size: 16, Seed: 0
Device: cpu
Benchmark: 100 steps, 10 warmup
Equivalence tolerance: 1e-05
============================================================

Single-sample sanity check: sampled ranks [2, 1, 4, 8, 1, 2, 4, 8, 4, 2], mean=3.6

============================================================
=== Equivalence Check ===
============================================================
Metric                batch_seq vs multi   batch_masked vs multi   
------------------------------------------------------------
loss_diff                  0.000e+00            0.000e+00            
logit_diff                 1.2e-07              3.4e-07              
grad_diff_A (max)          9.1e-08              2.1e-07              
grad_diff_B (max)          1.5e-07              4.3e-07              
------------------------------------------------------------
PASSED: True

============================================================
=== Benchmark (device=cpu, steps=100) ===
============================================================
Implementation            fwd (ms)     fwd+bwd (ms)  peak mem (MB)  
---------------------------------------------------------------------
multi_forward              1.234        12.567        N/A            
batch_sequential           1.210        12.401        N/A            
batch_masked               0.987        10.234        N/A            
single_sample              1.100        11.800        N/A            
`

---

## What Comes Next

This codebase is a foundation for accuracy experiments:

1. **Finetune on downstream task**: add a real classification task (CIFAR-10, MNIST) to measure per-rank accuracy with multi-term vs. DyLoRA
2. **Real LLM finetuning**: extend to LoRA on a frozen Hugging Face model (e.g., GPT-2 small)
3. **Gradient conflict analysis**: compute cosine similarity between rank-specific gradients to understand optimization dynamics
4. **Weight ablation**: compare uniform vs. MRL-style log-scaled weights (e.g., w_k ∝ 1/r_k)
5. **Mixed precision**: verify equivalence holds in fp16/bf16

---

## Files

- config.py — ExperimentConfig dataclass with validation
- model.py — LoRABlock, LoRAMLP model components
- steps.py — four step-function implementations
- xperiment.py — equivalence check and benchmark runner
- main.py — CLI entry point
- README.md — this file

No external dependencies beyond PyTorch and Python 3.11+.
