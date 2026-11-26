"""Main entry point for MatLoRA experiments."""

import argparse
import sys

from config import ExperimentConfig
from experiment import check_equivalence, run_benchmark, print_results


def main():
    parser = argparse.ArgumentParser(
        description="MatLoRA multi-term loss experiments"
    )
    
    # Model args
    parser.add_argument("--d", type=int, default=128, help="Feature dimension")
    parser.add_argument("--n_layers", type=int, default=3, help="Number of LoRA blocks")
    parser.add_argument("--r_max", type=int, default=8, help="Maximum adapter rank")
    parser.add_argument("--n_classes", type=int, default=10, help="Number of classes")
    
    # Nesting args
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8],
                       help="List of ranks to test")
    parser.add_argument("--weights", type=float, nargs="+", default=None,
                       help="Loss weights for each rank (default: uniform)")
    
    # Data args
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    
    # Device args
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                       help="Device to use")
    
    # Benchmark args
    parser.add_argument("--benchmark_steps", type=int, default=100,
                       help="Number of benchmark steps")
    parser.add_argument("--warmup_steps", type=int, default=10,
                       help="Number of warmup steps")
    
    # Tolerance
    parser.add_argument("--atol", type=float, default=1e-5,
                       help="Absolute tolerance for equivalence check")
    
    # Test selection
    parser.add_argument("--equivalence_only", action="store_true",
                       help="Run only equivalence check")
    parser.add_argument("--benchmark_only", action="store_true",
                       help="Run only benchmark")
    
    args = parser.parse_args()
    
    # Build config
    cfg = ExperimentConfig(
        d=args.d,
        n_layers=args.n_layers,
        r_max=args.r_max,
        n_classes=args.n_classes,
        ranks=args.ranks,
        weights=args.weights,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        benchmark_steps=args.benchmark_steps,
        warmup_steps=args.warmup_steps,
        atol=args.atol,
    )
    
    # Validate
    cfg.validate()
    
    # Print config
    print("="*60)
    print("Configuration:")
    print("="*60)
    print(f"Model: d={cfg.d}, n_layers={cfg.n_layers}, r_max={cfg.r_max}, n_classes={cfg.n_classes}")
    print(f"Ranks: {cfg.ranks}")
    print(f"Weights: {cfg.get_weights()}")
    print(f"Batch size: {cfg.batch_size}, Seed: {cfg.seed}")
    print(f"Device: {cfg.device}")
    print(f"Benchmark: {cfg.benchmark_steps} steps, {cfg.warmup_steps} warmup")
    print(f"Equivalence tolerance: {cfg.atol}")
    print("="*60 + "\n")
    
    exit_code = 0
    
    # Run equivalence check
    if not args.benchmark_only:
        equiv_result = check_equivalence(cfg)
        if not args.equivalence_only:
            benchmark_result = run_benchmark(cfg)
            print_results(equiv_result, benchmark_result, cfg)
        else:
            print("\n" + "="*60)
            print("=== Equivalence Check ===")
            print("="*60)
            print(f"{'Metric':<20} {'batch_seq vs multi':<20} {'batch_masked vs multi':<20}")
            print("-" * 60)
            
            for metric, data in [
                ("loss_diff", equiv_result.loss_diff),
                ("logit_diff", equiv_result.logit_diff),
                ("grad_diff_A", equiv_result.grad_diff_A),
                ("grad_diff_B", equiv_result.grad_diff_B),
            ]:
                vals = list(data.values())
                print(f"{metric:<20} {vals[0]:<20.3e} {vals[1]:<20.3e}")
            
            print("-" * 60)
            print(f"PASSED: {equiv_result.passed}")
            print()
        
        if not equiv_result.passed:
            exit_code = 1
    elif args.benchmark_only:
        benchmark_result = run_benchmark(cfg)
        # Create empty equiv result for display
        equiv_result = type('obj', (object,), {'passed': True})()
        print_results(equiv_result, benchmark_result, cfg)
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
