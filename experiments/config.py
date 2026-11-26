"""Configuration for MatLoRA multi-term loss experiments."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExperimentConfig:
    """Experiment configuration dataclass."""
    
    # Model
    d: int = 128              # feature dimension (input and hidden)
    n_layers: int = 3         # number of LoRA blocks
    r_max: int = 8            # maximum adapter rank
    n_classes: int = 10       # classification head output size

    # Nesting
    ranks: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    # weights[k] multiplies loss for ranks[k]; None → uniform 1/K
    weights: Optional[list[float]] = None

    # Data
    batch_size: int = 16
    seed: int = 0

    # Device
    device: str = "cpu"       # "cpu" or "cuda"

    # Benchmark
    benchmark_steps: int = 100
    warmup_steps: int = 10

    # Equivalence tolerance
    atol: float = 1e-5

    def validate(self) -> None:
        """Validate configuration invariants."""
        assert len(self.ranks) >= 2, "Must have at least 2 ranks"
        assert max(self.ranks) == self.r_max, f"max(ranks) {max(self.ranks)} must equal r_max {self.r_max}"
        assert all(isinstance(r, int) and r > 0 for r in self.ranks), "All ranks must be positive integers"
        assert self.ranks == sorted(self.ranks), "Ranks must be strictly increasing"
        
        if self.weights is not None:
            assert len(self.weights) == len(self.ranks), "weights length must match ranks length"
            assert all(w > 0 for w in self.weights), "All weights must be positive"
        
        assert self.n_layers >= 1, "Must have at least 1 layer"

    def get_weights(self) -> list[float]:
        """Return weights, defaulting to uniform if not set."""
        if self.weights is not None:
            return self.weights
        return [1.0 / len(self.ranks)] * len(self.ranks)
