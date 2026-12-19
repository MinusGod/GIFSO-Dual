"""GIFSO-Dual: Gauge-Invariant Functional Spectral Preconditioning for LoRA."""

from .lora import LoRALinear, active_token_mask, inject_lora, set_track_cov
from .optimizers import GIFSODual, GIFSOOptimizer, SUPPORTED_VARIANTS
from .stats import holm_bonferroni, paired_statistics

__all__ = [
    "LoRALinear",
    "active_token_mask",
    "inject_lora",
    "set_track_cov",
    "GIFSOOptimizer",
    "GIFSODual",
    "SUPPORTED_VARIANTS",
    "paired_statistics",
    "holm_bonferroni",
]

__version__ = "1.0.0"
