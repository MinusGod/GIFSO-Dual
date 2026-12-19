"""Gauge-aware LoRA layers with zero-perturbation balanced init and functional covariance tracking."""

from contextlib import contextmanager
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with exact zero-perturbation balanced initialization.

    Parameterizes the effective weight as W_eff = W_base + scale * (B @ A), where:
      - 'standard': W_base = W_0, A ~ Kaiming uniform, B = 0 (singular at t = 0).
      - 'balanced': B_0, A_0 have orthonormal columns/rows scaled by init_scale, and
        W_base = W_0 - scale * (B_0 @ A_0), so W_eff(0) == W_0 exactly while
        B_0^T B_0 = A_0 A_0^T = alpha_0^2 I_r is strictly well-conditioned.

    Tracks an exponential moving average of the layer's pre-activation input covariance:
      - Full (in_features x in_features) covariance when in_features <= 1024;
      - Diagonal O(in_features) variance fallback when in_features > 1024.
    Supports padding-masked token exclusion via active_token_mask() and prior-task
    covariance snapshotting via snapshot_anchor() for continual learning.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        init_mode: str = "balanced",
        init_scale: float = 1e-2,
        track_cov: bool = False,
        cov_ema: float = 0.95,
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.track_cov = track_cov
        self.cov_ema = cov_ema

        self.register_buffer("weight", base_linear.weight.detach().clone())
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().clone())
        else:
            self.bias = None

        device = self.weight.device
        dtype = self.weight.dtype
        self.lora_B = nn.Parameter(torch.empty(self.out_features, rank, device=device, dtype=dtype))
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=dtype))

        if init_mode == "standard":
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        elif init_mode == "balanced":
            g_b = torch.randn(self.out_features, rank, device="cpu", dtype=torch.float32)
            q_b, _ = torch.linalg.qr(g_b, mode="reduced")
            g_a = torch.randn(self.in_features, rank, device="cpu", dtype=torch.float32)
            q_a, _ = torch.linalg.qr(g_a, mode="reduced")
            b0 = (q_b * init_scale).to(device=device, dtype=dtype)
            a0 = (q_a.T * init_scale).to(device=device, dtype=dtype)
            with torch.no_grad():
                self.lora_B.copy_(b0)
                self.lora_A.copy_(a0)
                self.weight.sub_(self.scale * (b0 @ a0))
        else:
            raise ValueError(f"Unknown init_mode: {init_mode!r}. Expected 'balanced' or 'standard'.")

        self.full_cov = self.in_features <= 1024
        self.register_buffer("cov_diag", torch.ones(self.in_features, device=device, dtype=torch.float32))
        if self.full_cov:
            self.register_buffer("cov_mat", torch.eye(self.in_features, device=device, dtype=torch.float32))
            self.register_buffer(
                "anchor_cov_mat",
                torch.zeros(self.in_features, self.in_features, device=device, dtype=torch.float32),
            )
        else:
            self.cov_mat = None
            self.anchor_cov_mat = None
        self.register_buffer("cov_steps", torch.zeros((), device=device, dtype=torch.long))
        self.register_buffer("anchor_cov_diag", torch.zeros(self.in_features, device=device, dtype=torch.float32))
        self.register_buffer("has_anchor", torch.zeros((), device=device, dtype=torch.bool))
        self._active_token_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.track_cov and self.training:
            with torch.no_grad():
                if self._active_token_mask is not None and x.ndim == 3:
                    mask_bool = self._active_token_mask.to(device=x.device, dtype=torch.bool).reshape(-1)
                    flat_all = x.detach().reshape(-1, self.in_features).float()
                    flat = flat_all[mask_bool] if mask_bool.numel() == flat_all.shape[0] else flat_all
                else:
                    flat = x.detach().reshape(-1, self.in_features).float()
                if flat.shape[0] > 0:
                    batch_diag = (flat * flat).mean(dim=0)
                    if self.cov_steps.item() == 0:
                        self.cov_diag.copy_(batch_diag)
                        if self.full_cov:
                            batch_cov = (flat.T @ flat) / flat.shape[0]
                            self.cov_mat.copy_(batch_cov)
                    else:
                        self.cov_diag.mul_(self.cov_ema).add_(batch_diag, alpha=1.0 - self.cov_ema)
                        if self.full_cov:
                            batch_cov = (flat.T @ flat) / flat.shape[0]
                            self.cov_mat.mul_(self.cov_ema).add_(batch_cov, alpha=1.0 - self.cov_ema)
                    self.cov_steps.add_(1)
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return base_out + lora_out

    @torch.no_grad()
    def apply_gauge(self, R: torch.Tensor):
        """Apply exact invertible gauge transform (B, A) -> (B R, R^{-1} A) preserving DeltaW = sBA."""
        R_dev = R.to(device=self.lora_B.device, dtype=self.lora_B.dtype)
        R_inv = torch.linalg.inv(R.double()).to(device=self.lora_A.device, dtype=self.lora_A.dtype)
        self.lora_B.copy_(self.lora_B @ R_dev)
        self.lora_A.copy_(R_inv @ self.lora_A)

    @torch.no_grad()
    def delta_weight(self) -> torch.Tensor:
        return self.scale * (self.lora_B.float() @ self.lora_A.float())

    @torch.no_grad()
    def snapshot_anchor(self):
        """Snapshot the current functional input covariance into the continual-learning anchor."""
        if self.has_anchor.item():
            self.anchor_cov_diag.mul_(0.5).add_(self.cov_diag, alpha=0.5)
            if self.full_cov:
                self.anchor_cov_mat.mul_(0.5).add_(self.cov_mat, alpha=0.5)
        else:
            self.anchor_cov_diag.copy_(self.cov_diag)
            if self.full_cov:
                self.anchor_cov_mat.copy_(self.cov_mat)
            self.has_anchor.fill_(True)


@contextmanager
def active_token_mask(lora_modules: list[LoRALinear], mask: torch.Tensor | None):
    """Temporarily attach a (B, L) non-padding token mask to LoRALinear layers during forward."""
    for mod in lora_modules:
        mod._active_token_mask = mask
    try:
        yield
    finally:
        for mod in lora_modules:
            mod._active_token_mask = None


def inject_lora(
    model: nn.Module,
    target_substrings: tuple[str, ...],
    rank: int = 8,
    alpha: float = 16.0,
    init_mode: str = "balanced",
    init_scale: float = 1e-2,
    track_cov: bool = False,
) -> list[LoRALinear]:
    """Freeze base model parameters and wrap matching nn.Linear modules with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_modules: list[LoRALinear] = []
    replacements = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(sub in full_name for sub in target_substrings):
            replacements.append((full_name, mod))

    for full_name, mod in replacements:
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        wrapped = LoRALinear(
            mod,
            rank=rank,
            alpha=alpha,
            init_mode=init_mode,
            init_scale=init_scale,
            track_cov=track_cov,
        )
        setattr(parent, parts[-1], wrapped)
        lora_modules.append(wrapped)

    return lora_modules


def set_track_cov(lora_modules: list[LoRALinear], enabled: bool):
    """Toggle input-covariance EMA tracking across a list of LoRALinear layers."""
    for m in lora_modules:
        m.track_cov = enabled
