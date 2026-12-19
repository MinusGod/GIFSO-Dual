"""Suite 0: Multi-Step GL(r) Gauge Invariance & Rotated Anisotropic Spiked Low-Rank Recovery."""

import copy
import math
import torch
import torch.nn as nn

from ..lora import LoRALinear
from ..optimizers import COV_VARIANTS, GIFSOOptimizer


def make_gauge_matrix(r: int, kappa: float, seed: int = 123) -> torch.Tensor:
    """Construct a random invertible R in GL(r) with exact condition number kappa."""
    g = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(r, r, generator=g))
    v, _ = torch.linalg.qr(torch.randn(r, r, generator=g))
    s = torch.logspace(0.0, math.log10(kappa), r) if kappa > 1.0 else torch.ones(r)
    return u @ torch.diag(s) @ v.T


def run_multistep_gauge_suite(
    steps: int = 5,
    variants: tuple[str, ...] = (
        "adamw",
        "lora_plus",
        "lora_pro",
        "fact_muon",
        "fact_muon_matched",
        "tan_frob",
        "base",
        "fixed_ridge",
        "frob_snr",
        "gifso_dual",
    ),
    kappas: tuple[float, ...] = (1.0, 10.0, 100.0),
) -> dict:
    """Measure 1-step and multi-step GL(r) gauge discrepancy (Table 1 in the paper)."""
    out = {}
    for var in variants:
        fp64 = var in ("gifso_dual", "frob_snr")
        use_cov = var in COV_VARIANTS
        out[var] = {}
        for kappa in kappas:
            torch.manual_seed(42)
            base = nn.Linear(96, 128, bias=False)
            if fp64:
                base = base.double()
            R = make_gauge_matrix(8, kappa, seed=123)
            if fp64:
                R = R.double()

            torch.manual_seed(7)
            m1 = LoRALinear(base, rank=8, alpha=8, init_mode="balanced", init_scale=0.1, track_cov=use_cov)
            if fp64:
                m1 = m1.double()
            m2 = copy.deepcopy(m1)
            m2.apply_gauge(R)

            if fp64:
                w0 = (m1.scale * (m1.lora_B.detach() @ m1.lora_A.detach())).clone()
            else:
                w0 = m1.delta_weight().clone()

            opt1 = GIFSOOptimizer(
                [m1], [], variant=var, lr=5e-3, weight_decay=0.0, momentum=0.85,
                delta=1e-7, cov_damping=0.25, cov_refresh_every=2, anchor_strength=3.0, rademacher_seed=2026,
            )
            opt2 = GIFSOOptimizer(
                [m2], [], variant=var, lr=5e-3, weight_decay=0.0, momentum=0.85,
                delta=1e-7, cov_damping=0.25, cov_refresh_every=2, anchor_strength=3.0, rademacher_seed=2026,
            )
            step1_err = None
            dtype = torch.float64 if fp64 else torch.float32
            for st in range(steps):
                g = torch.Generator().manual_seed(500 + st)
                x = torch.randn(32, 96, generator=g, dtype=dtype)
                target = torch.randn(32, 128, generator=g, dtype=dtype)
                for mod, opt in ((m1, opt1), (m2, opt2)):
                    opt.zero_grad()
                    (0.5 * ((mod(x[:16]) - target[:16]) ** 2).mean()).backward()
                    gB1, gA1 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
                    opt.zero_grad()
                    (0.5 * ((mod(x[16:]) - target[16:]) ** 2).mean()).backward()
                    gB2, gA2 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
                    mod.lora_B.grad = 0.5 * (gB1 + gB2)
                    mod.lora_A.grad = 0.5 * (gA1 + gA2)
                    opt.step(split_grads={0: (gB1, gA1, gB2, gA2)})
                if st == 0:
                    if fp64:
                        d1 = m1.scale * (m1.lora_B.detach() @ m1.lora_A.detach()) - w0
                        d2 = m2.scale * (m2.lora_B.detach() @ m2.lora_A.detach()) - w0
                    else:
                        d1 = m1.delta_weight() - w0
                        d2 = m2.delta_weight() - w0
                    step1_err = float((d1 - d2).norm().item() / (d1.norm().item() + 1e-12))
                if st == 2 and use_cov and not fp64:
                    m1.snapshot_anchor()
                    m2.snapshot_anchor()

            if fp64:
                d1_end = m1.scale * (m1.lora_B.detach() @ m1.lora_A.detach()) - w0
                d2_end = m2.scale * (m2.lora_B.detach() @ m2.lora_A.detach()) - w0
            else:
                d1_end = m1.delta_weight() - w0
                d2_end = m2.delta_weight() - w0
            step_end_err = float((d1_end - d2_end).norm().item() / (d1_end.norm().item() + 1e-12))
            out[var][f"kappa={int(kappa)}"] = {"step1": step1_err, f"step{steps}": step_end_err}
    return out


def _run_suite0_single(
    noise_std: float,
    variant: str,
    seed: int,
    base_lr: float,
    steps: int = 150,
    rank: int = 8,
) -> float:
    m, n, true_rank = 128, 128, 3
    g = torch.Generator().manual_seed(2000 + seed)
    Qx, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    eig_x = torch.arange(1, n + 1, dtype=torch.float32).pow(-0.7)
    eig_x = eig_x / eig_x.norm() * math.sqrt(n)
    Sigma_half = Qx @ torch.diag(eig_x) @ Qx.T

    u_star, _ = torch.linalg.qr(torch.randn(m, true_rank, generator=g))
    v_star, _ = torch.linalg.qr(torch.randn(n, true_rank, generator=g))
    W_star = u_star @ torch.diag(torch.tensor([3.0, 1.5, 0.7])) @ v_star.T

    base = nn.Linear(n, m, bias=False)
    nn.init.zeros_(base.weight)
    torch.manual_seed(seed)
    mod = LoRALinear(
        base, rank=rank, alpha=rank, init_mode="balanced", init_scale=0.1, track_cov=(variant in COV_VARIANTS)
    )
    opt = GIFSOOptimizer(
        [mod], [], variant=variant, lr=base_lr, weight_decay=0.0, momentum=0.85,
        delta=1e-5, shrink_tau=1.2, cov_damping=0.25, rademacher_seed=seed,
    )
    for step in range(steps):
        lr_now = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        opt.set_lr(lr_now)
        x = torch.randn(64, n, generator=g) @ Sigma_half
        y = x @ W_star.T + torch.randn(64, m, generator=g) * noise_std
        opt.zero_grad()
        (0.5 * ((mod(x[:32]) - y[:32]) ** 2).mean()).backward()
        gB1, gA1 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
        opt.zero_grad()
        (0.5 * ((mod(x[32:]) - y[32:]) ** 2).mean()).backward()
        gB2, gA2 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
        mod.lora_B.grad = 0.5 * (gB1 + gB2)
        mod.lora_A.grad = 0.5 * (gA1 + gA2)
        opt.step(split_grads={0: (gB1, gA1, gB2, gA2)})

    W_eff = mod.weight.float() + mod.delta_weight()
    err = ((W_eff - W_star) @ Sigma_half).norm().item() / ((W_star @ Sigma_half).norm().item())
    return err if math.isfinite(err) else 1e3


def _mean_sd(d: dict[str, float]) -> tuple[float, float]:
    vals = list(d.values())
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1))
    return round(mu, 6), round(sd, 6)


def run_suite0_fixed(
    noise_std: float,
    variant: str,
    lr: float,
    seeds: list[int],
    steps: int = 150,
    rank: int = 8,
) -> dict:
    """Evaluate a variant on rotated anisotropic recovery with a frozen learning rate."""
    per_seed = {str(s): round(_run_suite0_single(noise_std, variant, s, lr, steps=steps, rank=rank), 6) for s in seeds}
    mu, sd = _mean_sd(per_seed)
    return {"lr": lr, "mean": mu, "std": sd, "per_seed": per_seed}


def run_suite0_tuned(
    noise_std: float,
    seeds: list[int],
    variants: tuple[str, ...] = (
        "adamw",
        "lora_plus",
        "lora_pro",
        "fact_muon",
        "fact_muon_matched",
        "tan_frob",
        "base",
        "hard_thresh",
        "fixed_ridge",
        "gifso_dual",
    ),
    steps: int = 150,
    rank: int = 8,
) -> dict:
    """Select an interior-optimum LR on dev seed 99, then evaluate on the requested paired seeds."""
    base_grid = [2e-3, 6e-3, 2e-2, 6e-2, 2e-1]
    out = {}
    for var in variants:
        scores = {lr: _run_suite0_single(noise_std, var, 99, lr, steps=steps, rank=rank) for lr in base_grid}
        for _ in range(3):
            ordered = sorted(scores)
            best_lr = min(ordered, key=lambda x: scores[x])
            if best_lr == ordered[0] and best_lr > 1e-5:
                cand = round(best_lr / 3.0, 8)
                scores[cand] = _run_suite0_single(noise_std, var, 99, cand, steps=steps, rank=rank)
            elif best_lr == ordered[-1] and best_lr < 2.0:
                cand = round(best_lr * 3.0, 8)
                scores[cand] = _run_suite0_single(noise_std, var, 99, cand, steps=steps, rank=rank)
            else:
                break
        ordered = sorted(scores)
        best_lr = min(ordered, key=lambda x: scores[x])
        interior = ordered[0] < best_lr < ordered[-1]
        res = run_suite0_fixed(noise_std, var, best_lr, seeds, steps=steps, rank=rank)
        res["interior"] = interior
        res["grid"] = ordered
        out[var] = res
    return out
