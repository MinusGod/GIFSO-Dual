"""Unit and mathematical invariance tests for GIFSO-Dual."""

import copy
import math
import torch
import torch.nn as nn

from gifso import (
    GIFSODual,
    GIFSOOptimizer,
    LoRALinear,
    SUPPORTED_VARIANTS,
    active_token_mask,
    holm_bonferroni,
    paired_statistics,
)
from gifso.benchmarks.suite0 import make_gauge_matrix, run_multistep_gauge_suite


def test_zero_perturbation_balanced_init():
    torch.manual_seed(0)
    base = nn.Linear(64, 48, bias=True)
    w_orig = base.weight.detach().clone()
    x = torch.randn(16, 64)
    y_base = base(x)

    lora = LoRALinear(base, rank=8, alpha=16.0, init_mode="balanced", init_scale=1e-2)
    y_lora = lora(x)
    assert torch.allclose(y_base, y_lora, atol=1e-6), "Balanced init must preserve initial outputs exactly."

    w_eff = lora.weight + lora.delta_weight()
    assert (w_eff - w_orig).norm().item() < 1e-6

    gram_b = lora.lora_B.T @ lora.lora_B
    gram_a = lora.lora_A @ lora.lora_A.T
    target_gram = (1e-2 ** 2) * torch.eye(8)
    assert torch.allclose(gram_b, target_gram, atol=1e-6)
    assert torch.allclose(gram_a, target_gram, atol=1e-6)


def test_theorem1_multistep_gauge_invariance():
    res = run_multistep_gauge_suite(
        steps=5,
        variants=("adamw", "lora_pro", "fact_muon", "gifso_dual", "frob_snr"),
        kappas=(1.0, 100.0),
    )
    assert res["gifso_dual"]["kappa=100"]["step5"] < 1e-12
    assert res["frob_snr"]["kappa=100"]["step5"] < 1e-12
    assert res["adamw"]["kappa=100"]["step5"] > 1.0
    assert res["lora_pro"]["kappa=100"]["step5"] > 1.0
    assert res["fact_muon"]["kappa=100"]["step5"] > 1.0


def test_theorem1_gram_trace_identity():
    """Verify Eq. (4): O((m+n)r^2) Gram trace norms match explicit m x n Frobenius norms."""
    torch.manual_seed(42)
    m, n, r = 96, 80, 8
    d = 0.99
    p_B = torch.randn(m, r, dtype=torch.float64)
    h_A = torch.randn(r, n, dtype=torch.float64)
    B0 = torch.randn(m, r, dtype=torch.float64)
    A0 = torch.randn(r, n, dtype=torch.float64)

    f_explicit = torch.linalg.norm(d * (p_B @ A0 + B0 @ h_A), ord="fro").item()
    c_explicit = torch.linalg.norm(p_B @ h_A, ord="fro").item()

    Gp = p_B.T @ p_B
    Gh = h_A @ h_A.T
    GA0 = A0 @ A0.T
    GB0 = B0.T @ B0
    CpB = p_B.T @ B0
    ChA = h_A @ A0.T

    f_gram = math.sqrt((d * d) * (float((Gp * GA0).sum()) + float((GB0 * Gh).sum()) + 2.0 * float((CpB * ChA.T).sum())))
    c_gram = math.sqrt(float((Gp * Gh).sum()))

    assert abs(f_explicit - f_gram) < 1e-11
    assert abs(c_explicit - c_gram) < 1e-11


def test_proposition1_crossfit_snr_discrimination():
    """Verify q_spec < 0.15 on pure noise and q_spec > 0.85 on clean low-rank signal."""
    m, n, r = 64, 64, 8

    def run_regime(pure_noise: bool) -> float:
        torch.manual_seed(123)
        base = nn.Linear(n, m, bias=False)
        nn.init.zeros_(base.weight)
        mod = LoRALinear(base, rank=r, alpha=r, init_mode="balanced", init_scale=0.1, track_cov=True)
        opt = GIFSODual([mod], lr=1e-2, weight_decay=0.0, momentum=0.85, rademacher_seed=123)
        u_star, _ = torch.linalg.qr(torch.randn(m, 3))
        v_star, _ = torch.linalg.qr(torch.randn(n, 3))
        W_star = 3.0 * (u_star @ v_star.T)
        g = torch.Generator().manual_seed(999)
        for _ in range(30):
            x = torch.randn(64, n, generator=g)
            y = torch.randn(64, m, generator=g) * 5.0 if pure_noise else (x @ W_star.T + torch.randn(64, m, generator=g) * 0.05)
            opt.zero_grad()
            (0.5 * ((mod(x[:32]) - y[:32]) ** 2).mean()).backward()
            gB1, gA1 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
            opt.zero_grad()
            (0.5 * ((mod(x[32:]) - y[32:]) ** 2).mean()).backward()
            gB2, gA2 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
            mod.lora_B.grad = 0.5 * (gB1 + gB2)
            mod.lora_A.grad = 0.5 * (gA1 + gA2)
            opt.step(split_grads={0: (gB1, gA1, gB2, gA2)})
        return opt.telemetry["snr_q"][-1]

    q_noise = run_regime(pure_noise=True)
    q_clean = run_regime(pure_noise=False)
    assert q_noise < 0.15, f"Expected q_spec < 0.15 on pure noise, got {q_noise:.4f}"
    assert q_clean > 0.85, f"Expected q_spec > 0.85 on clean signal, got {q_clean:.4f}"


def test_padding_mask_excludes_pad_tokens():
    torch.manual_seed(7)
    base = nn.Linear(16, 16, bias=False)
    mod = LoRALinear(base, rank=4, alpha=8.0, track_cov=True)
    mod.train()

    x = torch.zeros(2, 4, 16)
    x[:, :2, :] = 1.0      # Real tokens
    x[:, 2:, :] = 100.0    # Large [PAD] activations that must be excluded
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]])

    with active_token_mask([mod], mask):
        _ = mod(x)
    assert torch.allclose(mod.cov_diag, torch.ones(16), atol=1e-5)
    assert torch.allclose(mod.cov_mat, torch.ones(16, 16), atol=1e-5)


def test_all_variants_smoke_and_anchor_and_diagonal_fallback():
    for var in SUPPORTED_VARIANTS:
        torch.manual_seed(11)
        base = nn.Linear(32, 24, bias=False)
        mod = LoRALinear(base, rank=4, alpha=8.0, track_cov=True)
        head = nn.Linear(24, 2)
        opt = GIFSOOptimizer([mod], list(head.parameters()), variant=var, lr=5e-3, rademacher_seed=11)

        x = torch.randn(16, 32)
        y = torch.randint(0, 2, (16,))
        for st in range(3):
            if st == 2:
                mod.snapshot_anchor()
            opt.zero_grad()
            loss1 = nn.functional.cross_entropy(head(mod(x[:8])), y[:8])
            loss1.backward()
            gB1, gA1 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
            opt.zero_grad()
            loss2 = nn.functional.cross_entropy(head(mod(x[8:])), y[8:])
            loss2.backward()
            gB2, gA2 = mod.lora_B.grad.clone(), mod.lora_A.grad.clone()
            mod.lora_B.grad = 0.5 * (gB1 + gB2)
            mod.lora_A.grad = 0.5 * (gA1 + gA2)
            opt.step(split_grads={0: (gB1, gA1, gB2, gA2)})
        assert torch.isfinite(mod.lora_B).all() and torch.isfinite(mod.lora_A).all()

    # Verify O(n) diagonal fallback when in_features > 1024
    wide_base = nn.Linear(1056, 32, bias=False)
    wide_mod = LoRALinear(wide_base, rank=4, alpha=8.0, track_cov=True)
    assert not wide_mod.full_cov and wide_mod.cov_mat is None
    opt_wide = GIFSODual([wide_mod], lr=5e-3)
    xw = torch.randn(8, 1056)
    yw = torch.randn(8, 32)
    opt_wide.zero_grad()
    (0.5 * ((wide_mod(xw[:4]) - yw[:4]) ** 2).mean()).backward()
    gB1, gA1 = wide_mod.lora_B.grad.clone(), wide_mod.lora_A.grad.clone()
    opt_wide.zero_grad()
    (0.5 * ((wide_mod(xw[4:]) - yw[4:]) ** 2).mean()).backward()
    gB2, gA2 = wide_mod.lora_B.grad.clone(), wide_mod.lora_A.grad.clone()
    wide_mod.lora_B.grad = 0.5 * (gB1 + gB2)
    wide_mod.lora_A.grad = 0.5 * (gA1 + gA2)
    opt_wide.step(split_grads={0: (gB1, gA1, gB2, gA2)})
    assert torch.isfinite(wide_mod.lora_B).all() and torch.isfinite(wide_mod.lora_A).all()


def test_paired_statistics_and_holm():
    base = {str(i): 0.70 for i in range(12)}
    cand = {str(i): 0.72 + 0.001 * i for i in range(12)}
    st = paired_statistics(base, cand, direction="max")
    assert st["wins"] == 12
    assert abs(st["p_two_sided"] - 2.0 / (2 ** 12)) < 1e-6
    hb = holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.04})
    assert hb == {"a": 0.003, "b": 0.04, "c": 0.04}
