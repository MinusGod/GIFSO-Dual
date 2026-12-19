"""GIFSO-Dual, semantic component ablations, and external LoRA optimizer baselines.

Primary method (Algorithm 1 in the paper):
  - 'gifso_dual': Gauge-Invariant Functional Spectral Optimization with Dual-Factor Balanced
    Updates — FP64 triangular horizontal lifts, cross-fitted previous-basis spectral SNR q_spec,
    zero-hyperparameter smooth Empirical-Bayes shrinkage, O((m+n)r^2) Gram-trace quadratic
    trust-region step cap, and SNR-adaptive ridge-damped Cholesky functional whitening.

Semantic component ablations:
  - 'base': FP32 canonical balanced dual-factor polar updates (no whitening, no shrinkage).
  - 'hard_thresh': Base + hard-threshold split-batch spectral shrinkage.
  - 'fixed_ridge': FP32 damped lifts + fixed-ridge (lambda_0 = 0.25) Cholesky whitening +
    hard-threshold shrinkage (no cross-fitted SNR, no smooth EB, no quadratic cap).
  - 'unnorm_anchor': Fixed-Ridge + unnormalized prior-task trust-region anchoring.
  - 'frob_snr': FP64 triangular lifts & quadratic cap, with global Frobenius SNR and
    S^2 / (S^2 + nu^2) shrinkage instead of cross-fitted spectral SNR & smooth EB.

External baselines & controls:
  - 'adamw': Standard AdamW on LoRA factors and classification head.
  - 'lora_plus': LoRA+ asymmetric factor learning rates (lr_B = lora_plus_ratio * lr_A).
  - 'lora_pro': Faithful AdamW LoRA-Pro (1/s^2 scaling, exact tangent-projected equivalent
    gradient, Adam first/second moments).
  - 'fact_muon': Factorized Muon (independent 5-step Newton-Schulz on B and A, standard scaling).
  - 'fact_muon_matched': Factorized Muon with symmetric sqrt(n/r) A-factor scaling.
  - 'tan_frob': Quotient-manifold tangent-space Frobenius normalization (FP32 control).
  - 'frozen_backbone': Linear-probe control (freezes LoRA factors and trains only the head).
"""

import math
import torch
import torch.nn as nn

from .lora import LoRALinear

SUPPORTED_VARIANTS = (
    "gifso_dual",
    "base",
    "hard_thresh",
    "fixed_ridge",
    "unnorm_anchor",
    "frob_snr",
    "adamw",
    "lora_plus",
    "lora_pro",
    "fact_muon",
    "fact_muon_matched",
    "tan_frob",
    "frozen_backbone",
)

COV_VARIANTS = frozenset({"gifso_dual", "frob_snr", "fixed_ridge", "unnorm_anchor"})
SPLIT_VARIANTS = frozenset({"gifso_dual", "frob_snr", "hard_thresh", "fixed_ridge", "unnorm_anchor"})


def _newton_schulz_polar(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Standard Muon quintic Newton-Schulz polar orthogonalization in FP32."""
    X = G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    norm = X.norm()
    if norm < eps:
        return torch.zeros_like(G)
    X = X / (norm + eps)
    a, b, c = (3.4445, -4.7750, 2.0315)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _solve_damped_right(G_B: torch.Tensor, R_A: torch.Tensor, delta: float) -> torch.Tensor:
    """Compute G_B @ R_A^{-1} with Tikhonov damping in FP32."""
    r = R_A.shape[0]
    gram = R_A @ R_A.T + delta * torch.eye(r, dtype=torch.float32, device=R_A.device)
    return G_B @ (R_A.T @ torch.linalg.inv(gram))


def _solve_damped_left(R_B: torch.Tensor, G_A: torch.Tensor, delta: float) -> torch.Tensor:
    """Compute R_B^{-T} @ G_A with Tikhonov damping in FP32."""
    r = R_B.shape[0]
    gram = R_B @ R_B.T + delta * torch.eye(r, dtype=torch.float32, device=R_B.device)
    return (torch.linalg.inv(gram) @ R_B) @ G_A


def _build_tangent_core(
    B: torch.Tensor,
    A: torch.Tensor,
    G_B: torch.Tensor,
    G_A: torch.Tensor,
    delta: float = 1e-6,
    scale: float = 1.0,
) -> dict:
    """Orthonormal 2r x 2r tangent-space factorization of P_T(G) for the Tan-Frob control."""
    B_f = B.detach().to("cpu", dtype=torch.float32)
    A_f = A.detach().to("cpu", dtype=torch.float32)
    inv_s = 1.0 / max(scale, 1e-12)
    GB_f = G_B.detach().to("cpu", dtype=torch.float32) * inv_s
    GA_f = G_A.detach().to("cpu", dtype=torch.float32) * inv_s

    Q_B, R_B = torch.linalg.qr(B_f, mode="reduced")
    Q_A, R_A = torch.linalg.qr(A_f.T, mode="reduced")
    G_QA = _solve_damped_right(GB_f, R_A, delta)
    QB_G = _solve_damped_left(R_B, GA_f, delta)
    M = 0.5 * (Q_B.T @ G_QA + QB_G @ Q_A)

    U_res = G_QA - Q_B @ (Q_B.T @ G_QA)
    V_res = QB_G.T - Q_A @ (Q_A.T @ QB_G.T)
    Q_Bp, R_Bp = torch.linalg.qr(U_res, mode="reduced")
    Q_Ap, R_Ap = torch.linalg.qr(V_res, mode="reduced")

    Q_Bp = Q_Bp - Q_B @ (Q_B.T @ Q_Bp)
    Q_Bp, R_Bp2 = torch.linalg.qr(Q_Bp, mode="reduced")
    R_Bp = R_Bp2 @ R_Bp

    Q_Ap = Q_Ap - Q_A @ (Q_A.T @ Q_Ap)
    Q_Ap, R_Ap2 = torch.linalg.qr(Q_Ap, mode="reduced")
    R_Ap = R_Ap2 @ R_Ap

    r = B_f.shape[1]
    U_tilde = torch.cat([Q_B, Q_Bp], dim=1)
    V_tilde = torch.cat([Q_A, Q_Ap], dim=1)
    K = torch.zeros(2 * r, 2 * r, dtype=torch.float32)
    K[:r, :r] = M
    K[:r, r:] = R_Ap.T
    K[r:, :r] = R_Bp

    W_core = torch.zeros(2 * r, 2 * r, dtype=torch.float32)
    W_core[:r, :r] = R_B @ R_A.T
    return {"U_tilde": U_tilde, "V_tilde": V_tilde, "K": K, "W_core": W_core, "r": r}


def _retract_rank_r(
    mod: LoRALinear,
    core: dict,
    step_core: torch.Tensor,
    lr: float,
    weight_decay: float = 0.0,
) -> float:
    """Eckart-Young rank-r retraction in the 2r x 2r orthonormal basis."""
    r = core["r"]
    C_new = (1.0 - lr * weight_decay) * core["W_core"] - lr * step_core
    U_c, S_c, Vh_c = torch.linalg.svd(C_new, full_matrices=False)
    trunc_err = float(S_c[r].item() / (S_c[0].item() + 1e-12)) if S_c.numel() > r else 0.0
    sqrt_S = torch.sqrt(torch.clamp(S_c[:r], min=1e-10))
    B_new = (core["U_tilde"] @ U_c[:, :r]) * sqrt_S.unsqueeze(0)
    A_new = sqrt_S.unsqueeze(1) * (Vh_c[:r, :] @ core["V_tilde"].T)
    with torch.no_grad():
        mod.lora_B.copy_(B_new.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        mod.lora_A.copy_(A_new.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
    return trunc_err


class GIFSOOptimizer:
    """Unified optimizer implementing GIFSO-Dual, its semantic ablations, and LoRA baselines."""

    def __init__(
        self,
        lora_modules: list[LoRALinear],
        head_params: list[nn.Parameter] | None = None,
        variant: str = "gifso_dual",
        lr: float = 6e-3,
        head_lr: float | None = None,
        weight_decay: float = 1e-2,
        momentum: float = 0.85,
        delta: float = 1e-5,
        shrink_tau: float = 1.0,
        cov_power: float = 1.0,
        cov_damping: float = 0.25,
        anchor_strength: float = 3.0,
        lora_plus_ratio: float = 4.0,
        cov_refresh_every: int = 10,
        rademacher_seed: int = 2026,
    ):
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Supported: {SUPPORTED_VARIANTS}")

        self.lora_modules = list(lora_modules)
        self.head_params = [p for p in (head_params or []) if p.requires_grad]
        self.variant = variant
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.delta = delta
        self.shrink_tau = shrink_tau
        self.cov_power = cov_power
        self.cov_damping = cov_damping
        self.anchor_strength = anchor_strength
        self.lora_plus_ratio = lora_plus_ratio
        self.cov_refresh_every = cov_refresh_every
        self.rademacher_seed = int(rademacher_seed)
        self._rademacher_rng = torch.Generator(device="cpu").manual_seed(self.rademacher_seed)
        self.step_count = 0
        self.telemetry: dict[str, list[float]] = {
            "eff_rank": [],
            "mean_shrink": [],
            "snr_med": [],
            "trunc_err": [],
            "upd_norm": [],
            "snr_q": [],
            "cap_ratio": [],
        }

        h_lr = head_lr if head_lr is not None else (lr if variant in ("adamw", "lora_plus") else 3e-3)
        self.head_opt = (
            torch.optim.AdamW(self.head_params, lr=h_lr, weight_decay=weight_decay)
            if self.head_params
            else None
        )

        self.lora_opt = None
        if variant == "adamw":
            params = [p for m in self.lora_modules for p in (m.lora_A, m.lora_B)]
            self.lora_opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        elif variant == "lora_plus":
            params_a = [m.lora_A for m in self.lora_modules]
            params_b = [m.lora_B for m in self.lora_modules]
            self.lora_opt = torch.optim.AdamW(
                [
                    {"params": params_a, "lr": lr},
                    {"params": params_b, "lr": lr * lora_plus_ratio},
                ],
                weight_decay=weight_decay,
            )

        self.state: dict[int, dict] = {}
        for i, m in enumerate(self.lora_modules):
            self.state[i] = {
                "m_B": torch.zeros_like(m.lora_B, device="cpu", dtype=torch.float32),
                "m_A": torch.zeros_like(m.lora_A, device="cpu", dtype=torch.float32),
                "v_B": torch.zeros_like(m.lora_B, device="cpu", dtype=torch.float32),
                "v_A": torch.zeros_like(m.lora_A, device="cpu", dtype=torch.float32),
                "M_U": None,
                "M_C": None,
                "M_V": None,
                "L_X": None,
                "L_X_inv": None,
                "L_X_64": None,
                "L_X_inv_64": None,
                "snr_q": 0.5,
                "cf_p_ema": 0.0,
                "cf_n_ema": 0.0,
                "cf_steps": 0,
                "dual": {},
            }

    def _draw_rademacher(self) -> float:
        """Draw an isolated i.i.d. Rademacher sign in {-1.0, +1.0} from the optimizer's own RNG."""
        bit = int(torch.randint(0, 2, (1,), generator=self._rademacher_rng).item())
        return 1.0 if bit == 1 else -1.0

    def zero_grad(self):
        if self.head_opt is not None:
            self.head_opt.zero_grad(set_to_none=True)
        if self.lora_opt is not None:
            self.lora_opt.zero_grad(set_to_none=True)
        for m in self.lora_modules:
            m.lora_A.grad = None
            m.lora_B.grad = None

    def set_lr(self, lr: float, head_lr: float | None = None):
        """Update effective learning rate cleanly for cosine/warmup schedules."""
        self.lr = lr
        if self.lora_opt is not None:
            for pg_i, pg in enumerate(self.lora_opt.param_groups):
                mult = self.lora_plus_ratio if (self.variant == "lora_plus" and pg_i == 1) else 1.0
                pg["lr"] = lr * mult
        if self.head_opt is not None and head_lr is not None:
            for pg in self.head_opt.param_groups:
                pg["lr"] = head_lr

    def _functional_metric_diag_fp32(self, mod: LoRALinear):
        """Diagonal covariance fallback when in_features > 1024 (FP32 ablations)."""
        diag = mod.cov_diag.detach().to("cpu", dtype=torch.float32)
        diag_n = diag / (diag.mean() + 1e-8)
        base_eff = diag_n + self.cov_damping
        if mod.has_anchor.item():
            anchor = mod.anchor_cov_diag.detach().to("cpu", dtype=torch.float32)
            anch_n = anchor / (anchor.mean() + 1e-8)
            eff = base_eff + self.anchor_strength * anch_n
            if self.variant == "unnorm_anchor":
                eff = eff / (base_eff.mean() + 1e-8)
            else:
                eff = eff / (eff.mean() + 1e-8)
        else:
            eff = base_eff / (base_eff.mean() + 1e-8)
        ms = torch.pow(eff, 0.5 * self.cov_power)
        mis = 1.0 / (ms + 1e-8)
        return ms, mis

    def _functional_metric_diag_fp64(self, mod: LoRALinear, snr_q: float):
        """Diagonal covariance fallback when in_features > 1024 (FP64 GIFSO-Dual / Frob-SNR)."""
        diag = mod.cov_diag.detach().cpu().double()
        diag_n = diag / max(float(diag.mean().item()), 1e-12)
        q = max(0.0, min(1.0, float(snr_q)))
        id_w = 1.0 - 0.75 * q
        if mod.has_anchor.item():
            anc = mod.anchor_cov_diag.detach().cpu().double()
            anc_n = anc / max(float(anc.mean().item()), 1e-12)
            eff = q * (diag_n + self.anchor_strength * anc_n) + id_w
            base_tr = float((q * diag_n + id_w).mean().item())
            eff = eff / max(base_tr, 1e-12)
        else:
            eff = q * diag_n + id_w
            eff = eff / max(float(eff.mean().item()), 1e-12)
        ms = torch.sqrt(torch.clamp(eff, min=1e-12))
        mis = 1.0 / ms
        return ms, mis

    def _full_functional_cholesky_fp32(self, idx: int, mod: LoRALinear):
        """Fixed-ridge FP32 Cholesky metric M_X = C_bar + lambda_0 I (with optional anchor)."""
        st = self.state[idx]
        if (
            st["L_X"] is not None
            and self.step_count > 1
            and (self.step_count % self.cov_refresh_every != 0)
        ):
            return st["L_X"], st["L_X_inv"]
        if not getattr(mod, "full_cov", False) or mod.cov_mat is None:
            return None, None
        n = mod.in_features
        cov = mod.cov_mat.detach().to("cpu", dtype=torch.float32)
        cov = 0.5 * (cov + cov.T)
        tr_mean = float(torch.trace(cov).item()) / max(n, 1)
        cov_n = cov / max(tr_mean, 1e-8)
        eye = torch.eye(n, dtype=torch.float32)
        if mod.has_anchor.item() and mod.anchor_cov_mat is not None:
            anc = mod.anchor_cov_mat.detach().to("cpu", dtype=torch.float32)
            anc = 0.5 * (anc + anc.T)
            anc_n = anc / max(float(torch.trace(anc).item()) / max(n, 1), 1e-8)
            M = cov_n + self.anchor_strength * anc_n + self.cov_damping * eye
            if self.variant != "unnorm_anchor":
                M = M / max(float(torch.trace(M).item()) / max(n, 1), 1e-8)
            else:
                base_tr = float(torch.trace(cov_n + self.cov_damping * eye).item()) / max(n, 1)
                M = M / max(base_tr, 1e-8)
        else:
            M = cov_n + self.cov_damping * eye
            M = M / max(float(torch.trace(M).item()) / max(n, 1), 1e-8)
        try:
            L = torch.linalg.cholesky(M)
            L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
        except RuntimeError:
            M = M + 0.1 * eye
            L = torch.linalg.cholesky(M)
            L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
        st["L_X"], st["L_X_inv"] = L, L_inv
        return L, L_inv

    def _full_functional_cholesky_fp64(self, idx: int, mod: LoRALinear, snr_q: float):
        """FP64 SNR-adaptive ridge-damped Cholesky metric: M_X(q) = q * C_bar + (1 - 0.75 * q) * I.

        At q = 1 (clean high-SNR): M_X = C_bar + 0.25 I.
        At q = 0 (pure noise / low-SNR): M_X = I (smoothly disables whitening).
        """
        st = self.state[idx]
        if (
            st["L_X_64"] is not None
            and self.step_count > 1
            and (self.step_count % self.cov_refresh_every != 0)
        ):
            return st["L_X_64"], st["L_X_inv_64"], False
        if not getattr(mod, "full_cov", False) or mod.cov_mat is None:
            return None, None, False
        n = mod.in_features
        cov = mod.cov_mat.detach().cpu().double()
        cov = 0.5 * (cov + cov.T)
        tr_mean = float(torch.trace(cov).item()) / max(n, 1)
        cov_n = cov / max(tr_mean, 1e-12)
        eye = torch.eye(n, dtype=torch.float64)
        q = max(0.0, min(1.0, float(snr_q)))
        id_w = 1.0 - 0.75 * q
        if mod.has_anchor.item() and mod.anchor_cov_mat is not None:
            anc = mod.anchor_cov_mat.detach().cpu().double()
            anc = 0.5 * (anc + anc.T)
            anc_n = anc / max(float(torch.trace(anc).item()) / max(n, 1), 1e-12)
            M = q * (cov_n + self.anchor_strength * anc_n) + id_w * eye
            base_tr = float(torch.trace(q * cov_n + id_w * eye).item()) / max(n, 1)
            M = M / max(base_tr, 1e-12)
        else:
            M = q * cov_n + id_w * eye
            M = M / max(float(torch.trace(M).item()) / max(n, 1), 1e-12)
        try:
            L = torch.linalg.cholesky(M)
            L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
        except RuntimeError:
            M = M + 0.05 * eye
            L = torch.linalg.cholesky(M)
            L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
        st["L_X_64"], st["L_X_inv_64"] = L, L_inv
        return L, L_inv, True

    def _step_fp32_ablations(self, split_grads):
        """FP32 dual-factor ablations: 'base', 'hard_thresh', 'fixed_ridge', 'unnorm_anchor'."""
        use_shrink = self.variant in ("hard_thresh", "fixed_ridge", "unnorm_anchor")
        use_cov = self.variant in ("fixed_ridge", "unnorm_anchor")
        eff_ranks, shrinks, snrs, upd_norms = [], [], [], []

        for i, m in enumerate(self.lora_modules):
            if m.lora_B.grad is None or m.lora_A.grad is None:
                continue
            B = m.lora_B.detach().to("cpu", dtype=torch.float32)
            A = m.lora_A.detach().to("cpu", dtype=torch.float32)
            inv_s = 1.0 / max(m.scale, 1e-12)
            r = m.rank

            if split_grads is not None and i in split_grads:
                gB1, gA1, gB2, gA2 = split_grads[i]
                GB1 = gB1.detach().to("cpu", dtype=torch.float32) * inv_s
                GA1 = gA1.detach().to("cpu", dtype=torch.float32) * inv_s
                GB2 = gB2.detach().to("cpu", dtype=torch.float32) * inv_s
                GA2 = gA2.detach().to("cpu", dtype=torch.float32) * inv_s
                has_split = True
            else:
                GB1 = GB2 = m.lora_B.grad.detach().to("cpu", dtype=torch.float32) * inv_s
                GA1 = GA2 = m.lora_A.grad.detach().to("cpu", dtype=torch.float32) * inv_s
                has_split = False

            L_X, L_X_inv = self._full_functional_cholesky_fp32(i, m) if use_cov else (None, None)
            if L_X is not None:
                A_w = A @ L_X
                GA1 = GA1 @ L_X_inv.T
                GA2 = GA2 @ L_X_inv.T
            elif use_cov:
                ms, mis = self._functional_metric_diag_fp32(m)
                A_w = A * ms.unsqueeze(0)
                GA1 = GA1 * mis.unsqueeze(0)
                GA2 = GA2 * mis.unsqueeze(0)
            else:
                A_w = A

            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A_w.T, mode="reduced")
            Uc, S0, Vhc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            sqrt_S0 = torch.sqrt(torch.clamp(S0, min=self.delta))
            U0 = Qb @ Uc
            V0 = Qa @ Vhc.T
            B_bal = U0 * sqrt_S0.unsqueeze(0)
            A_bal = sqrt_S0.unsqueeze(1) * V0.T

            eye = torch.eye(r, dtype=torch.float32)
            inv_Ra = Ra.T @ torch.linalg.inv(Ra @ Ra.T + self.delta * eye)
            inv_RbT = torch.linalg.inv(Rb @ Rb.T + self.delta * eye) @ Rb

            HB1 = (GB1 @ inv_Ra) @ Vhc.T
            HB2 = (GB2 @ inv_Ra) @ Vhc.T
            HA1 = Uc.T @ (inv_RbT @ GA1)
            HA2 = Uc.T @ (inv_RbT @ GA2)

            HB_cur = 0.5 * (HB1 + HB2)
            HA_cur = 0.5 * (HA1 + HA2)
            xi = self._draw_rademacher()
            NB_cur = xi * 0.5 * (HB1 - HB2)
            NA_cur = xi * 0.5 * (HA1 - HA2)

            dst = self.state[i]["dual"]
            if self.momentum > 0.0 and "MB" in dst:
                R_V = dst["V0"].T @ V0
                R_U = U0.T @ dst["U0"]
                MB = self.momentum * (dst["MB"] @ R_V) + (1.0 - self.momentum) * HB_cur
                MA = self.momentum * (R_U @ dst["MA"]) + (1.0 - self.momentum) * HA_cur
                NB = self.momentum * (dst["NB"] @ R_V) + (1.0 - self.momentum) * NB_cur
                NA = self.momentum * (R_U @ dst["NA"]) + (1.0 - self.momentum) * NA_cur
            elif self.momentum > 0.0:
                MB = (1.0 - self.momentum) * HB_cur
                MA = (1.0 - self.momentum) * HA_cur
                NB = (1.0 - self.momentum) * NB_cur
                NA = (1.0 - self.momentum) * NA_cur
            else:
                MB, MA, NB, NA = HB_cur, HA_cur, NB_cur, NA_cur
            dst["U0"], dst["V0"] = U0, V0
            dst["MB"], dst["MA"], dst["NB"], dst["NA"] = MB, MA, NB, NA

            bc1 = 1.0 - (self.momentum ** self.step_count) if self.momentum > 0.0 else 1.0
            MB_bc, MA_bc = MB / bc1, MA / bc1
            NB_bc, NA_bc = NB / bc1, NA / bc1

            def shape_factor(M, N):
                wide = M.shape[0] < M.shape[1]
                Mt = M.T if wide else M
                Nt = N.T if wide else N
                if use_shrink and has_split:
                    Q, _ = torch.linalg.qr(torch.cat([Mt, Nt], dim=1), mode="reduced")
                    Km = Q.T @ Mt
                    Kn = Q.T @ Nt
                    U, S, Vh = torch.linalg.svd(Km, full_matrices=False)
                    s_max = float(S[0].item())
                    if s_max < 1e-10:
                        return torch.zeros_like(M), 0.0, 0.0, 0.0
                    p = S / (S.sum() + 1e-12)
                    er = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
                    Sn = torch.linalg.svdvals(Kn)
                    N_rot = U.T @ Kn @ Vh.T
                    n_dir_sq = torch.diagonal(N_rot) ** 2
                    nu_sq = 0.5 * (Sn * Sn) + 0.5 * n_dir_sq
                    sig_sq = S * S
                    snr_val = float((sig_sq / (nu_sq + 1e-12)).median().item())
                    phi = torch.clamp(1.0 - self.shrink_tau * nu_sq / (sig_sq + 1e-12), min=0.0, max=1.0)
                    floor = 0.05 * (sig_sq / (sig_sq + nu_sq + 1e-12))
                    w = phi + (1.0 - phi) * floor
                    w = torch.where(S > 1e-6 * s_max, w, torch.zeros_like(w))
                    out_t = (Q @ (U * w.unsqueeze(0))) @ Vh
                    return (out_t.T if wide else out_t), er, float(w.mean().item()), snr_val
                else:
                    Q, Rm = torch.linalg.qr(Mt, mode="reduced")
                    U, S, Vh = torch.linalg.svd(Rm, full_matrices=False)
                    s_max = float(S[0].item())
                    if s_max < 1e-10:
                        return torch.zeros_like(M), 0.0, 0.0, 0.0
                    p = S / (S.sum() + 1e-12)
                    er = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
                    w = torch.where(S > 1e-6 * s_max, torch.ones_like(S), torch.zeros_like(S))
                    out_t = (Q @ (U * w.unsqueeze(0))) @ Vh
                    return (out_t.T if wide else out_t), er, 1.0, 0.0

            step_B, er_b, sh_b, snr_b = shape_factor(MB_bc, NB_bc)
            step_A, er_a, sh_a, snr_a = shape_factor(MA_bc, NA_bc)

            scale_b = math.sqrt(max(1.0, m.out_features / r))
            scale_a = math.sqrt(max(1.0, m.in_features / r))
            B_new = (1.0 - self.lr * self.weight_decay) * B_bal - self.lr * scale_b * step_B
            A_w_new = (1.0 - self.lr * self.weight_decay) * A_bal - self.lr * scale_a * step_A

            if L_X_inv is not None:
                A_new = A_w_new @ L_X_inv
            elif use_cov:
                _, mis = self._functional_metric_diag_fp32(m)
                A_new = A_w_new * mis.unsqueeze(0)
            else:
                A_new = A_w_new

            with torch.no_grad():
                delta_w_step = m.scale * (B_new @ A_new - B @ A)
                upd_norms.append(float(torch.linalg.norm(delta_w_step).item()))
                m.lora_B.copy_(B_new.to(dtype=m.lora_B.dtype).to(m.lora_B.device))
                m.lora_A.copy_(A_new.to(dtype=m.lora_A.dtype).to(m.lora_A.device))

            eff_ranks.append(0.5 * (er_b + er_a))
            shrinks.append(0.5 * (sh_b + sh_a))
            snrs.append(0.5 * (snr_b + snr_a))

        if eff_ranks:
            self.telemetry["eff_rank"].append(sum(eff_ranks) / len(eff_ranks))
            self.telemetry["mean_shrink"].append(sum(shrinks) / len(shrinks))
            self.telemetry["snr_med"].append(sum(snrs) / len(snrs))
            self.telemetry["trunc_err"].append(0.0)
            self.telemetry["upd_norm"].append(sum(upd_norms) / len(upd_norms))

    def _step_gifso_dual(self, split_grads):
        """FP64 GIFSO-Dual (Algorithm 1) and its Frob-SNR (FP64) ablation."""
        use_crossfit = self.variant == "gifso_dual"
        eff_ranks, shrinks, snrs, upd_norms, q_vals, cap_ratios = [], [], [], [], [], []
        eps = 1e-12
        beta = self.momentum
        t_step = self.step_count
        if beta > 0.0:
            bc1 = 1.0 - (beta ** t_step)
            var_ratio = ((1.0 - beta) / (1.0 + beta)) * (1.0 - (beta ** (2 * t_step))) / max(bc1 * bc1, eps)
            n_eff = max(1.0, 1.0 / max(var_ratio, eps))
        else:
            bc1 = 1.0
            n_eff = 1.0

        for i, m in enumerate(self.lora_modules):
            if m.lora_B.grad is None or m.lora_A.grad is None:
                continue
            B = m.lora_B.detach().cpu().double()
            A = m.lora_A.detach().cpu().double()
            inv_s = 1.0 / max(float(m.scale), 1e-12)
            r = m.rank

            if split_grads is not None and i in split_grads:
                gB1, gA1, gB2, gA2 = split_grads[i]
                GB1 = gB1.detach().cpu().double() * inv_s
                GA1 = gA1.detach().cpu().double() * inv_s
                GB2 = gB2.detach().cpu().double() * inv_s
                GA2 = gA2.detach().cpu().double() * inv_s
                has_split = True
            else:
                GB1 = GB2 = m.lora_B.grad.detach().cpu().double() * inv_s
                GA1 = GA2 = m.lora_A.grad.detach().cpu().double() * inv_s
                has_split = False

            st_mod = self.state[i]
            prev_L = st_mod["L_X_64"]
            L_X, L_X_inv, refreshed = self._full_functional_cholesky_fp64(i, m, st_mod["snr_q"])
            diag_mis = None
            if L_X is not None:
                A_w = A @ L_X
                GA1 = GA1 @ L_X_inv.T
                GA2 = GA2 @ L_X_inv.T
            elif m.track_cov:
                diag_ms, diag_mis = self._functional_metric_diag_fp64(m, st_mod["snr_q"])
                A_w = A * diag_ms.unsqueeze(0)
                GA1 = GA1 * diag_mis.unsqueeze(0)
                GA2 = GA2 * diag_mis.unsqueeze(0)
            else:
                A_w = A

            # Step 3: Canonical balanced gauge in FP64
            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A_w.T, mode="reduced")
            Uc, S0, Vhc = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            sqrt_S0 = torch.sqrt(torch.clamp(S0, min=1e-14))
            U0 = Qb @ Uc
            V0 = Qa @ Vhc.T
            B0 = U0 * sqrt_S0.unsqueeze(0)
            A0 = sqrt_S0.unsqueeze(1) * V0.T

            # Step 4: Exact FP64 triangular horizontal lifts
            def _solve_right_inv(G_mat, R_tri):
                try:
                    return torch.linalg.solve_triangular(R_tri.T, G_mat.T, upper=False).T
                except RuntimeError:
                    return G_mat @ torch.linalg.pinv(R_tri, rcond=1e-12)

            def _solve_left_invT(R_tri, G_mat):
                try:
                    return torch.linalg.solve_triangular(R_tri.T, G_mat, upper=False)
                except RuntimeError:
                    return torch.linalg.pinv(R_tri.T, rcond=1e-12) @ G_mat

            HB1 = _solve_right_inv(GB1, Ra) @ Vhc.T
            HB2 = _solve_right_inv(GB2, Ra) @ Vhc.T
            HA1 = Uc.T @ _solve_left_invT(Rb, GA1)
            HA2 = Uc.T @ _solve_left_invT(Rb, GA2)

            HB_cur = 0.5 * (HB1 + HB2)
            HA_cur = 0.5 * (HA1 + HA2)
            DB_cur = 0.5 * (HB1 - HB2)
            DA_cur = 0.5 * (HA1 - HA2)
            xi = self._draw_rademacher()
            NB_cur = xi * DB_cur
            NA_cur = xi * DA_cur

            dst = st_mod["dual"]

            # Step 5: Cross-fitted previous-basis spectral SNR q_spec (Proposition 1, Eq. 5)
            if use_crossfit and has_split and "U_prev_B" in dst and "U_prev_A" in dst:
                R_V_cf = dst["V0"].T @ V0
                R_U_cf = U0.T @ dst["U0"]
                V_tr_B = R_V_cf.T @ dst["V_prev_B"]
                U_tr_B = dst["U_prev_B"]
                P_B_mat = U_tr_B.T @ HB_cur @ V_tr_B
                N_B_mat = U_tr_B.T @ DB_cur @ V_tr_B
                h_B = dst["S_prev_B"] ** 2
                P_b = float((h_B * (torch.diagonal(P_B_mat) ** 2)).sum().item())
                N_b = float((h_B * (torch.diagonal(N_B_mat) ** 2)).sum().item())

                V_tr_A = R_U_cf @ dst["V_prev_A"]
                U_tr_A = dst["U_prev_A"]
                HA_t = HA_cur.T
                DA_t = DA_cur.T
                if refreshed and prev_L is not None and L_X_inv is not None:
                    T_L = L_X_inv @ prev_L
                    U_tr_A = T_L.T @ U_tr_A
                    U_tr_A, _ = torch.linalg.qr(U_tr_A, mode="reduced")
                P_A_mat = U_tr_A.T @ HA_t @ V_tr_A
                N_A_mat = U_tr_A.T @ DA_t @ V_tr_A
                h_A_w = dst["S_prev_A"] ** 2
                P_a = float((h_A_w * (torch.diagonal(P_A_mat) ** 2)).sum().item())
                N_a = float((h_A_w * (torch.diagonal(N_A_mat) ** 2)).sum().item())

                P_tot = P_b + P_a
                N_tot = N_b + N_a
                st_mod["cf_steps"] += 1
                ema_b = 0.90
                st_mod["cf_p_ema"] = ema_b * st_mod["cf_p_ema"] + (1.0 - ema_b) * P_tot
                st_mod["cf_n_ema"] = ema_b * st_mod["cf_n_ema"] + (1.0 - ema_b) * N_tot
                bc_q = 1.0 - (ema_b ** st_mod["cf_steps"])
                P_bar = st_mod["cf_p_ema"] / max(bc_q, eps)
                N_bar = st_mod["cf_n_ema"] / max(bc_q, eps)
                n_ema = min(float(st_mod["cf_steps"]), (1.0 + ema_b) / (1.0 - ema_b))
                se_floor = N_bar / math.sqrt(max(n_ema, 1.0))
                d_tot = max(P_bar - N_bar - se_floor, 0.0)
                q_spec = (
                    d_tot / (d_tot + (N_bar / math.sqrt(n_eff)) + eps)
                    if (d_tot + N_bar) > eps
                    else 0.0
                )
                st_mod["snr_q"] = max(0.0, min(1.0, q_spec))

            # Step 6: Two-stream Rademacher momentum with frame transport & metric realignment
            if beta > 0.0 and "MB" in dst:
                R_V = dst["V0"].T @ V0
                R_U = U0.T @ dst["U0"]
                prev_MA = dst["MA"]
                prev_NA = dst["NA"]
                if refreshed and prev_L is not None and L_X_inv is not None:
                    T_L = prev_L.T @ L_X_inv.T
                    prev_MA = prev_MA @ T_L
                    prev_NA = prev_NA @ T_L
                MB = beta * (dst["MB"] @ R_V) + (1.0 - beta) * HB_cur
                MA = beta * (R_U @ prev_MA) + (1.0 - beta) * HA_cur
                NB = beta * (dst["NB"] @ R_V) + (1.0 - beta) * NB_cur
                NA = beta * (R_U @ prev_NA) + (1.0 - beta) * NA_cur
            elif beta > 0.0:
                MB = (1.0 - beta) * HB_cur
                MA = (1.0 - beta) * HA_cur
                NB = (1.0 - beta) * NB_cur
                NA = (1.0 - beta) * NA_cur
            else:
                MB, MA, NB, NA = HB_cur, HA_cur, NB_cur, NA_cur
            dst["U0"], dst["V0"] = U0, V0
            dst["MB"], dst["MA"], dst["NB"], dst["NA"] = MB, MA, NB, NA

            MB_bc, MA_bc = MB / bc1, MA / bc1
            NB_bc, NA_bc = NB / bc1, NA / bc1

            if (not use_crossfit) and has_split:
                sig_e = float((MB_bc * MB_bc).sum().item() + (MA_bc * MA_bc).sum().item())
                noi_e = float((NB_bc * NB_bc).sum().item() + (NA_bc * NA_bc).sum().item())
                q_cur = max(0.0, min(1.0, 1.0 - noi_e / (sig_e + eps)))
                st_mod["snr_q"] = 0.85 * st_mod["snr_q"] + 0.15 * q_cur
            q_vals.append(st_mod["snr_q"])

            # Step 7: Smooth positive-part Empirical-Bayes shrinkage in joint 2r basis
            def shape_eb(M, N):
                wide = M.shape[0] < M.shape[1]
                Mt = M.T if wide else M
                Nt = N.T if wide else N
                if has_split:
                    Q, _ = torch.linalg.qr(torch.cat([Mt, Nt], dim=1), mode="reduced")
                    Km = Q.T @ Mt
                    Kn = Q.T @ Nt
                    U, S, Vh = torch.linalg.svd(Km, full_matrices=False)
                    s_max = float(S[0].item())
                    if s_max < 1e-12:
                        return torch.zeros_like(M), 0.0, 0.0, 0.0, None
                    p = S / (S.sum() + eps)
                    er = float(torch.exp(-(p * torch.log(p + eps)).sum()).item())
                    Sn = torch.linalg.svdvals(Kn)
                    N_rot = U.T @ Kn @ Vh.T
                    n_dir_sq = torch.diagonal(N_rot) ** 2
                    nu_sq = 0.5 * (Sn * Sn) + 0.5 * n_dir_sq
                    sig_sq = S * S
                    snr_val = float((sig_sq / (nu_sq + eps)).median().item())
                    if use_crossfit:
                        d_k = sig_sq - nu_sq
                        T_k = 0.5 * (d_k + torch.sqrt(d_k * d_k + (4.0 * nu_sq * nu_sq) / (n_eff * n_eff)))
                        w = T_k / (T_k + nu_sq + eps)
                    else:
                        w = sig_sq / (sig_sq + nu_sq + eps)
                    w = torch.where(S > 1e-8 * s_max, w, torch.zeros_like(w))
                    U_amb = Q @ U
                    out_t = (U_amb * w.unsqueeze(0)) @ Vh
                    basis_info = (U_amb, S, Vh.T)
                    return (out_t.T if wide else out_t), er, float(w.mean().item()), snr_val, basis_info
                else:
                    Q, Rm = torch.linalg.qr(Mt, mode="reduced")
                    U, S, Vh = torch.linalg.svd(Rm, full_matrices=False)
                    s_max = float(S[0].item())
                    if s_max < 1e-12:
                        return torch.zeros_like(M), 0.0, 0.0, 0.0, None
                    p = S / (S.sum() + eps)
                    er = float(torch.exp(-(p * torch.log(p + eps)).sum()).item())
                    w = torch.where(S > 1e-8 * s_max, torch.ones_like(S), torch.zeros_like(S))
                    U_amb = Q @ U
                    out_t = (U_amb * w.unsqueeze(0)) @ Vh
                    return (out_t.T if wide else out_t), er, 1.0, 0.0, (U_amb, S, Vh.T)

            step_B, er_b, sh_b, snr_b, b_info = shape_eb(MB_bc, NB_bc)
            step_A, er_a, sh_a, snr_a, a_info = shape_eb(MA_bc, NA_bc)
            if use_crossfit and b_info is not None and a_info is not None:
                dst["U_prev_B"], dst["S_prev_B"], dst["V_prev_B"] = b_info
                dst["U_prev_A"], dst["S_prev_A"], dst["V_prev_A"] = a_info

            p_B = math.sqrt(max(1.0, m.out_features / r)) * step_B
            h_A = math.sqrt(max(1.0, m.in_features / r)) * step_A
            d = 1.0 - self.lr * self.weight_decay

            # Step 8: Exact O((m+n)r^2) GL(r)-invariant Gram-trace quadratic trust-region cap (Eqs. 3-4)
            Gp = p_B.T @ p_B
            Gh = h_A @ h_A.T
            GA0 = A0 @ A0.T
            GB0 = B0.T @ B0
            CpB = p_B.T @ B0
            ChA = h_A @ A0.T
            f_sq = (d * d) * (
                float((Gp * GA0).sum().item())
                + float((GB0 * Gh).sum().item())
                + 2.0 * float((CpB * ChA.T).sum().item())
            )
            c_sq = float((Gp * Gh).sum().item())
            f_norm = math.sqrt(max(f_sq, 0.0))
            c_norm = math.sqrt(max(c_sq, 0.0))

            R_cap = self.lr * math.sqrt(float(min(m.out_features, m.in_features)))
            if f_norm + c_norm > eps:
                t_eff = min(
                    self.lr,
                    (2.0 * R_cap) / (f_norm + math.sqrt(f_norm * f_norm + 4.0 * c_norm * R_cap) + eps),
                )
            else:
                t_eff = self.lr
            cap_ratios.append(t_eff / max(self.lr, eps))

            # Step 9: Dual-factor balanced update & inverse whitening
            B_new = d * B0 - t_eff * p_B
            A_w_new = d * A0 - t_eff * h_A
            if L_X_inv is not None:
                A_new = A_w_new @ L_X_inv
            elif diag_mis is not None:
                A_new = A_w_new * diag_mis.unsqueeze(0)
            else:
                A_new = A_w_new

            with torch.no_grad():
                delta_w_step = m.scale * (B_new @ A_new - B @ A)
                upd_norms.append(float(torch.linalg.norm(delta_w_step).item()))
                m.lora_B.copy_(B_new.to(dtype=m.lora_B.dtype).to(m.lora_B.device))
                m.lora_A.copy_(A_new.to(dtype=m.lora_A.dtype).to(m.lora_A.device))

            eff_ranks.append(0.5 * (er_b + er_a))
            shrinks.append(0.5 * (sh_b + sh_a))
            snrs.append(0.5 * (snr_b + snr_a))

        if eff_ranks:
            self.telemetry["eff_rank"].append(sum(eff_ranks) / len(eff_ranks))
            self.telemetry["mean_shrink"].append(sum(shrinks) / len(shrinks))
            self.telemetry["snr_med"].append(sum(snrs) / len(snrs))
            self.telemetry["trunc_err"].append(0.0)
            self.telemetry["upd_norm"].append(sum(upd_norms) / len(upd_norms))
            self.telemetry["snr_q"].append(sum(q_vals) / len(q_vals))
            self.telemetry["cap_ratio"].append(sum(cap_ratios) / len(cap_ratios))

    @torch.no_grad()
    def step(
        self,
        split_grads: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    ):
        """Execute one optimization step.

        Args:
            split_grads: Optional mapping from LoRA module index to half-batch gradients
                (gB1, gA1, gB2, gA2). Required for cross-fitted spectral SNR and empirical-Bayes
                shrinkage in 'gifso_dual' and its split-batch ablations.
        """
        self.step_count += 1
        if self.head_opt is not None:
            self.head_opt.step()

        if self.variant == "frozen_backbone":
            return

        if self.variant in ("adamw", "lora_plus"):
            if self.lora_opt is not None:
                self.lora_opt.step()
            return

        if self.variant == "lora_pro":
            beta1 = self.momentum
            beta2 = 0.999
            eps = 1e-8
            bc1 = 1.0 - (beta1 ** self.step_count) if beta1 > 0.0 else 1.0
            bc2 = 1.0 - (beta2 ** self.step_count)
            for i, m in enumerate(self.lora_modules):
                if m.lora_B.grad is None or m.lora_A.grad is None:
                    continue
                B = m.lora_B.detach().to("cpu", dtype=torch.float32)
                A = m.lora_A.detach().to("cpu", dtype=torch.float32)
                inv_s2 = 1.0 / max(m.scale * m.scale, 1e-12)
                gB = m.lora_B.grad.detach().to("cpu", dtype=torch.float32) * inv_s2
                gA = m.lora_A.grad.detach().to("cpu", dtype=torch.float32) * inv_s2
                r = m.rank
                eye = torch.eye(r, dtype=torch.float32)
                damp = max(self.delta, 1e-6)
                inv_AA = torch.linalg.inv(A @ A.T + damp * eye)
                inv_BB = torch.linalg.inv(B.T @ B + damp * eye)
                pB = gB @ inv_AA
                pA = inv_BB @ gA
                overlap = 0.5 * (inv_BB @ (B.T @ pB))
                pB_proj = pB - B @ overlap
                pA_proj = pA - overlap @ A

                st = self.state[i]
                st["m_B"].mul_(beta1).add_(pB_proj, alpha=1.0 - beta1)
                st["m_A"].mul_(beta1).add_(pA_proj, alpha=1.0 - beta1)
                st["v_B"].mul_(beta2).addcmul_(pB_proj, pB_proj, value=1.0 - beta2)
                st["v_A"].mul_(beta2).addcmul_(pA_proj, pA_proj, value=1.0 - beta2)
                upd_B = (st["m_B"] / bc1) / (torch.sqrt(st["v_B"] / bc2) + eps)
                upd_A = (st["m_A"] / bc1) / (torch.sqrt(st["v_A"] / bc2) + eps)
                m.lora_B.mul_(1.0 - self.lr * self.weight_decay).add_(
                    upd_B.to(m.lora_B.device, m.lora_B.dtype), alpha=-self.lr
                )
                m.lora_A.mul_(1.0 - self.lr * self.weight_decay).add_(
                    upd_A.to(m.lora_A.device, m.lora_A.dtype), alpha=-self.lr
                )
            return

        if self.variant in ("fact_muon", "fact_muon_matched"):
            for i, m in enumerate(self.lora_modules):
                if m.lora_B.grad is None or m.lora_A.grad is None:
                    continue
                gB = m.lora_B.grad.detach().to("cpu", dtype=torch.float32)
                gA = m.lora_A.grad.detach().to("cpu", dtype=torch.float32)
                st = self.state[i]
                st["m_B"].mul_(self.momentum).add_(gB, alpha=1.0 - self.momentum)
                st["m_A"].mul_(self.momentum).add_(gA, alpha=1.0 - self.momentum)
                oB = _newton_schulz_polar(st["m_B"])
                oA = _newton_schulz_polar(st["m_A"])
                scale_b = math.sqrt(max(1.0, m.out_features / m.rank))
                if self.variant == "fact_muon_matched":
                    scale_a = math.sqrt(max(1.0, m.in_features / m.rank))
                else:
                    scale_a = math.sqrt(max(1.0, m.rank / m.in_features))
                m.lora_B.mul_(1.0 - self.lr * self.weight_decay).add_(
                    (oB * scale_b).to(m.lora_B.device, m.lora_B.dtype), alpha=-self.lr
                )
                m.lora_A.mul_(1.0 - self.lr * self.weight_decay).add_(
                    (oA * scale_a).to(m.lora_A.device, m.lora_A.dtype), alpha=-self.lr
                )
            return

        if self.variant in ("gifso_dual", "frob_snr"):
            self._step_gifso_dual(split_grads)
            return

        if self.variant in ("base", "hard_thresh", "fixed_ridge", "unnorm_anchor"):
            self._step_fp32_ablations(split_grads)
            return

        # Adversarial tangent-space Frobenius normalization control ('tan_frob')
        truncs = []
        for i, m in enumerate(self.lora_modules):
            if m.lora_B.grad is None or m.lora_A.grad is None:
                continue
            core = _build_tangent_core(
                m.lora_B, m.lora_A, m.lora_B.grad, m.lora_A.grad, delta=self.delta, scale=m.scale
            )
            K_cur = core["K"]
            st = self.state[i]
            if self.momentum > 0.0 and st["M_C"] is not None:
                proj_L = core["U_tilde"].T @ st["M_U"]
                proj_R = st["M_V"].T @ core["V_tilde"]
                K_mom = self.momentum * (proj_L @ st["M_C"] @ proj_R) + (1.0 - self.momentum) * K_cur
            elif self.momentum > 0.0:
                K_mom = (1.0 - self.momentum) * K_cur
            else:
                K_mom = K_cur
            bc1 = 1.0 - (self.momentum ** self.step_count) if self.momentum > 0.0 else 1.0
            K_eff = K_mom / max(bc1, 1e-8)
            st["M_U"], st["M_C"], st["M_V"] = core["U_tilde"], K_mom, core["V_tilde"]

            nrm = K_eff.norm()
            if nrm < 1e-8:
                step_core = torch.zeros_like(K_eff)
            else:
                step_core = (K_eff / (nrm + 1e-8)) * math.sqrt(K_eff.shape[0] / 2.0)
            aspect = math.sqrt(max(1.0, m.out_features / m.in_features))
            trunc_err = _retract_rank_r(
                m, core, step_core * (aspect / max(m.scale, 1e-12)), lr=self.lr, weight_decay=self.weight_decay
            )
            truncs.append(trunc_err)

        if truncs:
            self.telemetry["trunc_err"].append(sum(truncs) / len(truncs))


class GIFSODual(GIFSOOptimizer):
    """Convenience entry point for the unified GIFSO-Dual optimizer (Algorithm 1)."""

    def __init__(
        self,
        lora_modules: list[LoRALinear],
        head_params: list[nn.Parameter] | None = None,
        lr: float = 6e-3,
        head_lr: float | None = None,
        weight_decay: float = 1e-2,
        momentum: float = 0.85,
        anchor_strength: float = 3.0,
        cov_refresh_every: int = 10,
        rademacher_seed: int = 2026,
    ):
        super().__init__(
            lora_modules=lora_modules,
            head_params=head_params,
            variant="gifso_dual",
            lr=lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
            momentum=momentum,
            anchor_strength=anchor_strength,
            cov_refresh_every=cov_refresh_every,
            rademacher_seed=rademacher_seed,
        )
