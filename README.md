# GIFSO-Dual

**GIFSO-Dual: Gauge-Invariant Functional Spectral Preconditioning for LoRA via Cross-Fitted SNR-Adaptive Whitening**

Official PyTorch implementation and reproducible benchmark suite for the paper *GIFSO-Dual: Gauge-Invariant Functional Spectral Preconditioning for LoRA via Cross-Fitted SNR-Adaptive Whitening* by **Vinson Feng**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

---

## Overview

Low-Rank Adaptation (LoRA) parameterizes layer updates as $\Delta W = sBA$, introducing a continuous $GL(r)$ gauge symmetry $(B, A) \mapsto (BR, R^{-1}A)$ that leaves network outputs invariant while distorting standard factor-space optimization trajectories.

**GIFSO-Dual** unifies four mechanisms with $O((m+n)r^2)$ factor-space optimizer state and an $O(n^2)$ functional input covariance metric for $n \le 1024$ (automatically falling back to $O(n)$ diagonal covariance for $n > 1024$):

1. **Machine-Precision Multi-Step $GL(r)$ Gauge Invariance**: Exact FP64 $r \times r$ triangular horizontal lifts on canonically balanced factors $(B_0, A_0)$, reducing 5-step $GL(r)$ gauge error under $\kappa(R) = 100$ ($\beta = 0.85$, with covariance refresh) to **$1.34 \times 10^{-14}$** (vs. $4.84$–$19.67$ for AdamW, LoRA+, LoRA-Pro, and Factorized Muon).
2. **Cross-Fitted Previous-Basis Spectral SNR ($q_{\mathrm{spec}}$)**: Projects independent half-batch horizontal gradients onto the transported previous-step singular basis with a finite-sample SE floor and momentum effective sample size $n_{\mathrm{eff}}(t)$, avoiding both $O(m/r)$ Marchenko–Pastur selection inflation and $mr$ ambient-dimension dilution.
3. **Zero-Hyperparameter Smooth Empirical-Bayes Shrinkage & Quadratic Trust-Region Cap**: Replaces hard singular-value thresholds with smooth positive-part shrinkage $w_k = T_k / (T_k + \nu_k^2 + \epsilon)$ and an exact $O((m+n)r^2)$ Gram-trace quadratic trust-region step cap preventing $\eta^2 \Delta B \Delta A$ overshoot.
4. **SNR-Adaptive Ridge-Damped Functional Whitening**: Modulates input-covariance preconditioning via $M_X(q_{\mathrm{spec}}) = q_{\mathrm{spec}}\bar{C} + (1 - 0.75 q_{\mathrm{spec}})I$, with `[PAD]`-token masking in NLP and prior-task functional covariance anchoring in continual learning.

---

## Installation

```bash
git clone https://github.com/MinusGod/GIFSO-Dual.git
cd GIFSO-Dual
pip install -e ".[benchmarks,dev]"
```

For minimal optimizer-only usage (PyTorch + NumPy):

```bash
pip install -e .
```

---

## Quick Start

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from gifso import GIFSODual, active_token_mask, inject_lora

# 1. Inject balanced zero-perturbation LoRA into a LayerNorm Transformer
lora_modules = inject_lora(
    model,
    target_substrings=("query", "key", "value", "attention.output.dense"),
    rank=8,
    alpha=16.0,
    init_mode="balanced",
    track_cov=True,
)

# 2. Construct unified GIFSO-Dual optimizer
optimizer = GIFSODual(
    lora_modules=lora_modules,
    head_params=list(classifier.parameters()),
    lr=6e-3,
    head_lr=2e-3,
    weight_decay=1e-2,
    momentum=0.85,
    cov_refresh_every=10,
)

# 3. Single training step with half-batch split (same total FLOPs, half peak activation memory)
half = batch_size // 2
optimizer.zero_grad()
with active_token_mask(lora_modules, attn_mask[:half]):
    loss1 = F.cross_entropy(model(ids[:half], attn_mask[:half]), labels[:half])
loss1.backward()
g1 = [(m.lora_B.grad.clone(), m.lora_A.grad.clone()) for m in lora_modules]
head_g1 = [p.grad.clone() for p in classifier.parameters() if p.grad is not None]

optimizer.zero_grad()
with active_token_mask(lora_modules, attn_mask[half:]):
    loss2 = F.cross_entropy(model(ids[half:], attn_mask[half:]), labels[half:])
loss2.backward()

split_grads = {}
for i, m in enumerate(lora_modules):
    gB1, gA1 = g1[i]
    gB2, gA2 = m.lora_B.grad.clone(), m.lora_A.grad.clone()
    m.lora_B.grad = 0.5 * (gB1 + gB2)
    m.lora_A.grad = 0.5 * (gA1 + gA2)
    split_grads[i] = (gB1, gA1, gB2, gA2)
for p, hg1 in zip(classifier.parameters(), head_g1):
    if p.grad is not None:
        p.grad = 0.5 * (hg1 + p.grad)

optimizer.step(split_grads=split_grads)

# 4. In continual learning, snapshot the task's functional covariance after each task
for m in lora_modules:
    m.snapshot_anchor()
```

---

## Method & Semantic Ablation Registry

All optimizer variants reported in the paper share a single unified interface `GIFSOOptimizer(..., variant=...)`:

| Variant Key | Paper Name | Description |
| :--- | :--- | :--- |
| `gifso_dual` | **GIFSO-Dual** | Unified primary optimizer (Algorithm 1): FP64 triangular lifts, cross-fitted spectral SNR $q_{\mathrm{spec}}$, smooth EB shrinkage, Gram-trace quadratic trust-region cap, SNR-adaptive whitening |
| `base` | *Base* (Ablation) | FP32 canonical balanced dual-factor polar updates (no whitening, no shrinkage) |
| `hard_thresh` | *Hard-Thresh.* (Ablation) | Base + hard-threshold split-batch spectral shrinkage |
| `fixed_ridge` | *Fixed-Ridge* (Ablation) | FP32 damped lifts + fixed-ridge ($\lambda_0 = 0.25$) Cholesky whitening + hard-threshold shrinkage |
| `unnorm_anchor` | *Unnorm. Anchor* (Ablation) | Fixed-Ridge + unnormalized prior-task trust-region anchoring |
| `frob_snr` | *Frob-SNR (FP64)* (Ablation) | FP64 triangular lifts & quadratic cap, global Frobenius SNR & $S^2/(S^2+\nu^2)$ shrinkage |
| `adamw` | AdamW | Standard decoupled weight decay AdamW |
| `lora_plus` | LoRA+ | Asymmetric factor learning rates ($\eta_B = 4\eta_A$) |
| `lora_pro` | LoRA-Pro (AdamW) | Exact tangent-projected equivalent gradient ($1/s^2$ scaling) + AdamW moments |
| `fact_muon` | Fact-Muon | Independent 5-step Newton–Schulz Muon on $B$ and $A$ (standard scaling) |
| `fact_muon_matched` | Fact-Muon-Matched | Factorized Muon with matched $\sqrt{n/r}$ $A$-factor scaling |
| `tan_frob` | Tan-Frob (FP32) | Quotient-manifold tangent-space Frobenius normalization control |
| `frozen_backbone` | Frozen Backbone | Linear-probe control (classifier head only) |

---

## Summary of Locked 12-Seed Holdout Results

All holdout results are evaluated once on 12 unseen seeds (`100..111`) with frozen dev-tuned learning rates and exact two-sided $2^{12} = 4096$ paired sign-flip permutation tests with Holm–Bonferroni FWER correction ($p_{2\mathrm{s,H}}$).

### Multi-Step $GL(r)$ Gauge Invariance ($\kappa(R)=100$, 5 Steps, $\beta=0.85$)

| Method | $\kappa=1$ (5-step) | $\kappa=10$ (5-step) | $\kappa=100$ (1-step) | $\kappa=100$ (5-step) |
| :--- | :---: | :---: | :---: | :---: |
| AdamW | $0.6087$ | $2.4025$ | $31.5280$ | $16.7106$ |
| LoRA+ | $0.6485$ | $1.1158$ | $9.9505$ | $4.8442$ |
| LoRA-Pro (AdamW) | $0.6356$ | $1.4205$ | $12.0035$ | $6.9887$ |
| Fact-Muon | $7.10 \times 10^{-7}$ | $1.2093$ | $9.7868$ | $8.7099$ |
| Fact-Muon-Matched | $7.30 \times 10^{-7}$ | $2.5574$ | $25.5322$ | $19.6668$ |
| **GIFSO-Dual (FP64)** | **$6.88 \times 10^{-15}$** | **$6.77 \times 10^{-15}$** | **$4.33 \times 10^{-14}$** | **$1.34 \times 10^{-14}$** |

### Pretrained NLP (`BERT-Tiny`, GLUE) & Vision (`ViT-Tiny-224`, FashionMNIST)

| Method | SST-2 Clean (%) | SST-2 20% Noise (%) | 4-Task CL Avg (%) | 4-Task Forg. (%) | ViT Clean ID (%) | ViT 20% Noise ID (%) | ViT 20% Noise OOD (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Backbone | — | — | 64.05 ± 0.51 | 0.00 ± 0.00 | — | — | — |
| AdamW | 73.28 ± 0.61 | 70.85 ± 1.17 | 60.89 ± 2.28 | 7.13 ± 3.07 | 86.06 ± 1.27 | 82.79 ± 1.11 | 52.67 ± 3.89 |
| LoRA-Pro (AdamW) | 72.87 ± 1.12 | 71.04 ± 1.71 | 58.94 ± 4.83 | 9.52 ± 6.51 | 83.63 ± 0.84 | 80.27 ± 1.01 | 47.94 ± 2.88 |
| Fact-Muon-Matched | 73.22 ± 1.29 | 70.68 ± 1.23 | 57.16 ± 3.75 | 11.97 ± 4.99 | 86.85 ± 0.91 | 83.47 ± 1.17 | **52.82 ± 3.25** |
| **GIFSO-Dual** | **73.85 ± 0.75** | **71.80 ± 1.50** | **64.44 ± 1.05** | 2.42 ± 1.70 | **87.33 ± 0.87** | **83.52 ± 0.85** | 49.99 ± 3.58 |
| *Ablation: Fixed-Ridge* | 73.85 ± 0.76 | 71.49 ± 1.51 | 64.85 ± 0.98 | 1.85 ± 1.44 | 87.06 ± 0.92 | 83.21 ± 0.91 | 49.50 ± 3.55 |
| *Ablation: Unnorm. Anchor* | — | — | **65.15 ± 0.68** | **1.50 ± 0.78** | — | — | — |

---

## Reproducing Paper Experiments

```bash
# 1. Run unit & mathematical invariance tests (~10s on CPU)
pytest -v

# 2. Verify Theorem 1 multi-step GL(r) gauge invariance (Table 1, ~5s on CPU)
python scripts/verify_gauge.py

# 3. Reproduce Suite 0: Gauge invariance + 12-seed rotated anisotropic recovery (Tables 1 & 2)
python scripts/run_suite0.py --output outputs/suite0_results.json

# 4. Reproduce full locked 12-seed holdout evaluation across Suites 0, 1, and 2 (Tables 1-5)
#    Automatically downloads prajjwal1/bert-tiny, WinKawaks/vit-tiny-patch16-224, GLUE, and FashionMNIST.
python scripts/run_holdout.py --output outputs/holdout_12seed.json

#    Or run a single suite (choices: gauge, suite0, nlp, nlp_cl, vision):
python scripts/run_holdout.py --suites nlp nlp_cl --output outputs/holdout_nlp.json

# 5. Reproduce the 10-method dev diagnostic sweep with interior-optimum LR bracketing (Table 6)
python scripts/run_dev_sweep.py --suite both --out-dir outputs/

# 6. Regenerate all 3 publication vector PDF figures (Figs. 1-3) from frozen holdout receipts
python scripts/generate_figures.py --input results/holdout_12seed.json --out-dir outputs/figures
```

Set `GIFSO_DEVICE=cuda|mps|cpu` to explicitly select the compute device, and `GIFSO_DATA_DIR=/path/to/data` to customize the FashionMNIST cache directory.

---

## Repository Layout

```text
GIFSO-Dual/
├── gifso/
│   ├── lora.py               # LoRALinear (zero-perturbation balanced init, padding-masked cov, anchoring)
│   ├── optimizers.py         # GIFSO-Dual (Algorithm 1), 5 semantic ablations, and LoRA baselines
│   ├── stats.py              # Exact 2^n sign-flip permutation test, Holm-Bonferroni FWER, bootstrap CI
│   └── benchmarks/
│       ├── suite0.py         # Multi-step GL(r) gauge invariance & rotated anisotropic low-rank recovery
│       ├── nlp.py            # Suite 1: BERT-Tiny GLUE (SST-2 clean / 20% noise / 4-task continual)
│       └── vision.py         # Suite 2: ViT-Tiny-224 FashionMNIST (ID & per-sample OOD / 5-task CL)
├── scripts/
│   ├── verify_gauge.py       # Theorem 1 verification CLI
│   ├── run_suite0.py         # Suite 0 reproduction CLI
│   ├── run_holdout.py        # Locked 12-seed holdout evaluation CLI (Tables 1-5)
│   ├── run_dev_sweep.py      # 10-method dev diagnostic sweep CLI (Table 6)
│   └── generate_figures.py   # Vector PDF figure generator (Figs. 1-3)
├── results/
│   ├── holdout_12seed.json   # Frozen 12-seed holdout results (seeds 100..111)
│   ├── dev_nlp.json          # 5-seed dev NLP sweep (seeds 0..4)
│   └── dev_vision.json       # 5-seed dev Vision sweep (seeds 0..4)
├── tests/
│   └── test_gifso.py         # Unit & mathematical invariance test suite
├── pyproject.toml
├── requirements.txt
└── LICENSE                   # MIT License
```

---

## Citation

```bibtex
@article{feng2026gifsodual,
  title   = {GIFSO-Dual: Gauge-Invariant Functional Spectral Preconditioning for LoRA via Cross-Fitted SNR-Adaptive Whitening},
  author  = {Vinson Feng},
  year    = {2026},
  url     = {https://github.com/MinusGod/GIFSO-Dual}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
