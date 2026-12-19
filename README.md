# GIFSO-Dual

<div align="center">

**GIFSO-Dual: Gauge-Invariant Functional Spectral Preconditioning for LoRA via Cross-Fitted SNR-Adaptive Whitening**

**Vinson Feng** &nbsp;&middot;&nbsp; **Ga Zhang**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20Passing-brightgreen.svg)](tests/test_gifso.py)

*Official PyTorch implementation, frozen 12-seed statistical receipts, and reproducible benchmark suite.*

</div>

---

## Table of Contents

- [Overview & Motivation](#overview--motivation)
- [Core Mechanisms & Theory](#core-mechanisms--theory)
- [Complexity & Memory Profile](#complexity--memory-profile)
- [Paper-Synchronized Results & Figures](#paper-synchronized-results--figures)
  - [Suite 0: Multi-Step Gauge Invariance & Rotated Anisotropic Recovery (Fig. 1, Tables 1–2)](#suite-0-multi-step-gauge-invariance--rotated-anisotropic-recovery)
  - [Suite 1: Pretrained NLP Transformer — BERT-Tiny GLUE (Fig. 2, Table 3)](#suite-1-pretrained-nlp-transformer--bert-tiny-glue)
  - [Suite 2: Pretrained Vision Transformer — ViT-Tiny-224 FashionMNIST (Fig. 3, Table 4)](#suite-2-pretrained-vision-transformer--vit-tiny-224-fashionmnist)
  - [Complete Paired Statistical Receipts (Table 5) & Dev Sweep (Table 6)](#complete-paired-statistical-receipts--dev-sweep)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. Single-Task LoRA Fine-Tuning (NLP with `[PAD]` Masking)](#1-single-task-lora-fine-tuning-nlp-with-pad-masking)
  - [2. Continual LoRA with Functional Covariance Anchoring](#2-continual-lora-with-functional-covariance-anchoring)
  - [3. Inspecting Live Optimizer Telemetry](#3-inspecting-live-optimizer-telemetry)
- [Method & Semantic Ablation Registry](#method--semantic-ablation-registry)
- [Reproducing Paper Experiments](#reproducing-paper-experiments)
- [Known Boundaries & Limitations](#known-boundaries--limitations)
- [Repository Layout](#repository-layout)
- [Citation & License](#citation--license)

---

## Overview & Motivation

Low-Rank Adaptation (LoRA) parameterizes layer weight updates as $\Delta W = sBA$ with $B \in \mathbb{R}^{m \times r}$, $A \in \mathbb{R}^{r \times n}$, and $r \ll \min(m, n)$. While parameter-efficient, factorizing $\Delta W$ induces a continuous $GL(r)$ **gauge symmetry**:

$$(B, A) \;\longmapsto\; (BR,\, R^{-1}A), \qquad \forall\, R \in GL(r)$$

which leaves the represented network function strictly unchanged yet severely distorts standard factor-space optimization trajectories. Existing LoRA optimizers suffer from four coupled geometric and statistical failure modes:

1. **Multi-Step $GL(r)$ Gauge Breaking vs. First-Order Truncation**: Coordinate-wise adaptive methods (`AdamW`, `LoRA+`), Adam-equipped quotient optimizers (`LoRA-Pro`), and independent factor-wise spectral optimizers (`Factorized Muon`) all diverge by **$4.8\times$–$19.7\times$** over five steps under an ill-conditioned gauge transform $\kappa(R) = 100$. Conversely, first-order quotient-manifold tangent projections discard the quadratic $(Q_{B_\perp}, Q_{A_\perp})$ subspace-alignment block and require rank-$r$ retraction.
2. **Hard-Threshold Spectral Instability & Quadratic Overshoot**: Hard polar orthogonalization maps all singular values to $1$, amplifying noise-dominated trailing modes under label corruption. Naive hard-cutoff shrinkage $\max(0, 1 - \tau\nu^2/S^2)$ over-damps early low-SNR steps, causing dev tuning to pick inflated learning rates that later trigger $\eta^2 \Delta B \Delta A$ quadratic overshoot.
3. **Selection Bias vs. Ambient Dilution in Split-Batch SNR**: Projecting half-batch noise onto an $r$-dimensional basis fitted to the *current* mean gradient suffers $O(m/r)$ Marchenko–Pastur inflation (making pure noise appear high-SNR), while global Frobenius ratios $\|N\|_F^2 / \|M\|_F^2$ accumulate isotropic noise over all $mr$ ambient entries, collapsing clean low-rank SNR toward zero.
4. **Anisotropic Input Covariance & Whitening Sensitivity**: Transformer pre-activation covariances $\Sigma_X = \mathbb{E}[xx^\top]$ are strongly anisotropic, non-axis-aligned, and polluted by `[PAD]` tokens in NLP unless masked. Fixed-ridge whitening accelerates clean anisotropic convergence but risks out-of-distribution (OOD) degradation under severe label noise if left unmodulated by layer-wise SNR.

---

## Core Mechanisms & Theory

**GIFSO-Dual** (*Gauge-Invariant Functional Spectral Optimization with Dual-Factor Balanced Updates*, Algorithm 1 in the paper) resolves all four limitations within a single unified optimizer:

1. **Zero-Perturbation Balanced Initialization (`LoRALinear`)**: Sets $W_{\mathrm{base}} = W_0 - s B_0 A_0$ with $B_0^\top B_0 = A_0 A_0^\top = \alpha_0^2 I_r \succ 0$, eliminating the $t=0$ quotient singularity ($B_0 = 0$) while preserving $W_{\mathrm{eff}}(0) = W_0$ identically.
2. **Exact FP64 Canonical-Gauge Triangular Horizontal Lifts (Theorem 1)**: In whitened right coordinates $A_w = A L_X$ ($M_X = L_X L_X^\top$), thin QR factorizations $B = Q_B R_B$, $A_w^\top = Q_A R_A$, and compact SVD $R_B R_A^\top = U_c \Sigma_0 V_c^\top$ yield canonically balanced factors $(B_0, A_0) = (U_0 \Sigma_0^{1/2}, \Sigma_0^{1/2} V_0^\top)$ and exact triangular solves:

$$H_B = G_B R_A^{-1} V_c = G_w V_0, \qquad H_A = U_c^\top R_B^{-\top} G_{A,w} = U_0^\top G_w$$

reducing five-step $GL(r)$ gauge discrepancy at $\kappa(R) = 100$ ($\beta = 0.85$, with covariance refreshes) to **$1.34 \times 10^{-14}$** ($>10^{15}\times$ lower than AdamW / Factorized Muon).
3. **Cross-Fitted Previous-Basis Spectral SNR $q_{\mathrm{spec}}$ (Proposition 1)**: Projects independent half-batch horizontal lifts $\bar{H} = \frac{1}{2}(H^{(1)}+H^{(2)})$ and $D = \frac{1}{2}(H^{(1)}-H^{(2)})$ onto the *transported previous-step* singular basis $(U_{\mathrm{prev}}, S_{\mathrm{prev}}, V_{\mathrm{prev}})$, eliminating both Marchenko–Pastur selection bias and $mr$ ambient dilution. With bias-corrected EMAs $(\bar{P}, \bar{N})$ ($\beta_q = 0.90$), finite-sample standard-error floor $\mathrm{SE} = \bar{N}/\sqrt{n_{\mathrm{ema}}}$, and momentum effective sample size $n_{\mathrm{eff}}(t)$:

$$d_{\mathrm{tot}} = \max(\bar{P} - \bar{N} - \mathrm{SE},\, 0), \qquad q_{\mathrm{spec}} = \frac{d_{\mathrm{tot}}}{d_{\mathrm{tot}} + \bar{N} / \sqrt{n_{\mathrm{eff}}(t)}}$$

cleanly separating pure noise ($q_{\mathrm{spec}} < 0.15$) from clean low-rank signal ($q_{\mathrm{spec}} > 0.90$).
4. **Zero-Hyperparameter Smooth Empirical-Bayes Shrinkage & $O((m+n)r^2)$ Quadratic Trust-Region Cap**: In a joint $2r$ basis over the two-stream Rademacher momentum $(M, N)$, mode-wise shrinkage weights:

$$T_k = \frac{d_k + \sqrt{d_k^2 + 4\nu_k^4 / n_{\mathrm{eff}}^2}}{2}, \qquad w_k = \frac{T_k}{T_k + \nu_k^2 + \epsilon} \qquad (d_k = S_k^2 - \nu_k^2)$$

recover unbiased Wiener weights at high SNR and a natural Bayesian floor $1/(n_{\mathrm{eff}}+1) \approx 0.075$ on noise modes without any cutoff threshold $\tau$. Exact $r \times r$ Gram traces compute $f_{\mathrm{lin}} = \|d(p_B A_0 + B_0 h_A)\|_F$ and $c_{\mathrm{quad}} = \|p_B h_A\|_F$ in $O((m+n)r^2)$ without forming $m \times n$ matrices, enforcing $t f_{\mathrm{lin}} + t^2 c_{\mathrm{quad}} \le R_{\mathrm{cap}} = \eta\sqrt{\min(m, n)}$.
5. **SNR-Adaptive Ridge-Damped Functional Whitening & Continual Anchoring (Theorem 2 & Proposition 2)**:

$$M_X(q_{\mathrm{spec}}) = q_{\mathrm{spec}}\bar{C} + (1 - 0.75\,q_{\mathrm{spec}})I \quad \big(+\;\alpha q_{\mathrm{spec}}\bar{A}\;\text{in continual learning}\big)$$

compresses anisotropic condition numbers via $\tilde{\kappa} \le \min(\lambda_{\max}/\lambda_{\min},\, 1 + \lambda/\lambda_{\min})$ while relaxing whitening under low SNR, excluding `[PAD]` tokens in NLP via `active_token_mask()`, and anchoring prior-task pre-activation subspaces via `snapshot_anchor()`.

---

## Complexity & Memory Profile

| Component | Complexity / Memory | Notes |
| :--- | :--- | :--- |
| Factor-space optimizer state $(M_B, N_B, M_A, N_A, U_{\mathrm{prev}}, V_{\mathrm{prev}})$ | $O((m+n)r^2)$ memory | Avoids $O(mn)$ dense momentum matrices |
| Per-step spectral + Gram-trace quadratic cap | $O((m+n)r^2 + r^3)$ time | Executed in CPU FP64 while forward/backward runs on GPU/MPS in FP32/BF16 |
| Functional covariance metric ($n \le 1024$) | $O(n^2)$ memory, $O(n^3)$ Cholesky every $K \in \{8, 10\}$ steps | Exact rotated non-axis-aligned whitening |
| Functional covariance fallback ($n > 1024$) | $O(n)$ memory & time | Automatic diagonal variance fallback |
| Half-batch split (`micro-batch`) | Same total FLOPs | Halves peak activation memory |

---

## Paper-Synchronized Results & Figures

All holdout experiments follow a strict **anti-leakage two-stage protocol**: interior-bracketed learning rates are tuned strictly on seed `99` (diagnosed on dev seeds `0..4`), then frozen and evaluated **once** on **12 unseen holdout seeds (`100..111`)** with exact two-sided $2^{12} = 4096$ paired sign-flip permutation tests and Holm–Bonferroni family-wise error correction ($p_{2\mathrm{s,H}}$). All numbers below match the frozen JSON receipts in [`results/`](results/) verbatim.

---

### Suite 0: Multi-Step Gauge Invariance & Rotated Anisotropic Recovery

<p align="center">
  <img src="assets/fig1_suite0_gauge.png" alt="Figure 1: 5-Step GL(r) Gauge Invariance and 12-Seed Rotated Anisotropic Recovery" width="100%"/>
</p>

> **Figure 1** *(identical to paper Fig. 1)*: **(a)** Five-step $GL(r)$ gauge discrepancy at $\kappa(R)=100$ ($\beta=0.85$, log scale): FP64 **GIFSO-Dual** achieves $1.34 \times 10^{-14}$ vs. $6.99$–$19.67$ for AdamW, LoRA-Pro, and Fact-Muon. **(b)** Locked 12-seed holdout rotated anisotropic spiked recovery (lower is better): **GIFSO-Dual** and its *Fixed-Ridge* ablation significantly outperform every external baseline across all three noise regimes ($p_{2\mathrm{s,H}} = 0.0024$).

#### Table 1: Five-Step $GL(r)$ Gauge Discrepancy $\|\Delta W_1 - \Delta W_2\|_F / \|\Delta W_1\|_F$ ($\beta = 0.85$, covariance refresh every 2 steps, $r = 8$, $128 \times 96$)

| Method | $\kappa=1$ (5-step) | $\kappa=10$ (5-step) | $\kappa=100$ (1-step) | $\kappa=100$ (5-step) |
| :--- | :---: | :---: | :---: | :---: |
| AdamW | `0.6087` | `2.4025` | `31.5280` | `16.7106` |
| LoRA+ | `0.6485` | `1.1158` | `9.9505` | `4.8442` |
| LoRA-Pro (AdamW) | `0.6356` | `1.4205` | `12.0035` | `6.9887` |
| Fact-Muon | `7.10e-07` | `1.2093` | `9.7868` | `8.7099` |
| Fact-Muon-Matched | `7.30e-07` | `2.5574` | `25.5322` | `19.6668` |
| Tan-Frob (FP32) | `1.91e-06` | `1.74e-04` | `0.0213` | `0.0131` |
| *Base (FP32 abl.)* | `1.65e-06` | `9.88e-05` | `3.44e-03` | `8.04e-03` |
| *Fixed-Ridge (FP32)* | `2.97e-06` | `2.51e-04` | `0.0648` | `0.0178` |
| *Frob-SNR (FP64)* | `6.06e-15` | `9.17e-15` | `4.03e-14` | `1.12e-14` |
| **GIFSO-Dual (FP64)** | **`6.88e-15`** | **`6.77e-15`** | **`4.33e-14`** | **`1.34e-14`** |

#### Table 2: Locked 12-Seed Holdout Suite 0 — Rotated Non-Axis-Aligned Anisotropic Spiked Recovery ($m = n = 128, r = 8, r^* = 3$, relative functional error $\downarrow$, mean ± SD)

| Method | $\sigma_\varepsilon = 0.5$ | $\sigma_\varepsilon = 1.5$ | $\sigma_\varepsilon = 3.0$ |
| :--- | :---: | :---: | :---: |
| LoRA-Pro (AdamW) | 0.1706 ± 0.0134 | 0.3017 ± 0.0399 | 0.4894 ± 0.0788 |
| Fact-Muon | 0.1153 ± 0.0168 | 0.2402 ± 0.0283 | 0.3600 ± 0.0503 |
| AdamW | 0.1004 ± 0.0140 | 0.2195 ± 0.0307 | 0.3542 ± 0.0559 |
| Fact-Muon-Matched | 0.0988 ± 0.0130 | 0.2166 ± 0.0290 | 0.3632 ± 0.0518 |
| **GIFSO-Dual** | **0.0816 ± 0.0133** | **0.1941 ± 0.0241** | **0.3352 ± 0.0461** |
| *Ablation: Base (No-Whiten)* | 0.0995 ± 0.0131 | 0.2217 ± 0.0298 | 0.3733 ± 0.0507 |
| *Ablation: Fixed-Ridge* | 0.0744 ± 0.0095 | 0.1773 ± 0.0258 | 0.3189 ± 0.0429 |
| *GIFSO-Dual vs. AdamW* | +18.7% (12/12, $p_{\mathrm{H}}=0.0024$) | +11.6% (12/12, $p_{\mathrm{H}}=0.0024$) | +5.4% (11/12, $p_{\mathrm{H}}=0.0024$) |
| *GIFSO-Dual vs. Fact-Muon-M.* | +17.4% (12/12, $p_{\mathrm{H}}=0.0024$) | +10.4% (12/12, $p_{\mathrm{H}}=0.0024$) | +7.7% (12/12, $p_{\mathrm{H}}=0.0024$) |
| *GIFSO-Dual vs. LoRA-Pro* | +52.2% (12/12, $p_{\mathrm{H}}=0.0024$) | +35.7% (12/12, $p_{\mathrm{H}}=0.0024$) | +31.5% (12/12, $p_{\mathrm{H}}=0.0024$) |
| *Fixed-Ridge abl. vs. AdamW* | +25.9% (12/12, $p_{\mathrm{H}}=0.0024$) | +19.3% (12/12, $p_{\mathrm{H}}=0.0024$) | +10.0% (12/12, $p_{\mathrm{H}}=0.0024$) |
| *Fixed-Ridge abl. vs. Fact-Muon-M.* | +24.7% (12/12, $p_{\mathrm{H}}=0.0024$) | +18.2% (12/12, $p_{\mathrm{H}}=0.0024$) | +12.2% (12/12, $p_{\mathrm{H}}=0.0024$) |
| *Fixed-Ridge abl. vs. LoRA-Pro* | +56.4% (12/12, $p_{\mathrm{H}}=0.0024$) | +41.2% (12/12, $p_{\mathrm{H}}=0.0024$) | +34.8% (12/12, $p_{\mathrm{H}}=0.0024$) |

---

### Suite 1: Pretrained NLP Transformer — BERT-Tiny GLUE

<p align="center">
  <img src="assets/fig2_nlp_12seed.png" alt="Figure 2: Locked 12-Seed Holdout NLP Results on BERT-Tiny GLUE" width="100%"/>
</p>

> **Figure 2** *(identical to paper Fig. 2)*: **(a)** **GIFSO-Dual** ranks first on both clean (`73.85%`) and 20% label-noise (`71.80%`) SST-2. **(b)** On 4-task continual GLUE (`SST-2 -> MRPC -> RTE -> CoLA`), every non-anchored external optimizer falls below the `Frozen Backbone` linear probe (`64.05%`), whereas padding-masked **GIFSO-Dual** and its anchoring ablations all exceed it.

#### Table 3: Locked 12-Seed Holdout Suite 1 (`BERT-Tiny` GLUE, seeds `100..111`, accuracy % $\uparrow$, forgetting % $\downarrow$, mean ± SD, and 12-seed SST-2 Clean wall-clock time)

| Method | SST-2 Clean ($\uparrow$) | SST-2 20% Noise ($\uparrow$) | 4-Task CL AvgAcc ($\uparrow$) | 4-Task CL Forg. ($\downarrow$) | Wall (12s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen Backbone (Linear Probe) | — | — | 64.05 ± 0.51 | 0.00 ± 0.00 | — |
| AdamW | 73.28 ± 0.61 | 70.85 ± 1.17 | 60.89 ± 2.28 | 7.13 ± 3.07 | 14.7s |
| LoRA-Pro (AdamW) | 72.87 ± 1.12 | 71.04 ± 1.71 | 58.94 ± 4.83 | 9.52 ± 6.51 | 25.6s |
| Fact-Muon | 73.50 ± 1.10 | 70.58 ± 1.12 | — | — | 22.3s |
| Fact-Muon-Matched | 73.22 ± 1.29 | 70.68 ± 1.23 | 57.16 ± 3.75 | 11.97 ± 4.99 | 22.3s |
| **GIFSO-Dual** | **73.85 ± 0.75** | **71.80 ± 1.50** | **64.44 ± 1.05** | 2.42 ± 1.70 | 67.3s |
| *Ablation: Fixed-Ridge* | 73.85 ± 0.76 | 71.49 ± 1.51 | 64.85 ± 0.98 | 1.85 ± 1.44 | 70.8s |
| *Control: Fixed-Ridge (0.736x LR)* | — | — | 65.09 ± 0.60 | 1.32 ± 0.60 | — |
| *Ablation: Unnorm. Anchor* | — | — | **65.15 ± 0.68** | **1.50 ± 0.78** | — |

- **Causal Decoupling (Proposition 2)**: The matched joint-LR control (`Fixed-Ridge` at $0.736\times$ LR = `0.0044`) achieves `65.09 ± 0.60%` vs. `Unnorm. Anchor`'s `65.15 ± 0.68%` ($p_{2\mathrm{s}} = 0.6777$), showing that the large $+3.55$ to $+8.00$\,pp gain over external baselines and preservation above `Frozen Backbone` arise from padding-masked functional covariance anchoring, whereas the incremental $+0.30$\,pp gain of unnormalized over trace-normalized anchoring is largely attributable to $c^{-1/4}$ global step contraction.

---

### Suite 2: Pretrained Vision Transformer — ViT-Tiny-224 FashionMNIST

<p align="center">
  <img src="assets/fig3_vision_12seed.png" alt="Figure 3: Locked 12-Seed Holdout Vision Results on ViT-Tiny-224 FashionMNIST" width="100%"/>
</p>

> **Figure 3** *(identical to paper Fig. 3)*: **(a)** **GIFSO-Dual** ranks first on both Clean ID (`87.33%`) and 20% Noise ID (`83.52%`). **(b)** On 20% Noise OOD (per-sample-ID Gaussian noise $\sigma=0.25$ and contrast compression $\times 0.4$), **GIFSO-Dual** significantly improves over its *Fixed-Ridge* ablation ($+0.49$\,pp, $p_{2\mathrm{s,H}} = 0.0186$), while unwhitened `Fact-Muon-Matched` and `AdamW` remain superior under simultaneous label noise and image corruption.

#### Table 4: Locked 12-Seed Holdout Suite 2 (ImageNet-1K `ViT-Tiny-224` FashionMNIST, seeds `100..111`, accuracy % $\uparrow$, mean ± SD, and 12-seed Clean wall-clock time)

| Method | Clean ID ($\uparrow$) | Clean OOD ($\uparrow$) | 20% Noise ID ($\uparrow$) | 20% Noise OOD ($\uparrow$) | Wall (12s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AdamW | 86.06 ± 1.27 | 56.04 ± 2.79 | 82.79 ± 1.11 | 52.67 ± 3.89 | 89.7s |
| LoRA-Pro (AdamW) | 83.63 ± 0.84 | 52.92 ± 2.11 | 80.27 ± 1.01 | 47.94 ± 2.88 | 103.3s |
| Fact-Muon-Matched | 86.85 ± 0.91 | **56.96 ± 3.08** | 83.47 ± 1.17 | **52.82 ± 3.25** | 99.6s |
| **GIFSO-Dual** | **87.33 ± 0.87** | 55.66 ± 2.95 | **83.52 ± 0.85** | 49.99 ± 3.58 | 161.0s |
| *Ablation: Fixed-Ridge* | 87.06 ± 0.92 | 55.63 ± 3.24 | 83.21 ± 0.91 | 49.50 ± 3.55 | 147.0s |

- **Runtime Scaling**: As backbone compute increases from `BERT-Tiny` to 12-layer `ViT-Tiny-224`, **GIFSO-Dual**'s 12-seed wall-clock overhead relative to `AdamW` drops from **`4.58x`** (`67.3s` vs. `14.7s`) to **`1.79x`** (`161.0s` vs. `89.7s`; `1.62x` vs. `Fact-Muon-Matched` `99.6s`), and **GIFSO-Dual** is faster than *Fixed-Ridge* on NLP (`67.3s` vs. `70.8s` clean; `276.3s` vs. `310.5s` continual).

---

### Complete Paired Statistical Receipts & Dev Sweep

<details>
<summary><b>Table 5: Complete Locked 12-Seed Paired Statistical Receipts (35 rows, exact 2<sup>12</sup> = 4096 sign-flip permutation + Holm–Bonferroni)</b></summary>

| Suite (Holm Family $m$) | Comparison | Gain | 95% Boot. CI | Wins | $p_{2\mathrm{s}}$ | $p_{2\mathrm{s,H}}$ | $d_z$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Suite 0 ($\sigma=1.5$, $m=5$) | GIFSO-Dual vs. AdamW | +11.61% | [+0.0198, +0.0328] | 12/12 | 0.00049 | 0.0024 | 2.11 |
| Suite 0 ($\sigma=1.5$, $m=5$) | GIFSO-Dual vs. LoRA-Pro | +35.67% | [+0.0990, +0.1174] | 12/12 | 0.00049 | 0.0024 | 6.49 |
| Suite 0 ($\sigma=1.5$, $m=5$) | GIFSO-Dual vs. Fact-Muon | +19.20% | [+0.0423, +0.0501] | 12/12 | 0.00049 | 0.0024 | 6.50 |
| Suite 0 ($\sigma=1.5$, $m=5$) | GIFSO-Dual vs. Fact-Muon-Matched | +10.39% | [+0.0176, +0.0280] | 12/12 | 0.00049 | 0.0024 | 2.27 |
| Suite 0 ($\sigma=1.5$, $m=5$) | GIFSO-Dual vs. Base (Abl.) | +12.46% | [+0.0230, +0.0322] | 12/12 | 0.00049 | 0.0024 | 3.16 |
| SST-2 Clean ($m=4$) | GIFSO-Dual vs. AdamW | +0.57 pp | [+0.35, +0.79] | 11/12 | 0.0010 | 0.0039 | 1.38 |
| SST-2 Clean ($m=4$) | GIFSO-Dual vs. LoRA-Pro | +0.98 pp | [+0.57, +1.40] | 10/12 | 0.0020 | 0.0059 | 1.29 |
| SST-2 Clean ($m=4$) | GIFSO-Dual vs. Fact-Muon | +0.35 pp | [-0.24, +1.01] | 8/12 | 0.3086 | 0.3086 | 0.32 |
| SST-2 Clean ($m=4$) | GIFSO-Dual vs. Fact-Muon-Matched | +0.63 pp | [+0.06, +1.35] | 8/12 | 0.0703 | 0.1406 | 0.55 |
| SST-2 20% Noise ($m=4$) | GIFSO-Dual vs. AdamW | +0.95 pp | [+0.21, +1.53] | 11/12 | 0.0293 | 0.0791 | 0.77 |
| SST-2 20% Noise ($m=4$) | GIFSO-Dual vs. LoRA-Pro | +0.76 pp | [+0.13, +1.47] | 8/12 | 0.0586 | 0.0791 | 0.60 |
| SST-2 20% Noise ($m=4$) | GIFSO-Dual vs. Fact-Muon | +1.21 pp | [+0.38, +1.87] | 11/12 | 0.0176 | 0.0703 | 0.86 |
| SST-2 20% Noise ($m=4$) | GIFSO-Dual vs. Fact-Muon-Matched | +1.12 pp | [+0.32, +1.89] | 8/12 | 0.0264 | 0.0791 | 0.77 |
| 4-Task CL (Unified, $m=6$) | GIFSO-Dual vs. Frozen Backbone | +0.39 pp | [-0.26, +0.99] | 9/12 | 0.2944 | 0.3389 | 0.32 |
| 4-Task CL (Unified, $m=6$) | GIFSO-Dual vs. AdamW | +3.55 pp | [+2.08, +5.03] | 10/12 | 0.0024 | 0.0098 | 1.26 |
| 4-Task CL (Unified, $m=6$) | GIFSO-Dual vs. LoRA-Pro | +5.50 pp | [+2.96, +8.67] | 12/12 | 0.00049 | 0.0029 | 1.05 |
| 4-Task CL (Unified, $m=6$) | GIFSO-Dual vs. Fact-Muon-Matched | +7.29 pp | [+4.98, +9.83] | 12/12 | 0.00049 | 0.0029 | 1.66 |
| 4-Task CL (Abl., $m=6$) | Unnorm. Anchor vs. Frozen Backbone | +1.10 pp | [+0.63, +1.61] | 11/12 | 0.0020 | 0.0059 | 1.22 |
| 4-Task CL (Abl., $m=6$) | Unnorm. Anchor vs. AdamW | +4.26 pp | [+2.86, +5.61] | 11/12 | 0.0010 | 0.0039 | 1.66 |
| 4-Task CL (Abl., $m=6$) | Unnorm. Anchor vs. LoRA-Pro | +6.21 pp | [+3.57, +9.45] | 12/12 | 0.00049 | 0.0029 | 1.16 |
| 4-Task CL (Abl., $m=6$) | Unnorm. Anchor vs. Fact-Muon-Matched | +8.00 pp | [+5.97, +10.22] | 12/12 | 0.00049 | 0.0029 | 2.09 |
| 4-Task CL (Abl., $m=6$) | Unnorm. Anchor vs. Fixed-Ridge | +0.30 pp | [-0.04, +0.72] | 7/12 | 0.1528 | 0.3057 | 0.43 |
| 4-Task CL (Abl., $m=6$) | Unnorm. Anchor vs. Fixed-Ridge (0.736x) | +0.06 pp | [-0.17, +0.33] | 7/12 | 0.6777 | 0.6777 | 0.14 |
| ViT Clean ID ($m=4$) | GIFSO-Dual vs. AdamW | +1.27 pp | [+0.75, +1.78] | 11/12 | 0.0020 | 0.0059 | 1.29 |
| ViT Clean ID ($m=4$) | GIFSO-Dual vs. LoRA-Pro | +3.69 pp | [+3.12, +4.32] | 12/12 | 0.00049 | 0.0020 | 3.34 |
| ViT Clean ID ($m=4$) | GIFSO-Dual vs. Fact-Muon-Matched | +0.47 pp | [-0.09, +0.97] | 8/12 | 0.1289 | 0.1289 | 0.48 |
| ViT Clean ID ($m=4$) | GIFSO-Dual vs. Fixed-Ridge (Abl.) | +0.27 pp | [+0.12, +0.46] | 10/12 | 0.0039 | 0.0078 | 0.81 |
| ViT 20% Noise ID ($m=4$) | GIFSO-Dual vs. AdamW | +0.73 pp | [-0.01, +1.47] | 9/12 | 0.1001 | 0.2002 | 0.53 |
| ViT 20% Noise ID ($m=4$) | GIFSO-Dual vs. LoRA-Pro | +3.24 pp | [+2.61, +3.90] | 12/12 | 0.00049 | 0.0020 | 2.72 |
| ViT 20% Noise ID ($m=4$) | GIFSO-Dual vs. Fact-Muon-Matched | +0.04 pp | [-0.72, +0.74] | 6/12 | 0.9316 | 0.9316 | 0.03 |
| ViT 20% Noise ID ($m=4$) | GIFSO-Dual vs. Fixed-Ridge (Abl.) | +0.31 pp | [+0.16, +0.47] | 11/12 | 0.0044 | 0.0132 | 1.11 |
| ViT 20% Noise OOD ($m=4$) | GIFSO-Dual vs. AdamW | -2.67 pp | [-3.86, -1.52] | 2/12 | 0.0034 | 0.0078 | -1.24 |
| ViT 20% Noise OOD ($m=4$) | GIFSO-Dual vs. LoRA-Pro | +2.05 pp | [+1.05, +3.16] | 11/12 | 0.0020 | 0.0078 | 1.06 |
| ViT 20% Noise OOD ($m=4$) | GIFSO-Dual vs. Fact-Muon-Matched | -2.83 pp | [-4.32, -1.54] | 1/12 | 0.0024 | 0.0078 | -1.10 |
| ViT 20% Noise OOD ($m=4$) | GIFSO-Dual vs. Fixed-Ridge (Abl.) | +0.49 pp | [+0.18, +0.81] | 9/12 | 0.0186 | 0.0186 | 0.82 |

</details>

<details>
<summary><b>Table 6: Full 10-Method Development Sweep (seeds 0..4) & Frozen Holdout Hyperparameters</b></summary>

| Method | SST-2 Clean (%) | 4-Task CL (NLP, %) | ViT Clean ID (%) | 5-Task CL (Vision, %) |
| :--- | :---: | :---: | :---: | :---: |
| Frozen Backbone | 70.09 ± 0.86 | 63.45 ± 0.93 | 80.40 ± 1.31 | 97.56 ± 0.50 |
| AdamW | 72.71 ± 0.74 | 61.61 ± 2.02 | 85.70 ± 0.75 | 50.00 ± 0.00 |
| LoRA+ | 72.64 ± 0.62 | 61.91 ± 2.47 | 85.48 ± 0.71 | 51.30 ± 4.29 |
| LoRA-Pro (AdamW) | 73.05 ± 0.58 | 60.41 ± 1.29 | 82.78 ± 0.81 | 96.52 ± 2.06 |
| Fact-Muon | 72.80 ± 0.93 | 57.55 ± 3.92 | 87.06 ± 1.03 | 86.62 ± 6.97 |
| Fact-Muon-Matched | 72.98 ± 0.30 | 58.51 ± 3.58 | 87.34 ± 0.89 | 81.04 ± 3.06 |
| Tan-Frob | 72.52 ± 0.69 | 61.52 ± 2.55 | 85.24 ± 1.38 | 90.80 ± 3.59 |
| *Ablation: Base (No-Whiten)* | 73.05 ± 0.60 | 60.72 ± 2.27 | 86.84 ± 0.66 | 84.54 ± 6.39 |
| *Ablation: Hard-Thresh.* | 72.66 ± 0.81 | 57.61 ± 3.48 | 76.86 ± 4.54 | 72.28 ± 7.37 |
| *Ablation: Fixed-Ridge* | 74.11 ± 0.90 | 64.13 ± 1.13 | 84.42 ± 1.88 | 73.92 ± 6.75 |
| *Ablation: Unnorm. Anchor* | — | 64.98 ± 0.92 | — | 75.02 ± 6.11 |

**Frozen Holdout Learning Rates (selected strictly on dev seed `99`)**:
- **Suite 0** ($\sigma_\varepsilon \in \{0.5, 1.5, 3.0\}$): `adamw` `{0.02, 0.02, 0.006}`, `lora_pro` `{0.02, 0.02, 0.006}`, `fact_muon` `{0.06, 0.02, 0.02}`, `fact_muon_matched` / `gifso_dual` / `base` / `fixed_ridge` `{0.02, 0.02, 0.02}`.
- **Suite 1 (`BERT-Tiny`)** ($\omega = 0.01$, head LR $2 \times 10^{-3}$, 4 epochs single / 3 epochs per continual task): `adamw` `0.003`, `lora_pro` `0.009`, `fact_muon` `0.02`, `fact_muon_matched` `0.01`, `gifso_dual` / `fixed_ridge` / `unnorm_anchor` `0.006` (`fixed_ridge` matched-LR control `0.0044`).
- **Suite 2 (`ViT-Tiny-224`)** ($\omega = 0.01$, head LR $3 \times 10^{-3}$, 3 epochs): `adamw` `0.01`, `lora_pro` `0.003`, `fact_muon_matched` `0.01`, `gifso_dual` / `fixed_ridge` `0.006`.
- **Shared LoRA Configuration**: $r = 8$, $\alpha = 16$ ($s = 2$; Suite 0 uses $s = 1$), $\beta = 0.85$, cosine LR decay with 10% linear warmup, covariance refresh $K = 10$ (NLP single) or $K = 8$ (NLP continual and Vision).

</details>

---

## Installation

```bash
git clone https://github.com/MinusGod/GIFSO-Dual.git
cd GIFSO-Dual

# Full installation (optimizer + NLP/Vision benchmarks + plotting + tests)
pip install -e ".[benchmarks,dev]"

# Or minimal optimizer-only installation (PyTorch + NumPy)
pip install -e .
```

---

## Quick Start

### 1. Single-Task LoRA Fine-Tuning (NLP with `[PAD]` Masking)

```python
import torch
import torch.nn.functional as F
from gifso import GIFSODual, active_token_mask, inject_lora

# 1. Inject zero-perturbation balanced LoRA into attention projections
lora_modules = inject_lora(
    encoder,
    target_substrings=("query", "key", "value", "attention.output.dense"),
    rank=8,
    alpha=16.0,
    init_mode="balanced",
    track_cov=True,
)

# 2. Initialize unified GIFSO-Dual optimizer
optimizer = GIFSODual(
    lora_modules=lora_modules,
    head_params=list(classifier.parameters()),
    lr=6e-3,
    head_lr=2e-3,
    weight_decay=1e-2,
    momentum=0.85,
    cov_refresh_every=10,
)

# 3. Single training step with micro-batch split (identical total FLOPs, 50% peak activation memory)
half = input_ids.shape[0] // 2

optimizer.zero_grad()
with active_token_mask(lora_modules, attention_mask[:half]):
    loss1 = F.cross_entropy(model(input_ids[:half], attention_mask[:half]), labels[:half])
loss1.backward()
g1 = [(m.lora_B.grad.clone(), m.lora_A.grad.clone()) for m in lora_modules]
head_g1 = [p.grad.clone() for p in classifier.parameters() if p.grad is not None]

optimizer.zero_grad()
with active_token_mask(lora_modules, attention_mask[half:]):
    loss2 = F.cross_entropy(model(input_ids[half:], attention_mask[half:]), labels[half:])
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
```

### 2. Continual LoRA with Functional Covariance Anchoring

```python
# After finishing Task t, freeze its padding-masked functional input covariance into the anchor:
for m in lora_modules:
    m.snapshot_anchor()

# On Task t+1, GIFSO-Dual automatically protects prior-task functional subspaces via
# M_X(q_spec) = q_spec * (C_bar + anchor_strength * A_bar) + (1 - 0.75 * q_spec) * I.
```

### 3. Inspecting Live Optimizer Telemetry

```python
# Track cross-fitted spectral SNR q_spec, trust-region cap ratio, effective rank, and shrinkage:
print("Latest q_spec:   ", optimizer.telemetry["snr_q"][-1])
print("Cap ratio t/eta: ", optimizer.telemetry["cap_ratio"][-1])
print("Mean EB weight:  ", optimizer.telemetry["mean_shrink"][-1])
print("Effective rank:  ", optimizer.telemetry["eff_rank"][-1])
```

---

## Method & Semantic Ablation Registry

All 13 optimizer configurations reported in the paper share the unified `GIFSOOptimizer(..., variant=...)` interface:

| Variant Key | Paper Name | Precision | Whitening / Anchoring | Shrinkage / Cap |
| :--- | :--- | :---: | :--- | :--- |
| `gifso_dual` | **GIFSO-Dual** | FP64 | SNR-adaptive Cholesky $M_X(q_{\mathrm{spec}})$ + anchor | Cross-fitted $q_{\mathrm{spec}}$ + Smooth EB + Gram quadratic cap |
| `base` | *Base* (Ablation) | FP32 | None | Polar only |
| `hard_thresh` | *Hard-Thresh.* (Ablation) | FP32 | None | Hard-cutoff split-batch shrinkage |
| `fixed_ridge` | *Fixed-Ridge* (Ablation) | FP32 | Fixed-ridge ($\lambda_0 = 0.25$) Cholesky + trace-norm anchor | Hard-cutoff split-batch shrinkage |
| `unnorm_anchor` | *Unnorm. Anchor* (Ablation) | FP32 | Fixed-ridge Cholesky + unnormalized trust-region anchor | Hard-cutoff split-batch shrinkage |
| `frob_snr` | *Frob-SNR (FP64)* (Ablation) | FP64 | Global Frobenius SNR-adaptive Cholesky | Naive $S^2/(S^2+\nu^2)$ + Gram quadratic cap |
| `adamw` | AdamW | FP32 | None | Coordinate-wise AdamW |
| `lora_plus` | LoRA+ | FP32 | None | Asymmetric factor LRs ($\eta_B = 4\eta_A$) |
| `lora_pro` | LoRA-Pro (AdamW) | FP32 | Tangent equivalent gradient ($1/s^2$) | Adam first/second moments |
| `fact_muon` | Fact-Muon | FP32 | None | Independent 5-step Newton–Schulz (standard $A$-scale) |
| `fact_muon_matched` | Fact-Muon-Matched | FP32 | None | Independent 5-step Newton–Schulz ($\sqrt{n/r}$ $A$-scale) |
| `tan_frob` | Tan-Frob (FP32) | FP32 | Tangent $2r \times 2r$ projection | Frobenius normalization + rank-$r$ retraction |
| `frozen_backbone` | Frozen Backbone | FP32 | None | Linear-probe control (classifier head only) |

---

## Reproducing Paper Experiments

```bash
# 1. Run all 7 unit & mathematical invariance tests (~3s on CPU)
pytest -v

# 2. Verify Theorem 1 multi-step GL(r) gauge invariance (Table 1, ~5s on CPU)
python scripts/verify_gauge.py

# 3. Reproduce Suite 0: Multi-step gauge + 12-seed rotated anisotropic recovery (Tables 1 & 2)
python scripts/run_suite0.py --output outputs/suite0_results.json

# 4. Reproduce full locked 12-seed holdout evaluation across Suites 0, 1, and 2 (Tables 1–5)
#    Automatically downloads prajjwal1/bert-tiny, WinKawaks/vit-tiny-patch16-224, GLUE, and FashionMNIST.
python scripts/run_holdout.py --output outputs/holdout_12seed.json

#    Or run individual suites (choices: gauge, suite0, nlp, nlp_cl, vision):
python scripts/run_holdout.py --suites nlp nlp_cl --output outputs/holdout_nlp.json

# 5. Reproduce the 10-method development diagnostic sweep with interior-optimum LR bracketing (Table 6)
python scripts/run_dev_sweep.py --suite both --out-dir outputs/

# 6. Regenerate all 3 publication figures (Figs. 1–3) in vector PDF, 300-DPI PNG, or both
python scripts/generate_figures.py --input results/holdout_12seed.json --out-dir outputs/figures --format both
```

**Environment Variables & Hardware Notes**:
- `GIFSO_DEVICE=cuda|mps|cpu` — explicitly select the compute backend (defaults to `cuda` $\to$ `mps` $\to$ `cpu`).
- `GIFSO_DATA_DIR=/path/to/data` — customize the FashionMNIST dataset directory (auto-downloads via `torchvision` if absent).
- Paper holdout timings were collected on Apple M5 Pro (24 GB unified memory, PyTorch 2.11.0 MPS; note that MPS/CUDA reductions are not bit-deterministic across hardware, while Suite 0 CPU FP64/FP32 checks are deterministic).

---

## Known Boundaries & Limitations

Consistent with Section 6 of the paper, we explicitly highlight current boundaries:

1. **Corrupted-Label Vision OOD**: Although **GIFSO-Dual** significantly narrows the *Fixed-Ridge* ablation's drop on noisy OOD (`+0.49 pp`, $p_{2\mathrm{s,H}} = 0.0186$), partial whitening ($q_{\mathrm{spec}} > 0$) still trails unwhitened `Fact-Muon-Matched` and `AdamW` when 20% label corruption and input image corruption occur simultaneously.
2. **Single-Task Margins vs. `Fact-Muon-Matched`**: While **GIFSO-Dual** decisively beats `Fact-Muon-Matched` on multi-step gauge invariance ($10^{15}\times$), Suite 0 anisotropic recovery ($p_{2\mathrm{s,H}} = 0.0024$), and 4-task continual GLUE (`+7.29 pp`, $p_{2\mathrm{s,H}} = 0.0029$), single-task gains on SST-2 and ViT-Tiny ID (`+0.04` to `+1.12 pp`) are consistently positive but do not clear two-sided Holm–Bonferroni significance at $n = 12$.
3. **Backbone Scale ($n \ge 768$)**: Current benchmarks validate `BERT-Tiny` ($n=128$) and `ViT-Tiny-224` ($n=192$). Evaluating base-scale and LLM backbones with structured covariance approximations (block-diagonal, K-FAC, or Woodbury) beyond the $n > 1024$ diagonal fallback is important future work.

---

## Repository Layout

```text
GIFSO-Dual/
├── assets/
│   ├── fig1_suite0_gauge.png # Paper Fig. 1 (300 DPI)
│   ├── fig2_nlp_12seed.png   # Paper Fig. 2 (300 DPI)
│   └── fig3_vision_12seed.png# Paper Fig. 3 (300 DPI)
├── gifso/
│   ├── __init__.py           # Public API exports
│   ├── lora.py               # LoRALinear (balanced zero-perturbation init, padding-masked cov, anchor)
│   ├── optimizers.py         # GIFSO-Dual (Algorithm 1), 5 semantic ablations, and LoRA baselines
│   ├── stats.py              # Exact 2^n paired sign-flip test, Holm–Bonferroni FWER, bootstrap CI
│   └── benchmarks/
│       ├── suite0.py         # Multi-step GL(r) gauge invariance & rotated anisotropic recovery
│       ├── nlp.py            # Suite 1: BERT-Tiny GLUE (SST-2 clean / 20% noise / 4-task continual)
│       └── vision.py         # Suite 2: ViT-Tiny-224 FashionMNIST (ID & per-sample OOD / 5-task CL)
├── scripts/
│   ├── verify_gauge.py       # Theorem 1 verification CLI (Table 1)
│   ├── run_suite0.py         # Suite 0 reproduction CLI (Tables 1–2)
│   ├── run_holdout.py        # Locked 12-seed holdout evaluation CLI (Tables 1–5)
│   ├── run_dev_sweep.py      # 10-method dev diagnostic sweep CLI (Table 6)
│   └── generate_figures.py   # Publication figure generator (PDF / PNG, Figs. 1–3)
├── results/
│   ├── holdout_12seed.json   # Frozen 12-seed holdout receipts (seeds 100..111)
│   ├── dev_nlp.json          # 5-seed dev NLP diagnostic sweep (seeds 0..4)
│   └── dev_vision.json       # 5-seed dev Vision diagnostic sweep (seeds 0..4)
├── tests/
│   └── test_gifso.py         # Unit & mathematical invariance test suite (7 tests)
├── pyproject.toml
├── requirements.txt
└── LICENSE                   # MIT License
```

---

## Citation & License

If you find this code or paper useful in your research, please cite:

```bibtex
@article{feng2026gifsodual,
  title   = {GIFSO-Dual: Gauge-Invariant Functional Spectral Preconditioning for LoRA via Cross-Fitted SNR-Adaptive Whitening},
  author  = {Vinson Feng and Ga Zhang},
  year    = {2026},
  url     = {https://github.com/MinusGod/GIFSO-Dual}
}
```

Released under the [MIT License](LICENSE).
