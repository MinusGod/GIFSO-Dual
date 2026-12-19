"""Exact paired sign-flip permutation tests, Holm-Bonferroni FWER, and paired bootstrap CIs."""

import itertools
import math
import random


def _finite_float(value, label: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite numeric value")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{label} contains NaN or Inf")
    return v


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment."""
    items = [(str(k), _finite_float(v, f"p_values[{k}]")) for k, v in p_values.items()]
    m = len(items)
    if m == 0:
        return {}
    items.sort(key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


def paired_statistics(
    baseline_by_seed: dict[str, float],
    candidate_by_seed: dict[str, float],
    *,
    direction: str = "max",
    n_boot: int = 2000,
    rng_seed: int = 2026,
) -> dict:
    """Compute exact 2^n paired sign-flip permutation p-values, paired bootstrap 95% CI, and Cohen's d_z.

    For n <= 12 paired seeds, enumerates all 2^n sign configurations exactly (minimum achievable
    two-sided p = 2 / 2^12 = 0.000488 for n = 12). Falls back to 10,000 Monte Carlo permutations
    when n > 12.
    """
    if direction not in ("min", "max"):
        raise ValueError("direction must be 'min' or 'max'")
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 100:
        raise ValueError("n_boot must be an integer >= 100")

    b_keys = sorted(str(k) for k in baseline_by_seed)
    c_keys = sorted(str(k) for k in candidate_by_seed)
    if not b_keys or b_keys != c_keys:
        raise ValueError("baseline_by_seed and candidate_by_seed must share identical seed keys")

    b_map = {str(k): _finite_float(v, f"baseline[{k}]") for k, v in baseline_by_seed.items()}
    c_map = {str(k): _finite_float(v, f"candidate[{k}]") for k, v in candidate_by_seed.items()}
    n = len(b_keys)
    b_vals = [b_map[k] for k in b_keys]
    c_vals = [c_map[k] for k in c_keys]
    sign = 1.0 if direction == "max" else -1.0
    gains = [sign * (c - b) for b, c in zip(b_vals, c_vals)]
    b_mean = sum(b_vals) / n
    c_mean = sum(c_vals) / n
    mean_gain = sum(gains) / n

    def _std(xs, mu):
        if len(xs) < 2:
            return 0.0
        return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))

    b_std = _std(b_vals, b_mean)
    c_std = _std(c_vals, c_mean)
    g_std = _std(gains, mean_gain)
    if g_std > 1e-12:
        cohens_dz = round(mean_gain / g_std, 4)
        cohens_dz_status = "finite"
    elif abs(mean_gain) <= 1e-12:
        cohens_dz = 0.0
        cohens_dz_status = "identical"
    else:
        cohens_dz = None
        cohens_dz_status = "zero_variance"

    denom = abs(b_mean) if abs(b_mean) > 1e-12 else 1.0
    rel_pct = 100.0 * mean_gain / denom
    wins = sum(1 for g in gains if g > 0)
    ties = sum(1 for g in gains if g == 0)

    obs = abs(mean_gain)
    all_zero = all(abs(g) <= 1e-15 for g in gains)
    if all_zero:
        p_two_sided = 1.0
        p_one_sided = 1.0
    elif n <= 12:
        total = 1 << n
        ge_two = 0
        ge_one = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = sum(s * g for s, g in zip(signs, gains)) / n
            if abs(val) >= obs - 1e-15:
                ge_two += 1
            if val >= mean_gain - 1e-15:
                ge_one += 1
        p_two_sided = 1.0 if obs <= 1e-15 else (ge_two / total)
        p_one_sided = ge_one / total
    else:
        rng = random.Random(rng_seed)
        perms = 10_000
        ge_two = 1
        ge_one = 1
        for _ in range(perms):
            val = sum((1.0 if rng.random() < 0.5 else -1.0) * g for g in gains) / n
            if abs(val) >= obs - 1e-15:
                ge_two += 1
            if val >= mean_gain - 1e-15:
                ge_one += 1
        p_two_sided = 1.0 if obs <= 1e-15 else (ge_two / (perms + 1))
        p_one_sided = ge_one / (perms + 1)

    rng = random.Random(rng_seed + 17)
    boot = []
    for _ in range(n_boot):
        sample = [gains[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(sample) / n)
    boot.sort()
    ci_lo = boot[int(0.025 * (n_boot - 1))]
    ci_hi = boot[int(0.975 * (n_boot - 1))]

    return {
        "n_seeds": n,
        "direction": direction,
        "baseline_mean": round(b_mean, 6),
        "baseline_std": round(b_std, 6),
        "candidate_mean": round(c_mean, 6),
        "candidate_std": round(c_std, 6),
        "mean_gain": round(mean_gain, 6),
        "rel_improvement_pct": round(rel_pct, 4),
        "cohens_dz": cohens_dz,
        "cohens_dz_status": cohens_dz_status,
        "p_two_sided": round(p_two_sided, 6),
        "p_one_sided": round(p_one_sided, 6),
        "p_one_sided_raw": p_one_sided,
        "ci95_gain": [round(ci_lo, 6), round(ci_hi, 6)],
        "wins": wins,
        "ties": ties,
        "win_rate": round(wins / n, 4),
    }
