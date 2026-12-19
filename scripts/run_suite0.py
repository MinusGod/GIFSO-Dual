"""Run Suite 0: Multi-step GL(r) gauge invariance + 12-seed rotated anisotropic low-rank recovery."""

import argparse
import json
import time
from pathlib import Path

from gifso.benchmarks.suite0 import run_multistep_gauge_suite, run_suite0_fixed
from gifso.stats import holm_bonferroni, paired_statistics

HOLDOUT_SEEDS = list(range(100, 112))

FROZEN_SUITE0_LRS = {
    0.5: {
        "adamw": 0.02,
        "lora_pro": 0.02,
        "fact_muon": 0.06,
        "fact_muon_matched": 0.02,
        "base": 0.02,
        "fixed_ridge": 0.02,
        "gifso_dual": 0.02,
    },
    1.5: {
        "adamw": 0.02,
        "lora_pro": 0.02,
        "fact_muon": 0.02,
        "fact_muon_matched": 0.02,
        "base": 0.02,
        "fixed_ridge": 0.02,
        "gifso_dual": 0.02,
    },
    3.0: {
        "adamw": 0.006,
        "lora_pro": 0.006,
        "fact_muon": 0.02,
        "fact_muon_matched": 0.02,
        "base": 0.02,
        "fixed_ridge": 0.02,
        "gifso_dual": 0.02,
    },
}


def _add_holm(stats_dict: dict):
    hb2 = holm_bonferroni({k: v["p_two_sided"] for k, v in stats_dict.items()})
    hb1 = holm_bonferroni({k: v["p_one_sided_raw"] for k, v in stats_dict.items()})
    for k in stats_dict:
        stats_dict[k]["p_two_sided_holm"] = hb2[k]
        stats_dict[k]["p_one_sided_holm"] = hb1[k]


def main():
    parser = argparse.ArgumentParser(description="Run Suite 0 (Tables 1 & 2).")
    parser.add_argument("--seeds", type=int, nargs="+", default=HOLDOUT_SEEDS)
    parser.add_argument("--output", type=Path, default=Path("outputs/suite0_results.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    gauge = run_multistep_gauge_suite(steps=5)
    suite0 = {}
    for sigma in (0.5, 1.5, 3.0):
        print(f"\n=== Suite 0 (noise={sigma}, {len(args.seeds)} seeds) ===", flush=True)
        res = {}
        for var, lr in FROZEN_SUITE0_LRS[sigma].items():
            res[var] = run_suite0_fixed(sigma, var, lr, args.seeds)
            print(f"  {var:20s} lr={lr:<6g} err={res[var]['mean']:.4f} +- {res[var]['std']:.4f}", flush=True)
        stats_dual, stats_fr = {}, {}
        for base in ("adamw", "lora_pro", "fact_muon", "fact_muon_matched", "base"):
            stats_dual[f"gifso_dual_vs_{base}"] = paired_statistics(
                res[base]["per_seed"], res["gifso_dual"]["per_seed"], direction="min"
            )
            stats_fr[f"fixed_ridge_vs_{base}"] = paired_statistics(
                res[base]["per_seed"], res["fixed_ridge"]["per_seed"], direction="min"
            )
        _add_holm(stats_dual)
        _add_holm(stats_fr)
        suite0[f"noise_{sigma}"] = {
            "results": res,
            "stats_gifso_dual": stats_dual,
            "stats_fixed_ridge": stats_fr,
        }

    payload = {
        "seeds": args.seeds,
        "wall_s": round(time.perf_counter() - t0, 1),
        "gauge_invariance": gauge,
        "suite0": suite0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Suite 0 results to {args.output} ({payload['wall_s']}s)")


if __name__ == "__main__":
    main()
