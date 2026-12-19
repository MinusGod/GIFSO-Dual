"""Reproduce the full locked 12-seed holdout evaluation (unseen seeds 100..111, Tables 1-5).

All learning rates are frozen from dev tuning (seed 99) prior to evaluating a single holdout
seed. Computes exact 2^12 = 4096 two-sided paired sign-flip permutation p-values, Holm-Bonferroni
FWER corrections, paired bootstrap 95% CIs, and Cohen's d_z.
"""

import argparse
import json
import math
import time
from pathlib import Path

from gifso.benchmarks.nlp import (
    DEFAULT_NLP_MODEL,
    load_glue_tensors,
    load_tokenizer,
    train_continual_4task,
    train_single_task,
)
from gifso.benchmarks.suite0 import run_multistep_gauge_suite, run_suite0_fixed
from gifso.benchmarks.vision import DEFAULT_VISION_MODEL, train_vision_single
from gifso.stats import holm_bonferroni, paired_statistics

HOLDOUT_SEEDS = list(range(100, 112))

SUITE0_LRS = {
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

NLP_LRS = {
    "adamw": 0.003,
    "lora_pro": 0.009,
    "fact_muon": 0.02,
    "fact_muon_matched": 0.01,
    "fixed_ridge": 0.006,
    "gifso_dual": 0.006,
}

VISION_LRS = {
    "adamw": 0.01,
    "lora_pro": 0.003,
    "fact_muon_matched": 0.01,
    "fixed_ridge": 0.006,
    "gifso_dual": 0.006,
}


def _mean_sd(d: dict[str, float]) -> tuple[float, float]:
    vals = list(d.values())
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1))
    return round(mu, 6), round(sd, 6)


def _add_holm_family(stats_dict: dict):
    if not stats_dict:
        return
    hb2 = holm_bonferroni({k: v["p_two_sided"] for k, v in stats_dict.items()})
    hb1 = holm_bonferroni({k: v["p_one_sided_raw"] for k, v in stats_dict.items()})
    for k in stats_dict:
        stats_dict[k]["p_two_sided_holm"] = hb2[k]
        stats_dict[k]["p_one_sided_holm"] = hb1[k]


def main():
    parser = argparse.ArgumentParser(description="Run locked 12-seed holdout evaluation (Tables 1-5).")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("gauge", "suite0", "nlp", "nlp_cl", "vision"),
        default=["gauge", "suite0", "nlp", "nlp_cl", "vision"],
        help="Subset of benchmark suites to execute.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=HOLDOUT_SEEDS)
    parser.add_argument("--nlp-model", default=DEFAULT_NLP_MODEL)
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", type=Path, default=Path("outputs/holdout_12seed.json"))
    args = parser.parse_args()

    t_all = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "provenance": {
            "split": "holdout",
            "seeds": args.seeds,
            "nlp_model": args.nlp_model,
            "vision_model": args.vision_model,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    if "gauge" in args.suites:
        print("=== Holdout 0: Multi-Step GL(r) Gauge Invariance ===", flush=True)
        out["gauge_invariance"] = run_multistep_gauge_suite(steps=5)
        for var, d in out["gauge_invariance"].items():
            print(
                f"  {var:20s} kappa=100: step1={d['kappa=100']['step1']:.2e}  step5={d['kappa=100']['step5']:.2e}",
                flush=True,
            )
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if "suite0" in args.suites:
        out["suite0"] = {}
        for sigma in (0.5, 1.5, 3.0):
            print(f"\n=== Holdout Suite 0 (noise={sigma}, {len(args.seeds)} seeds) ===", flush=True)
            res = {}
            for var, lr in SUITE0_LRS[sigma].items():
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
            _add_holm_family(stats_dual)
            _add_holm_family(stats_fr)
            out["suite0"][f"noise_{sigma}"] = {
                "results": res,
                "stats_gifso_dual": stats_dual,
                "stats_fixed_ridge": stats_fr,
            }
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    tok = load_tokenizer(args.nlp_model) if ("nlp" in args.suites or "nlp_cl" in args.suites) else None

    if "nlp" in args.suites:
        for reg_key, noise in (("nlp_sst2_clean", 0.0), ("nlp_sst2_noisy20", 0.20)):
            print(f"\n=== Holdout Suite 1: {reg_key} ({len(args.seeds)} seeds) ===", flush=True)
            packs = {s: load_glue_tensors("sst2", tok, 96, 2048, 872, s, label_noise=noise) for s in args.seeds}
            res = {}
            for var, lr in NLP_LRS.items():
                t0 = time.perf_counter()
                per_seed = {}
                for s in args.seeds:
                    r = train_single_task(
                        var,
                        "sst2",
                        seed=s,
                        model_name=args.nlp_model,
                        rank=8,
                        lr=lr,
                        head_lr=2e-3,
                        epochs=4,
                        max_train=2048,
                        label_noise=noise,
                        shrink_tau=1.0,
                        cov_damping=0.25,
                        tokenizer=tok,
                        cached_data=packs[s],
                    )
                    per_seed[str(s)] = round(r["final_acc"], 6)
                mu, sd = _mean_sd(per_seed)
                res[var] = {
                    "lr": lr,
                    "mean_acc": mu,
                    "std_acc": sd,
                    "per_seed": per_seed,
                    "wall_s": round(time.perf_counter() - t0, 1),
                }
                print(
                    f"  {var:20s} lr={lr:<6g} acc={mu*100:5.2f}% +- {sd*100:4.2f}% ({res[var]['wall_s']}s)",
                    flush=True,
                )
            stats_dual, stats_fr = {}, {}
            for base in ("adamw", "lora_pro", "fact_muon", "fact_muon_matched"):
                stats_dual[f"gifso_dual_vs_{base}"] = paired_statistics(
                    res[base]["per_seed"], res["gifso_dual"]["per_seed"], direction="max"
                )
                stats_fr[f"fixed_ridge_vs_{base}"] = paired_statistics(
                    res[base]["per_seed"], res["fixed_ridge"]["per_seed"], direction="max"
                )
            _add_holm_family(stats_dual)
            _add_holm_family(stats_fr)
            out[reg_key] = {
                "results": res,
                "stats_gifso_dual": stats_dual,
                "stats_fixed_ridge": stats_fr,
            }
            args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if "nlp_cl" in args.suites:
        print(f"\n=== Holdout Suite 1C: 4-Task Continual GLUE ({len(args.seeds)} seeds) ===", flush=True)
        cl_specs = [
            ("frozen_backbone", "frozen_backbone", 0.0),
            ("adamw", "adamw", 0.003),
            ("lora_pro", "lora_pro", 0.009),
            ("fact_muon_matched", "fact_muon_matched", 0.01),
            ("fixed_ridge", "fixed_ridge", 0.006),
            ("fixed_ridge_matched_lr", "fixed_ridge", 0.0044),
            ("unnorm_anchor", "unnorm_anchor", 0.006),
            ("gifso_dual", "gifso_dual", 0.006),
        ]
        cl_res = {}
        for tag, var, lr in cl_specs:
            t0 = time.perf_counter()
            per_acc, per_forg = {}, {}
            for s in args.seeds:
                r = train_continual_4task(
                    var,
                    seed=s,
                    model_name=args.nlp_model,
                    rank=8,
                    lr=lr,
                    head_lr=2e-3,
                    epochs_per_task=3,
                    max_train=1280,
                    anchor_strength=3.0,
                    shrink_tau=1.0,
                    cov_damping=0.25,
                    tokenizer=tok,
                )
                per_acc[str(s)] = round(r["avg_acc"], 6)
                per_forg[str(s)] = round(r["forgetting"], 6)
            amu, asd = _mean_sd(per_acc)
            fmu, fsd = _mean_sd(per_forg)
            cl_res[tag] = {
                "variant": var,
                "lr": lr,
                "mean_avg_acc": amu,
                "std_avg_acc": asd,
                "mean_forgetting": fmu,
                "std_forgetting": fsd,
                "per_seed_acc": per_acc,
                "per_seed_forgetting": per_forg,
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            print(
                f"  {tag:24s} lr={lr:<6g} AvgAcc={amu*100:5.2f}% +- {asd*100:4.2f}%  "
                f"Forg={fmu*100:5.2f}% ({cl_res[tag]['wall_s']}s)",
                flush=True,
            )
        cl_stats_unnorm, cl_stats_dual = {}, {}
        for base in (
            "frozen_backbone",
            "adamw",
            "lora_pro",
            "fact_muon_matched",
            "fixed_ridge",
            "fixed_ridge_matched_lr",
        ):
            cl_stats_unnorm[f"unnorm_anchor_acc_vs_{base}"] = paired_statistics(
                cl_res[base]["per_seed_acc"], cl_res["unnorm_anchor"]["per_seed_acc"], direction="max"
            )
            cl_stats_dual[f"gifso_dual_acc_vs_{base}"] = paired_statistics(
                cl_res[base]["per_seed_acc"], cl_res["gifso_dual"]["per_seed_acc"], direction="max"
            )
        _add_holm_family(cl_stats_unnorm)
        _add_holm_family(cl_stats_dual)
        out["nlp_continual_4task"] = {
            "results": cl_res,
            "stats_unnorm_anchor": cl_stats_unnorm,
            "stats_gifso_dual": cl_stats_dual,
        }
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if "vision" in args.suites:
        for reg_key, noise in (("vis_fmnist_clean", 0.0), ("vis_fmnist_noisy20", 0.20)):
            print(f"\n=== Holdout Suite 2: {reg_key} ({len(args.seeds)} seeds) ===", flush=True)
            res = {}
            for var, lr in VISION_LRS.items():
                t0 = time.perf_counter()
                per_id, per_ood = {}, {}
                for s in args.seeds:
                    r = train_vision_single(
                        var,
                        seed=s,
                        model_name=args.vision_model,
                        rank=8,
                        lr=lr,
                        head_lr=3e-3,
                        epochs=3,
                        max_train=1280,
                        max_val=1000,
                        label_noise=noise,
                        shrink_tau=1.0,
                        cov_damping=0.25,
                        data_dir=args.data_dir,
                    )
                    per_id[str(s)] = round(r["id_acc"], 6)
                    per_ood[str(s)] = round(r["ood_acc"], 6)
                imu, isd = _mean_sd(per_id)
                omu, osd = _mean_sd(per_ood)
                res[var] = {
                    "lr": lr,
                    "mean_id_acc": imu,
                    "std_id_acc": isd,
                    "mean_ood_acc": omu,
                    "std_ood_acc": osd,
                    "per_seed_id": per_id,
                    "per_seed_ood": per_ood,
                    "wall_s": round(time.perf_counter() - t0, 1),
                }
                print(
                    f"  {var:20s} lr={lr:<6g} ID={imu*100:5.2f}% +- {isd*100:4.2f}%  "
                    f"OOD={omu*100:5.2f}% +- {osd*100:4.2f}% ({res[var]['wall_s']}s)",
                    flush=True,
                )
            stats_id, stats_ood = {}, {}
            for base in ("adamw", "lora_pro", "fact_muon_matched", "fixed_ridge"):
                stats_id[f"gifso_dual_id_vs_{base}"] = paired_statistics(
                    res[base]["per_seed_id"], res["gifso_dual"]["per_seed_id"], direction="max"
                )
                stats_ood[f"gifso_dual_ood_vs_{base}"] = paired_statistics(
                    res[base]["per_seed_ood"], res["gifso_dual"]["per_seed_ood"], direction="max"
                )
            _add_holm_family(stats_id)
            _add_holm_family(stats_ood)
            out[reg_key] = {
                "results": res,
                "stats_id_gifso_dual": stats_id,
                "stats_ood_gifso_dual": stats_ood,
            }
            args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    out["provenance"]["wall_s"] = round(time.perf_counter() - t_all, 1)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved locked holdout results to {args.output} ({out['provenance']['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
