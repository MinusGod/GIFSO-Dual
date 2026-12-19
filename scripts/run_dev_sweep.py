"""Reproduce the 10-method dev diagnostic sweep (interior-optimum LR bracketing on seed 99, eval on seeds 0..4)."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from gifso.benchmarks.nlp import (
    DEFAULT_NLP_MODEL,
    load_glue_tensors,
    load_tokenizer,
    train_continual_4task,
    train_single_task,
)
from gifso.benchmarks.vision import (
    DEFAULT_VISION_MODEL,
    load_fmnist_raw,
    train_vision_continual_5task,
    train_vision_single,
)

DEV_SEEDS = [0, 1, 2, 3, 4]

DEV_VARIANTS = (
    "frozen_backbone",
    "adamw",
    "lora_plus",
    "lora_pro",
    "fact_muon",
    "fact_muon_matched",
    "tan_frob",
    "base",
    "hard_thresh",
    "fixed_ridge",
)

LR_GRIDS = {
    "frozen_backbone": [0.0],
    "adamw": [1e-3, 3e-3, 1e-2],
    "lora_plus": [5e-4, 1.5e-3, 5e-3],
    "lora_pro": [3e-4, 1e-3, 3e-3],
    "fact_muon": [2e-3, 6e-3, 2e-2],
    "fact_muon_matched": [1e-3, 3e-3, 1e-2],
    "tan_frob": [3e-3, 1e-2, 3e-2],
    "base": [2e-3, 6e-3, 2e-2],
    "hard_thresh": [2e-3, 6e-3, 2e-2],
    "fixed_ridge": [2e-3, 6e-3, 2e-2],
    "unnorm_anchor": [2e-3, 6e-3, 2e-2],
    "gifso_dual": [2e-3, 6e-3, 2e-2],
}


def _bracket_lr(eval_fn, initial_grid: list[float], max_expand: int = 2):
    if len(initial_grid) == 1:
        return initial_grid[0], {"grid": initial_grid, "interior": True}
    scores = {lr: eval_fn(lr) for lr in initial_grid}
    for _ in range(max_expand):
        ordered = sorted(scores)
        best = max(ordered, key=lambda x: scores[x])
        if best == ordered[0] and best > 1e-5:
            cand = round(best / 3.0, 8)
            scores[cand] = eval_fn(cand)
        elif best == ordered[-1] and best < 0.3:
            cand = round(best * 3.0, 8)
            scores[cand] = eval_fn(cand)
        else:
            break
    ordered = sorted(scores)
    best = max(ordered, key=lambda x: scores[x])
    return best, {"grid": ordered, "interior": ordered[0] < best < ordered[-1]}


def _mean_sd(d: dict[str, float]) -> tuple[float, float]:
    vals = list(d.values())
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1))
    return round(mu, 5), round(sd, 5)


def run_nlp_dev(model_name: str, output_path: Path):
    t0 = time.perf_counter()
    tok = load_tokenizer(model_name)
    tr_ids, tr_mask, tr_y, _, _, _ = load_glue_tensors("sst2", tok, 96, 2048, 128, 99, label_noise=0.0)
    cut = int(0.8 * len(tr_y))
    dev_pack = (tr_ids[:cut], tr_mask[:cut], tr_y[:cut], tr_ids[cut:], tr_mask[cut:], tr_y[cut:])

    clean_packs = {s: load_glue_tensors("sst2", tok, 96, 2048, 872, s, label_noise=0.0) for s in DEV_SEEDS}
    out = {"provenance": {"split": "dev", "suite": "nlp", "seeds": DEV_SEEDS}, "nlp_sst2_clean": {}, "nlp_continual_4task": {}}
    tuned_lrs = {}

    for var in DEV_VARIANTS:
        best_lr, meta = _bracket_lr(
            lambda lr: train_single_task(
                var, "sst2", seed=99, model_name=model_name, lr=lr, epochs=4, tokenizer=tok, cached_data=dev_pack
            )["final_acc"],
            LR_GRIDS[var],
        )
        tuned_lrs[var] = best_lr
        per_seed = {
            str(s): round(
                train_single_task(
                    var, "sst2", seed=s, model_name=model_name, lr=best_lr, epochs=4, tokenizer=tok, cached_data=clean_packs[s]
                )["final_acc"],
                5,
            )
            for s in DEV_SEEDS
        }
        mu, sd = _mean_sd(per_seed)
        out["nlp_sst2_clean"][var] = {"lr": best_lr, "meta": meta, "mean_acc": mu, "std_acc": sd, "per_seed": per_seed}
        print(f"[NLP clean] {var:18s} lr={best_lr:<6g} acc={mu*100:5.2f}% +- {sd*100:4.2f}%", flush=True)

    for var in (*DEV_VARIANTS, "unnorm_anchor"):
        lr = tuned_lrs.get(var, tuned_lrs["fixed_ridge"])
        per_acc, per_forg = {}, {}
        for s in DEV_SEEDS:
            r = train_continual_4task(var, seed=s, model_name=model_name, lr=lr, epochs_per_task=3, tokenizer=tok)
            per_acc[str(s)] = round(r["avg_acc"], 5)
            per_forg[str(s)] = round(r["forgetting"], 5)
        amu, asd = _mean_sd(per_acc)
        fmu, fsd = _mean_sd(per_forg)
        out["nlp_continual_4task"][var] = {
            "lr": lr, "mean_avg_acc": amu, "std_avg_acc": asd, "mean_forgetting": fmu, "std_forgetting": fsd,
            "per_seed_acc": per_acc, "per_seed_forgetting": per_forg,
        }
        print(f"[NLP CL]    {var:18s} lr={lr:<6g} avg={amu*100:5.2f}% +- {asd*100:4.2f}%", flush=True)

    out["provenance"]["wall_s"] = round(time.perf_counter() - t0, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def run_vision_dev(model_name: str, data_dir: str, output_path: Path):
    t0 = time.perf_counter()
    all_tr_x, all_tr_y, _, _ = load_fmnist_raw(data_dir=data_dir)
    dev_pack = (all_tr_x[50000:50768], all_tr_y[50000:50768], all_tr_x[50768:51168], all_tr_y[50768:51168])
    out = {"provenance": {"split": "dev", "suite": "vision", "seeds": DEV_SEEDS}, "vis_fmnist_clean": {}, "vis_continual_5task": {}}
    tuned_lrs = {}

    for var in DEV_VARIANTS:
        best_lr, meta = _bracket_lr(
            lambda lr: train_vision_single(
                var, seed=99, model_name=model_name, lr=lr, epochs=2, max_train=768, max_val=400, cached_data=dev_pack
            )["id_acc"],
            LR_GRIDS[var],
        )
        tuned_lrs[var] = best_lr
        per_id, per_ood = {}, {}
        for s in DEV_SEEDS:
            r = train_vision_single(
                var, seed=s, model_name=model_name, lr=best_lr, epochs=3, max_train=1280, max_val=1000, data_dir=data_dir
            )
            per_id[str(s)] = round(r["id_acc"], 5)
            per_ood[str(s)] = round(r["ood_acc"], 5)
        imu, isd = _mean_sd(per_id)
        omu, osd = _mean_sd(per_ood)
        out["vis_fmnist_clean"][var] = {
            "lr": best_lr, "meta": meta, "mean_id_acc": imu, "std_id_acc": isd, "mean_ood_acc": omu, "std_ood_acc": osd,
            "per_seed_id": per_id, "per_seed_ood": per_ood,
        }
        print(f"[Vis clean] {var:18s} lr={best_lr:<6g} ID={imu*100:5.2f}% +- {isd*100:4.2f}%", flush=True)

    for var in (*DEV_VARIANTS, "unnorm_anchor"):
        lr = tuned_lrs.get(var, tuned_lrs["fixed_ridge"])
        per_acc, per_forg = {}, {}
        for s in DEV_SEEDS:
            r = train_vision_continual_5task(var, seed=s, model_name=model_name, lr=lr, data_dir=data_dir)
            per_acc[str(s)] = round(r["avg_acc"], 5)
            per_forg[str(s)] = round(r["forgetting"], 5)
        amu, asd = _mean_sd(per_acc)
        fmu, fsd = _mean_sd(per_forg)
        out["vis_continual_5task"][var] = {
            "lr": lr, "mean_avg_acc": amu, "std_avg_acc": asd, "mean_forgetting": fmu, "std_forgetting": fsd,
            "per_seed_acc": per_acc, "per_seed_forgetting": per_forg,
        }
        print(f"[Vis CL]    {var:18s} lr={lr:<6g} avg={amu*100:5.2f}% +- {asd*100:4.2f}%", flush=True)

    out["provenance"]["wall_s"] = round(time.perf_counter() - t0, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run 10-method dev diagnostic sweep (Table 6).")
    parser.add_argument("--suite", choices=("nlp", "vision", "both"), default="both")
    parser.add_argument("--nlp-model", default=DEFAULT_NLP_MODEL)
    parser.add_argument("--vision-model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if args.suite in ("nlp", "both"):
        run_nlp_dev(args.nlp_model, args.out_dir / "dev_nlp.json")
    if args.suite in ("vision", "both"):
        run_vision_dev(args.vision_model, args.data_dir, args.out_dir / "dev_vision.json")


if __name__ == "__main__":
    main()
