"""Verify Theorem 1: 5-step GL(r) gauge invariance under kappa(R) in {1, 10, 100} (Table 1)."""

import argparse
import json
from pathlib import Path

from gifso.benchmarks.suite0 import run_multistep_gauge_suite


def main():
    parser = argparse.ArgumentParser(description="Verify multi-step GL(r) gauge invariance (Table 1).")
    parser.add_argument("--steps", type=int, default=5, help="Number of momentum optimization steps.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON path to save measurements.")
    args = parser.parse_args()

    res = run_multistep_gauge_suite(steps=args.steps)
    print(f"{'Method':20s} {'k=1 (5-step)':>14s} {'k=10 (5-step)':>14s} {'k=100 (1-step)':>15s} {'k=100 (5-step)':>15s}")
    print("-" * 82)
    step_key = f"step{args.steps}"
    for var, d in res.items():
        print(
            f"{var:20s} {d['kappa=1'][step_key]:14.2e} {d['kappa=10'][step_key]:14.2e} "
            f"{d['kappa=100']['step1']:15.2e} {d['kappa=100'][step_key]:15.2e}"
        )

    assert res["gifso_dual"]["kappa=100"][step_key] < 1e-12, "GIFSO-Dual failed machine-precision gauge invariance!"
    print("\nPASS: GIFSO-Dual achieves machine-precision multi-step GL(r) gauge invariance (< 1e-12).")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
