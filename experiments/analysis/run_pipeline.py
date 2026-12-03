"""Run the checkpoint-selection analysis on every run in a results folder (tasks 2.4-2.5).

For each finished run (a folder with config.json), it computes where rules R0-R6 end the initial
stage, then the validation and test exact AURC of diverse selection after each rule, of random and
evenly spaced picks after the same start, and of the baselines (uniform, random, last epochs, all
checkpoints, Softmax Response). Then it averages over seeds.

Usage, from the repository root:
    python experiments/analysis/run_pipeline.py                       # runs in sptd_code/results/
    python experiments/analysis/run_pipeline.py --include-legacy      # also the old seed-42 run
    python experiments/analysis/run_pipeline.py --runs sptd_code/results/<run_folder> --out /tmp/x

Writes to --out (default experiments/analysis/output/):
    rule_starts.csv   where each rule ends the initial stage, per run
    results.csv       one row per run, k, method and rule setting
    curves.csv        change rate, agreement with the final model and validation accuracy per checkpoint
    start_curve.csv   AURC of diverse selection against its starting epoch (task 4.4), per run
    start_curve_summary.csv  start_curve.csv averaged over seeds
    summary.csv       results.csv averaged over seeds (mean, sd, number of seeds)
    starts_summary.csv  rule_starts.csv averaged over seeds
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from sptd_analysis.data import find_runs, load_run
from sptd_analysis.pipeline import (K_VALUES, N_DRAWS, analyze_run, curves, start_curve, summarize,
                                    summarize_start_curve, summarize_starts)

REPO = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"),
                        help="folder that holds the run folders")
    parser.add_argument("--runs", nargs="*", help="specific run folders (instead of --results)")
    parser.add_argument("--include-legacy", action="store_true",
                        help="also runs without config.json (from before task 2.1), such as the old seed-42 run")
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    parser.add_argument("--k", type=int, nargs="+", default=list(K_VALUES), help="numbers of checkpoints to select")
    parser.add_argument("--draws", type=int, default=N_DRAWS, help="draws per random baseline")
    args = parser.parse_args()

    if not args.runs and not Path(args.results).is_dir():
        sys.exit(f"{args.results} isn't a folder; copy the runs back first (experiments/slurm/README.md, section 5).")
    folders = [Path(r) for r in args.runs] if args.runs else find_runs(args.results, args.include_legacy)
    if not folders:
        sys.exit(f"No finished runs in {args.results} (folders with config.json; "
                 "add --include-legacy for older runs).")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_starts, all_results, all_curves, all_start_curves = [], [], [], []
    for folder in folders:
        t0 = time.time()
        run = load_run(folder)
        print(f"{run.name}: {folder.name}\n  validation {run.preds_val.shape}, test {run.preds_te.shape}, "
              f"{run.per_epoch} checkpoint(s) per epoch, "
              f"{'aligned' if run.aligned else 'NOT aligned (mapped by position)'}")
        starts, results = analyze_run(run, ks=args.k, n_draws=args.draws)
        all_starts.append(starts)
        all_results.append(results)
        all_curves.append(curves(run))
        all_start_curves.append(start_curve(run, ks=args.k))
        print(f"  done in {time.time() - t0:.0f} s")

    starts = pd.concat(all_starts, ignore_index=True)
    results = pd.concat(all_results, ignore_index=True)
    starts.to_csv(out / "rule_starts.csv", index=False)
    results.to_csv(out / "results.csv", index=False)
    pd.concat(all_curves, ignore_index=True).to_csv(out / "curves.csv", index=False)
    start_curves = pd.concat(all_start_curves, ignore_index=True)
    start_curves.to_csv(out / "start_curve.csv", index=False)
    summarize_start_curve(start_curves).to_csv(out / "start_curve_summary.csv", index=False)
    summary = summarize(results)
    summary.to_csv(out / "summary.csv", index=False)
    starts_summary = summarize_starts(starts)
    starts_summary.to_csv(out / "starts_summary.csv", index=False)

    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 40)
    print("\nWhere each rule ends the initial stage (epoch, mean over seeds):")
    print(starts_summary.to_string(index=False, float_format="%.1f"))
    print("\nTest exact AURC, mean over seeds (diverse after each rule, and baselines):")
    keep = summary["method"].isin(["diverse", "diverse, setting chosen on validation"]) | (summary["rule"] == "")
    print(summary[keep].to_string(index=False, float_format="%.4f"))
    print(f"\nWrote {', '.join(p.name for p in sorted(out.glob('*.csv')))} to {out}")


if __name__ == "__main__":
    main()
