"""Post hoc checks for the budget sweep (Phase 7, task 7.4), chosen after seeing its results.

budget_sweep.py tested expectations committed before it ran. The checks here were chosen afterwards,
to explain what it found; docs/report/results_vs_expectations_budget.md marks them post hoc.
    1. The floor a start sets: SPTD with all checkpoints from checkpoint s on, against all checkpoints,
       for starts s in the first epochs. A selection after s can't use what s cuts.
    2. Each diverse selection against its own floor: how much of its gap to all checkpoints comes
       from the start, and how much from keeping only k checkpoints after it.
    3. Spans of training: SPTD with all checkpoints of one span, plus T-2: the first epochs, where
       diverse selection after R0 10% picks (epochs 10-24), and the later phases.
    4. GTSRB: diverse selection after R4 >=70% (start: checkpoint 2) with checkpoint 1 added.

Usage, from the repository root, after budget_sweep.py:
    python experiments/analysis/budget_posthoc.py [--results sptd_code/results] [--out experiments/analysis/output]

Writes <out>/budget_floor.csv (the floor per run and start) and <out>/budget_posthoc.txt.
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from budget_sweep import ALL, DIV0, DIV4, NAMES, Report, add_ratio, datasets
from sptd_analysis.data import find_runs, load_run
from sptd_analysis.metrics import exact_aurc
from sptd_analysis.rules import default_settings
from sptd_analysis.selection import Scorer

REPO = Path(__file__).resolve().parents[2]
FLOOR_EPOCHS = (1, 2, 3, 5, 10, 15, 20, 25)  # starts at these epochs, after every checkpoint of epoch 0


def posthoc_run(path):
    run = load_run(path)
    T, p, y, final = run.T_val, run.per_epoch, run.true_te, run.preds_te[:, -1]
    score = Scorer(run.preds_te)
    aurc = lambda idx: exact_aurc(y, final, score(run.to_test(idx)))
    base = exact_aurc(y, final, score(range(run.T_te)))
    rules = {s.label: s for s in default_settings()}
    named = {int(rules["R0 10%"].start(run)): "R0 10%", int(rules["R4 >=70%"].start(run)): "R4 >=70%"}
    starts = sorted(set(range(1, p + 1)) | {e * p for e in FLOOR_EPOCHS} | set(named))
    floor = [dict(dataset=run.dataset, seed=run.seed, start=s, start_epoch=s / p, rule=named.get(s, ""),
                  ratio=aurc(range(s, T - 1)) / base) for s in starts]
    spans = {"epochs 0-9 + T-2": list(range(1, 10 * p)) + [T - 2],
             "epochs 10-24 + T-2": list(range(10 * p, 25 * p)) + [T - 2],
             "epochs 25-99": list(range(25 * p, T - 1)),
             "epochs 50-99": list(range(50 * p, T - 1))}
    span_rows = [dict(dataset=run.dataset, seed=run.seed, span=name, checkpoints=len(idx), ratio=aurc(idx) / base)
                 for name, idx in spans.items()]
    return floor, span_rows, (run.dataset, run.seed, base, T)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"))
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    parser.add_argument("--jobs", type=int, default=min(15, os.cpu_count() or 1))
    args = parser.parse_args()
    out = Path(args.out)
    runs = find_runs(args.results)
    with Pool(args.jobs) as pool:
        parts = pool.map(posthoc_run, runs)
    floor = pd.DataFrame([r for f, _, _ in parts for r in f])
    spans = pd.DataFrame([r for _, s, _ in parts for r in s])
    floor.to_csv(out / "budget_floor.csv", index=False)
    sweep = add_ratio(pd.read_csv(out / "budget_sweep.csv"))
    ds = datasets(sweep)
    rep = Report()
    rep("Post hoc checks for the budget sweep, chosen after seeing its results (budget_sweep.txt).")
    rep("ratio = test AURC / that of SPTD with all checkpoints in the same run. Means over the 3 seeds unless shown per seed.")
    # Checkpoint 0 has weight 0, so starting at checkpoint 1 must change nothing.
    assert np.allclose(floor[floor["start"] == 1]["ratio"], 1.0), "the floor at checkpoint 1 should be 1"

    rep.section("1. The floor a start sets: SPTD with all checkpoints from the start on (ratio to all checkpoints)")
    for d in ds:
        f = floor[floor["dataset"] == d]
        p = int(f[f["start_epoch"] == 1]["start"].iloc[0])
        rep(f"\n{NAMES.get(d, d)} ({p} checkpoints per epoch)")
        first = f[f["start"] <= p].groupby("start")["ratio"].agg(["mean", "min", "max"])
        rep("  start at checkpoint (epoch 0):  " + "  ".join(f"{s}: {r['mean']:.3f}" for s, r in first.iterrows()))
        later = f[f["start"] >= p].groupby("start_epoch")["ratio"].agg(["mean", "min", "max"])
        rep("  start at epoch:                 " + "  ".join(f"{e:g}: {r['mean']:.3f}" for e, r in later.iterrows()))
        for rule in ("R4 >=70%", "R0 10%"):
            g = f[f["rule"] == rule].sort_values("seed")
            rep(f"  {rule} (start {'/'.join(map(str, g['start']))}): per seed {' / '.join(f'{v:.3f}' for v in g['ratio'])}")

    rep.section("2. Each diverse selection against its own floor (mean over seeds of selection / floor)")
    rep("gap = selection / all checkpoints; floor = all checkpoints after the same start / all checkpoints;")
    rep("left = selection / floor, the part of the gap that keeping only k checkpoints after the start costs.")
    fl = floor[floor["rule"] != ""].set_index(["dataset", "seed", "rule"])["ratio"]
    rule_of = {DIV0: "R0 10%", DIV4: "R4 >=70%"}
    for d in ds:
        rep(f"\n{NAMES.get(d, d)}")
        for sel, rule in rule_of.items():
            x = sweep[(sweep["dataset"] == d) & (sweep["selection"] == sel)].copy()
            x["floor"] = [fl[(d, s, rule)] for s in x["seed"]]
            x["left"] = x["ratio"] / x["floor"]
            g = x.groupby("k")[["ratio", "floor", "left"]].mean()
            cells = "  ".join(f"k={k}: {r['ratio']:.2f} = {r['floor']:.2f} x {r['left']:.2f}" for k, r in g.loc[[10, 20, 50, 100, 400]].iterrows())
            rep(f"  {sel:24s} {cells}")

    rep.section("3. Spans of training: SPTD with all checkpoints of one span (ratio to all checkpoints)")
    g = spans.groupby(["dataset", "span"], sort=False)["ratio"].agg(["mean", "min", "max"])
    n = spans.groupby(["dataset", "span"], sort=False)["checkpoints"].first()
    for d in ds:
        rep(f"  {NAMES.get(d, d):13s} " + "   ".join(f"{s} ({n[(d, s)]} ckpts): {r['mean']:.2f} [{r['min']:.2f}-{r['max']:.2f}]"
                                                 for s, r in g.loc[d].iterrows()))
    rep("\n  For comparison, diverse after R0 10% at k = 50 and 100, with its share of picks in epochs 10-24:")
    for d in ds:
        x = sweep[(sweep["dataset"] == d) & (sweep["selection"] == DIV0) & sweep["k"].isin([50, 100])]
        cells = "   ".join(f"k={k}: {r['ratio']:.2f} ({r['phase1_share']:.0%} in phase 1)" for k, r in x.groupby("k")[["ratio", "phase1_share"]].mean().iterrows())
        rep(f"  {NAMES.get(d, d):13s} {cells}")

    if "gtsrb" in ds:
        rep.section("4. GTSRB: diverse selection after R4 >=70% (start: checkpoint 2), with checkpoint 1 added")
        bases = {(d, s): (b, T) for d, s, b, T in (x for _, _, x in parts)}
        runs_by = {(load_run(r).dataset, load_run(r).seed): r for r in runs if "gtsrb" in Path(r).name}
        for (d, s), path in sorted(runs_by.items()):
            run = load_run(path)
            score = Scorer(run.preds_te)
            y, final = run.true_te, run.preds_te[:, -1]
            base = bases[(d, s)][0]
            cells = []
            for k in (10, 20, 50, 400):
                idx = [int(i) for i in sweep[(sweep["dataset"] == d) & (sweep["seed"] == s) & (sweep["selection"] == DIV4)
                                             & (sweep["k"] == k)]["checkpoints"].iloc[0].split()]
                without = exact_aurc(y, final, score(run.to_test(idx))) / base
                with1 = exact_aurc(y, final, score(run.to_test(sorted(set(idx) | {1})))) / base
                cells.append(f"k={k}: {without:.3f} -> {with1:.3f}")
            rep(f"  seed {s}: " + "   ".join(cells))
    (out / "budget_posthoc.txt").write_text("\n".join(rep.lines) + "\n")
    print(f"\nWrote budget_floor.csv and budget_posthoc.txt in {out}")


if __name__ == "__main__":
    main()
