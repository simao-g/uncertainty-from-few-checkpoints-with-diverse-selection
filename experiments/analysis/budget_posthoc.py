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
    5. Keeping the first checkpoints whatever the start (task 5.3): both diverse selections, at the same
       budget k, with three anchors added, the first checkpoints whose validation predictions agree with
       the final model's on 25%, 50% and 75% of points (select_anchored in sptd_analysis/selection.py).
       Chosen after checks 1-4, and after trying four versions of the idea on these runs (checkpoint 1;
       the 50% anchor; the 30% and 70% anchors; these three). It is defined here so it can be tested on
       Stanford Cars and Food-101 (docs/report/expectations_cars_food.md).
    6. What the floor of check 1 goes with: for both starts, the share of the final model's test errors that
       at least one checkpoint after the start flags (the rest get score 0 from those checkpoints, so only
       the cut ones can order them), and the share of test points at score 0.
    7. Whether the anchors make the start matter less: diverse selection with and without them, from
       every whole-epoch start 0-60 (the AURC-vs-start curve of task 4.4), at k = 10 and 20.

Stanford Cars and Food-101 (task 5.3) were trained after these checks were chosen. On them, checks 1 and 6
give the floors and the errors flagged after each start that expectations N2 and N5 predict, and check 7
tests N7 (c) (docs/report/expectations_cars_food.md, committed in 5c8db01 before their runs were trained).

Usage, from the repository root, after budget_sweep.py:
    python experiments/analysis/budget_posthoc.py [--results sptd_code/results] [--out experiments/analysis/output]

Writes <out>/budget_floor.csv (the floor per run and start), <out>/budget_anchors.csv (check 5, one row per
run, selection and k), <out>/budget_anchor_curve.csv (check 7, one row per run and start epoch) and
<out>/budget_posthoc.txt.
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from budget_sweep import ALL, ANCHORED, BUDGETS, CLOSE, DIV0, DIV4, NAMES, Report, add_ratio, budgets_of, datasets
from sptd_analysis.data import find_runs, load_run
from sptd_analysis.metrics import exact_aurc
from sptd_analysis.rules import agreement_with_final, default_settings
from sptd_analysis.pipeline import MAX_START_EPOCH
from sptd_analysis.selection import (ANCHOR_LEVELS, Scorer, anchors, get_a_t, hamming_matrix, select_anchored,
                                     select_diverse)

REPO = Path(__file__).resolve().parents[2]
FLOOR_EPOCHS = (1, 2, 3, 5, 10, 15, 20, 25)  # starts at these epochs, after every checkpoint of epoch 0
CURVE_KS = (10, 20)  # check 7; at k = 3 and 5 the anchors would leave too few picks after the start


def posthoc_run(path):
    run = load_run(path)
    T, p, y, final = run.T_val, run.per_epoch, run.true_te, run.preds_te[:, -1]
    score = Scorer(run.preds_te)
    aurc = lambda idx: exact_aurc(y, final, score(run.to_test(idx)))
    base = exact_aurc(y, final, score(range(run.T_te)))
    rules = {s.label: s for s in default_settings()}
    named = {int(rules["R0 10%"].start(run)): "R0 10%", int(rules["R4 >=70%"].start(run)): "R4 >=70%"}
    wrong = final != y
    starts = sorted(set(range(1, p + 1)) | {e * p for e in FLOOR_EPOCHS} | set(named))
    floor = []
    for s in starts:
        after = score(run.to_test(range(s, T - 1)))
        floor.append(dict(dataset=run.dataset, seed=run.seed, start=s, start_epoch=s / p, rule=named.get(s, ""),
                          ratio=exact_aurc(y, final, after) / base, errors_flagged=(after[wrong] > 0).mean(),
                          zero_share=(after == 0).mean()))
    spans = {"epochs 0-9 + T-2": list(range(1, 10 * p)) + [T - 2],
             "epochs 10-24 + T-2": list(range(10 * p, 25 * p)) + [T - 2],
             "epochs 25-99": list(range(25 * p, T - 1)),
             "epochs 50-99": list(range(50 * p, T - 1))}
    span_rows = [dict(dataset=run.dataset, seed=run.seed, span=name, checkpoints=len(idx), ratio=aurc(idx) / base)
                 for name, idx in spans.items()]
    # Check 5: the anchored versions of both diverse selections, at the sweep's budgets.
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])
    agreement = agreement_with_final(run.preds_val)
    keep = anchors(agreement)
    anchor_rows = []
    for sel, rule in ((DIV0, "R0 10%"), (DIV4, "R4 >=70%")):
        start = int(rules[rule].start(run))
        for k in budgets_of(T):
            idx = select_anchored(a_val, agreement, k, start, dist)
            if idx is not None:
                anchor_rows.append(dict(dataset=run.dataset, seed=run.seed, selection=ANCHORED[sel], k=k, ratio=aurc(idx) / base,
                                        anchors=" ".join(map(str, keep)), anchor_epochs=" ".join(f"{t / p:.2f}" for t in keep),
                                        checkpoints=" ".join(map(str, idx))))
    # Check 7: the start curve with and without the anchors.
    curve_rows = []
    for e in range(MAX_START_EPOCH + 1):
        row = dict(dataset=run.dataset, seed=run.seed, start_epoch=e)
        for k in CURVE_KS:
            row[f"diverse_k{k}"] = aurc(select_diverse(a_val, k, e * p, dist)) / base
            idx = select_anchored(a_val, agreement, k, e * p, dist)
            row[f"anchored_k{k}"] = aurc(idx) / base if idx is not None else np.nan
        curve_rows.append(row)
    return floor, span_rows, (run.dataset, run.seed, base, T), anchor_rows, curve_rows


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
    floor = pd.DataFrame([r for f, _, _, _, _ in parts for r in f])
    spans = pd.DataFrame([r for _, s, _, _, _ in parts for r in s])
    anchored = pd.DataFrame([r for _, _, _, a, _ in parts for r in a])
    curve = pd.DataFrame([r for *_, c in parts for r in c])
    floor.to_csv(out / "budget_floor.csv", index=False)
    anchored.to_csv(out / "budget_anchors.csv", index=False)
    curve.to_csv(out / "budget_anchor_curve.csv", index=False)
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
            cells = "  ".join(f"k={k}: {r['ratio']:.2f} = {r['floor']:.2f} x {r['left']:.2f}" for k, r in g.loc[[k for k in (10, 20, 50, 100, 400) if k in g.index]].iterrows())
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
        bases = {(d, s): (b, T) for d, s, b, T in (x for _, _, x, _, _ in parts)}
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

    rep.section("5. Keeping the first checkpoints whatever the start: three anchors (ratio to all checkpoints)")
    rep(f"anchors = the first checkpoints (from 1 on) whose validation predictions agree with the final model's on "
        f"{', '.join(f'{a:.0%}' for a in ANCHOR_LEVELS)} of points;")
    rep("+ anchors = the anchors, then diverse picks after the start until there are k checkpoints (the same budget).")
    rep("Cells: mean over seeds [worst seed]. k* = smallest budget within 10% of all checkpoints in every seed.")
    both = pd.concat([sweep[sweep["selection"].isin(list(ANCHORED))][["dataset", "seed", "selection", "k", "ratio"]],
                      anchored[["dataset", "seed", "selection", "k", "ratio"]]])
    ks = [k for k in (5, 10, 20, 50, 100, 400) if k in BUDGETS]
    for d in ds:
        epochs = anchored[(anchored["dataset"] == d)].groupby("seed")["anchor_epochs"].first()
        rep(f"\n{NAMES.get(d, d)}: anchors at epochs " + " / ".join(f"{e}" for e in epochs) + " (per seed)")
        for sel in (DIV0, ANCHORED[DIV0], DIV4, ANCHORED[DIV4]):
            g = both[(both["dataset"] == d) & (both["selection"] == sel)]
            stats = g.groupby("k")["ratio"].agg(["mean", "max"])
            close = [k for k in sorted(stats.index) if stats.loc[k, "max"] <= CLOSE]
            cells = "  ".join(f"k={k}: {stats.loc[k, 'mean']:.2f} [{stats.loc[k, 'max']:.2f}]" if k in stats.index else f"k={k}: -"
                              for k in ks)
            rep(f"  {sel:32s} {cells}   k* {close[0] if close else 'not reached'}")

    rep.section("6. What the floor goes with: test errors that the checkpoints after the start flag")
    rep("floor = SPTD with all checkpoints from the start on / all checkpoints; flagged = share of the final model's test")
    rep("errors with a nonzero score from those checkpoints; zero = share of test points at score 0. Mean [min-max] over seeds.")
    for d in ds:
        for rule in ("R0 10%", "R4 >=70%"):
            g = floor[(floor["dataset"] == d) & (floor["rule"] == rule)]
            cells = [f"{name} {g[c].mean():.3f} [{g[c].min():.3f}-{g[c].max():.3f}]"
                     for c, name in (("ratio", "floor"), ("errors_flagged", "flagged"), ("zero_share", "zero"))]
            rep(f"  {NAMES.get(d, d):13s} {rule:9s} start epoch {g['start_epoch'].mean():5.2f}   " + "   ".join(cells))

    rep.section("7. Do the anchors make the start matter less? Diverse selection from each start, without -> with them")
    rep(f"Starts at whole epochs 0-{MAX_START_EPOCH}; ratio to all checkpoints, mean over seeds. Best and worst = lowest and")
    rep("highest point of that curve, with its start epoch.")
    m = curve.groupby(["dataset", "start_epoch"]).mean(numeric_only=True)
    for d in ds:
        g = m.loc[d]
        rep(f"\n{NAMES.get(d, d)}")
        for k in CURVE_KS:
            a, b = g[f"diverse_k{k}"], g[f"anchored_k{k}"]
            at = "  ".join(f"{e}: {a[e]:.2f} -> {b[e]:.2f}" for e in (0, 10, 25, 60))
            rep(f"  k={k:2d}  best {a.min():.3f} (epoch {a.idxmin()}) -> {b.min():.3f} (epoch {b.idxmin()})   "
                f"worst {a.max():.3f} (epoch {a.idxmax()}) -> {b.max():.3f} (epoch {b.idxmax()})   at epochs {at}")
            worst, best = b.max() / a.max() - 1, b.min() / a.min() - 1
            rep(f"        N7 (c): worst {worst:+.1%} (expected -10% or lower: {'yes' if worst <= -0.10 else 'NO'}), "
                f"best {best:+.1%} (expected +2% or lower: {'yes' if best <= 0.02 else 'NO'})")
    (out / "budget_posthoc.txt").write_text("\n".join(rep.lines) + "\n")
    print(f"\nWrote budget_floor.csv and budget_posthoc.txt in {out}")


if __name__ == "__main__":
    main()
