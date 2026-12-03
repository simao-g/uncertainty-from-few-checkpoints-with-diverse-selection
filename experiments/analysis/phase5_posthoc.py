"""Checks added after seeing the Phase 5 results (FashionMNIST, GTSRB), to test the explanations in section 7
of docs/report/results_vs_expectations_phase5.md, where they are marked "post hoc". They use labels and test
data to explain results; they select nothing.

Needs the run folders in sptd_code/results/ and the tables of run_pipeline.py and deep_analysis.py.
Prints the checks and saves them to <out>/phase5_posthoc.txt.

Usage, from the repository root:
    python experiments/analysis/phase5_posthoc.py [--results sptd_code/results] [--out experiments/analysis/output]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sptd_analysis.data import find_runs, load_run
from sptd_analysis.metrics import exact_aurc
from sptd_analysis.selection import Scorer, softmax_response

REPO = Path(__file__).resolve().parents[2]
DATASETS = ("fashionmnist", "gtsrb")
FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
UPPER = [0, 2, 4, 6]  # T-shirt/top, pullover, coat, shirt: the classes FashionMNIST models confuse most


def m3_by_range(rep, picks):
    """Section 7.1: where M3 fails on GTSRB. The correlation between diverse selection's AURC and its picks' J,
    over the starts where the AURC-vs-start curve moves (0-10) and where it is flat (11-60)."""
    rep("== GTSRB, M3 split: Spearman(test AURC, picks' J) over starts 0-10 and 11-60, and how much each varies over 11-60 ==")
    rho = lambda x: x["test_aurc"].corr(x["picks_J"], method="spearman")
    for (k, seed), g in picks[picks["dataset"] == "gtsrb"].groupby(["k", "seed"]):
        early, late = g[g["start_epoch"] <= 10], g[g["start_epoch"] > 10]
        rep(f"  k={k:2d} seed {seed}: rho over 0-10 {rho(early):+.2f}, over 11-60 {rho(late):+.2f}; over 11-60 the AURC x1000 spans "
            f"{late['test_aurc'].min() * 1000:.1f}-{late['test_aurc'].max() * 1000:.1f} and J {late['picks_J'].min():.1%}-"
            f"{late['picks_J'].max():.1%}; over 0-10 the AURC spans {early['test_aurc'].min() * 1000:.1f}-{early['test_aurc'].max() * 1000:.1f}")


def early_checkpoints(rep, curves, results):
    """Section 7.1: how accurate the first checkpoints are, and what diverse selection picks after R0 0% and R4 >= 70%."""
    rep("\n== Validation accuracy (%) at the end of some epochs, and the first epoch with at least 99% (GTSRB's validation leaks) ==")
    for d in DATASETS:
        for seed, g in curves[curves["dataset"] == d].groupby("seed"):
            g = g.set_index("checkpoint")
            per = int(round(1 / (g["epoch"].iloc[1] - g["epoch"].iloc[0])))
            at = ", ".join(f"epoch {e} {100 * g.loc[(e + 1) * per - 1, 'val_accuracy']:.1f}" for e in (0, 1, 2, 3, 5, 8, 24))
            first = g.loc[g["val_accuracy"] >= 0.99, "epoch"]
            rep(f"  {d:12s} seed {seed}: {at}; 99% from epoch {first.min():.1f}" if len(first) else f"  {d:12s} seed {seed}: {at}; never 99%")
    rep("\n== The checkpoints of epoch 0: validation accuracy (%), mean over seeds; and diverse selection's picks at k = 3 "
        "after R0 0% and R4 >= 70% (checkpoint: its validation accuracy, per seed) ==")
    for d in DATASETS:
        c = curves[curves["dataset"] == d]
        per = int((c["epoch"] < 1).sum() / c["seed"].nunique())
        acc = c[c["checkpoint"] < per].groupby("checkpoint")["val_accuracy"].mean() * 100
        rep(f"  {d:12s} epoch 0: {acc.round(1).tolist()}")
        for rule, setting in (("R0", "0%"), ("R4", ">=70%")):
            x = results[(results["dataset"] == d) & (results["method"] == "diverse") & (results["k"] == 3)
                        & (results["rule"] == rule) & (results["setting"] == setting)]
            cells = []
            for _, row in x.sort_values("seed").iterrows():
                v = c[c["seed"] == row["seed"]].set_index("checkpoint")["val_accuracy"]
                cells.append(" ".join(f"{i}: {100 * v[int(i)]:.0f}" for i in row["checkpoints"].split()))
            rep(f"    {rule} {setting:6s} picks: " + " | ".join(cells) + f"; test AURC x1000 {x['test_aurc'].mean() * 1000:.1f}")


def what_changes(rep, run):
    """Section 7.4: which FashionMNIST validation points change prediction over one epoch at the end of phase 1."""
    per = run.per_epoch
    t = np.arange(20 * per, 25 * per)
    pv = run.preds_val
    changed = pv[:, t] != pv[:, t - per]
    i, j = np.nonzero(changed)
    true, old, new = run.true_val[i], pv[i, t[j] - per], pv[i, t[j]]
    share = pd.Series(true).value_counts(normalize=True).reindex(range(10)).fillna(0) * 100
    top = ", ".join(f"{FASHION[c]} {share[c]:.0f}%" for c in share.sort_values(ascending=False).index[:6])
    rep(f"  seed {run.seed}: {changed.mean():.1%} of (point, checkpoint) pairs change; changes by true class: {top}; "
        f"true class a T-shirt, pullover, coat or shirt in {np.isin(true, UPPER).mean():.0%} of the changes "
        f"({np.isin(run.true_val, UPPER).mean():.0%} of the points); old and new prediction both among them in "
        f"{(np.isin(old, UPPER) & np.isin(new, UPPER)).mean():.0%}")


def weighting(run):
    """Section 7.5: SPTD with all checkpoints with the paper's weights (t/(T-1))^3, with equal weights, and with equal
    weights on epochs 0-4 only; SR for comparison. Test AURC x1000."""
    final, per = run.preds_te[:, -1], run.per_epoch
    every = np.arange(run.T_te - 1)
    aurc = lambda idx, k: 1000 * exact_aurc(run.true_te, final, Scorer(run.preds_te, weight_k=k)(idx))
    pred, unc = softmax_response(run.softmax_te)
    w = Scorer(run.preds_te).weights
    return dict(dataset=run.dataset, seed=run.seed, sptd_all_paper_weights=aurc(every, 3), sptd_all_equal_weights=aurc(every, 0),
                sptd_epochs_0_4_equal_weights=aurc(np.arange(5 * per), 0), sr=1000 * exact_aurc(run.true_te, pred, unc),
                paper_weight_share_of_epochs_0_4_pct=100 * w[: 5 * per].sum() / w[:-1].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"))
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    args = parser.parse_args()
    out = Path(args.out)
    pd.set_option("display.width", 250)
    lines = []

    def rep(text=""):
        print(text)
        lines.append(str(text))

    rep("Post hoc checks for docs/report/results_vs_expectations_phase5.md, section 7\n")
    m3_by_range(rep, pd.read_csv(out / "deep" / "picks.csv"))
    early_checkpoints(rep, pd.read_csv(out / "curves.csv"), pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""}))
    rep("\n== FashionMNIST: validation points whose prediction changes over one epoch, at the checkpoints of epochs 20-24 ==")
    rows = []
    for path in find_runs(args.results):
        run = load_run(path)
        if run.dataset not in DATASETS:
            continue
        if run.dataset == "fashionmnist":
            what_changes(rep, run)
        rows.append(weighting(run))
    rep("\n== SPTD with all checkpoints: the paper's weights against equal weights, and SR (test AURC x1000) ==")
    table = pd.DataFrame(rows).sort_values(["dataset", "seed"])
    rep(table.round({c: 2 for c in table.columns if c != "paper_weight_share_of_epochs_0_4_pct"})
        .round({"paper_weight_share_of_epochs_0_4_pct": 5}).to_string(index=False))
    (out / "phase5_posthoc.txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved in {out / 'phase5_posthoc.txt'}")


if __name__ == "__main__":
    main()
