"""The tables of docs/report/report.md that cover every dataset at once.

Most numbers in the report are quoted from the outputs it cites (check_expectations*.txt,
deep_analysis*.txt, phase5_posthoc.txt). This script gathers the cross-dataset tables from the
same pipeline outputs, so they can be checked in one place, and adds two checks on the run folders:
how many test points tie when SPTD uses three checkpoints, and what the first checkpoint is worth.

Needs the tables of run_pipeline.py and deep_analysis.py; the two checks also need the run folders
in sptd_code/results/ (skipped with a note if there are none). Prints the tables and saves them to
<out>/report_tables.txt.

Usage, from the repository root:
    python experiments/analysis/report_tables.py [--results sptd_code/results] [--out experiments/analysis/output]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deep_analysis import in_every_seed
from sptd_analysis.data import find_runs, load_run
from sptd_analysis.selection import Scorer, last_epochs, uniform_in

REPO = Path(__file__).resolve().parents[2]
NAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN", "fashionmnist": "FashionMNIST", "gtsrb": "GTSRB",
        "food": "Food-101", "cars": "Stanford Cars"}
KS = (3, 5, 10)
WINDOW = "random in 25 epochs after start"
EPOCHS = [0, 1, 2, 3, 5, 10, 24, 26, 49, 51, 99]


def ordered(names):
    return [d for d in NAME if d in set(names)] + sorted(set(names) - set(NAME))


def label(df):
    return df.assign(lab=(df["rule"] + " " + df["setting"]).str.strip())


def accuracy(rep, te, D):
    rep("== Test accuracy of the final model (%), per seed ==")
    acc = 100 * (1 - te.groupby(["dataset", "seed"])["final_error"].first()).unstack()
    rep(acc.loc[D].assign(mean=acc.mean(axis=1)).rename(index=NAME).round(2).to_string())


def whole_run(rep, r, curve, D):
    rep("\n== SPTD with k checkpoints chosen in different ways, against all checkpoints and SR (test AURC x1000, mean over seeds) ==")
    rep("'evenly spaced' always includes checkpoint 0, whose SPTD weight is 0, so it uses k - 1 checkpoints in effect.")
    rows = {}
    for d in D:
        x = r[r["dataset"] == d]
        get = lambda method, k=None, lab=None: 1000 * x[(x["method"] == method) & ((x["k"] == k) if k else True)
                                                     & ((x["lab"] == lab) if lab else True)]["test_aurc"].mean()
        row = {}
        for k in KS:
            c = curve[(curve["dataset"] == d) & (curve["k"] == k)]
            best = c.loc[c["test_mean"].idxmin()]
            row.update({(k, "last k epochs"): get("last k epochs", k), (k, "evenly spaced, whole run"): get("uniform, whole run", k),
                        (k, "random, whole run"): get("random, whole run", k), (k, "diverse after R0 10%"): get("diverse", k, "R0 10%"),
                        (k, "diverse, best start"): 1000 * best["test_mean"], (k, "best start epoch"): best["start_epoch"]})
        row.update({("all", "SPTD, all checkpoints"): get("SPTD, all checkpoints"), ("all", "Softmax Response"): get("Softmax Response")})
        rows[NAME[d]] = row
    rep(pd.DataFrame(rows).round(1).to_string())
    rep("\nDiverse after R0 10% against random picks over the whole run, per seed (x1000); '+' lower in every seed:")
    for k in KS:
        for d in D:
            x = r[(r["dataset"] == d) & (r["k"] == k)]
            dv = 1000 * x[(x["method"] == "diverse") & (x["lab"] == "R0 10%")].set_index("seed")["test_aurc"]
            rw = 1000 * x[x["method"] == "random, whole run"].set_index("seed")["test_aurc"]
            mark = "+" if (dv < rw).all() else "-" if (dv > rw).all() else "="
            rep(f"  k={k:2d} {NAME[d]:12s} diverse {dv.round(1).tolist()}  random {rw.round(1).tolist()}  {mark}")


def starts_and_verdicts(rep, r, st, rb, D):
    rep("\n== Each rule: mean start epoch over seeds, then diverse selection's test AURC (x1000) and its verdict against R0 10% ==")
    rep("'++' ('--'): better (worse) beyond test noise in every seed (95% paired bootstrap interval excludes 0); '+' ('-'):\n"
        "lower (higher) in every seed by sign only; '=': otherwise. Verdicts only for rules that start in every seed.")
    rb = label(in_every_seed(rb))
    g = rb.groupby(["dataset", "k", "lab"])
    v = pd.DataFrame({"better": g["diff"].apply(lambda s: (s < 0).all()), "better beyond noise": g["hi"].apply(lambda s: (s < 0).all()),
                      "worse": g["diff"].apply(lambda s: (s > 0).all()), "worse beyond noise": g["lo"].apply(lambda s: (s > 0).all())})
    mark = pd.Series(np.select([v["better beyond noise"], v["worse beyond noise"], v["better"], v["worse"]], ["++", "--", "+", "-"], "="),
                     index=v.index)
    aurc = 1000 * r[r["method"] == "diverse"].groupby(["dataset", "k", "lab"])["test_aurc"].mean()
    st = label(st)
    labs = list(dict.fromkeys(st["lab"]))
    start = st.set_index(["dataset", "lab"])

    def where(d, lab):
        s = start.loc[(d, lab)]
        if s["never"] == s["seeds"]:
            return "never"
        return f"{s['epoch_mean']:.1f}" + (f" ({int(s['never'])} of {int(s['seeds'])} never)" if s["never"] else "")

    for k in KS:
        cell = lambda d, lab: ("never" if (d, k, lab) not in aurc else f"{where(d, lab)} -> {aurc[(d, k, lab)]:.1f} "
                               + ("ref" if lab == "R0 10%" else mark.get((d, k, lab), "(not in every seed)")))
        table = pd.DataFrame({NAME[d]: [cell(d, lab) for lab in labs] for d in D}, index=labs)
        rep(f"\nk = {k}\n{table.to_string()}")
    counts = v.groupby(["dataset", "k"]).sum().astype(int)
    counts.insert(0, "rules compared", v.groupby(["dataset", "k"]).size())
    rep("\nCounts against R0 10% (rules that start in every seed, R0 10% itself left out):")
    rep(counts.loc[D].rename(index=NAME).to_string())


def separation(rep, te, onset, D):
    rep("\n== How well each epoch's checkpoints separate the final model's errors: J = TPR - FPR (%), and SPTD on that epoch's "
        "checkpoints only (test AURC x1000); test, mean over the epoch's checkpoints and over seeds ==")
    m = te.groupby(["dataset", "epoch"]).mean(numeric_only=True)
    rep("J (%)\n" + pd.DataFrame({NAME[d]: 100 * m.loc[d].loc[EPOCHS, "J"] for d in D}).T.round(1).to_string())
    rep("SPTD on one epoch, AURC x1000\n" + pd.DataFrame({NAME[d]: 1000 * m.loc[d].loc[EPOCHS, "aurc_one_epoch"] for d in D}).T.round(1).to_string())
    rep("Final model's test error (%), mean over seeds; a random ranking has AURC x1000 = 10 x this: "
        + ", ".join(f"{NAME[d]} {100 * te[te['dataset'] == d].groupby('seed')['final_error'].first().mean():.1f}" for d in D))
    o = onset[onset["split"] == "test"].sort_values("seed")
    rep("Onset of J (first epoch at 90% of its maximum over the first phase), per seed: "
        + "; ".join(f"{NAME[d]} {o[o['dataset'] == d]['onset_epoch'].tolist()}" for d in D))
    late = te[te["epoch"] % 25 >= 10].groupby(["dataset", "phase"])["aurc_one_epoch"].mean().unstack() * 1000
    late = late.loc[D].rename(columns=lambda p: f"phase {p + 1}")
    late["phase 2 / phase 1"] = late["phase 2"] / late["phase 1"]
    rep("SPTD on one epoch, mean over the last 15 epochs of each learning-rate phase (x1000), and phase 2 / phase 1:")
    rep(late.rename(index=NAME).round(2).to_string())


def controls(rep, r, D):
    rep("\n== Diverse selection against random or evenly spaced picks after the same start: number of rules for which diverse is "
        "lower in every seed (rules that start in every seed) ==")
    rows = []
    for d in D:
        for k in KS:
            t = r[(r["dataset"] == d) & (r["k"] == k)].pivot_table(index=["lab", "seed"], columns="method", values="test_aurc")
            t = t.dropna(subset=["diverse"])
            t = t[t.groupby("lab")["diverse"].transform("size") == t.index.get_level_values("seed").nunique()]
            wins = lambda m: int((t["diverse"] < t[m]).groupby("lab").all().sum())
            rows.append({"dataset": NAME[d], "k": k, "rules": t.index.get_level_values("lab").nunique(),
                         "random in 25 epochs": wins(WINDOW), "random after start": wins("random after start"),
                         "evenly spaced after start": wins("uniform after start"),
                         "loses to random in 25 epochs": int((t["diverse"] > t[WINDOW]).groupby("lab").all().sum()),
                         "mean gap to random in 25 epochs (x1000)": round(1000 * (t[WINDOW] - t["diverse"]).mean(), 2)})
    rep(pd.DataFrame(rows).to_string(index=False))


def sptd_vs_sr(rep, sr, D):
    rep("\n== SPTD with all checkpoints against Softmax Response (test AURC x1000 per seed; difference with its 95% paired bootstrap interval) ==")
    for d in D:
        x = sr[sr["dataset"] == d].sort_values("seed")
        rep(f"  {NAME[d]:12s} SPTD {(1000 * x['aurc_sptd_all']).round(1).tolist()}  SR {(1000 * x['aurc_sr']).round(1).tolist()}  "
            + ", ".join(f"{1000 * a:+.2f} [{1000 * b:.2f}, {1000 * c:.2f}]" for a, b, c in zip(x["diff"], x["lo"], x["hi"]))
            + f"  AUROC {x['auroc_sptd_all'].round(3).tolist()} / {x['auroc_sr'].round(3).tolist()}")


def checkpoint_zero_share(rep, r, curve_runs):
    rep("\n== Selections that include checkpoint 0 (SPTD weight 0), share of (run, k) rows ==")
    has0 = lambda col: col.astype(str).str.split().apply(lambda c: "0" in c)
    x = r[r["checkpoints"].notna() & (r["checkpoints"].astype(str) != "")]
    share = x.assign(has0=has0(x["checkpoints"]), what=x["method"] + ", " + x["lab"]).groupby("what")["has0"].mean()
    rep(share[share > 0].map("{:.0%}".format).to_string())
    c = curve_runs.assign(has0=has0(curve_runs["checkpoints"]))
    rep("AURC-vs-start curve, start epoch 0: " + f"{c[c['start_epoch'] == 0]['has0'].mean():.0%}; other starts: "
        + f"{c[c['start_epoch'] > 0]['has0'].mean():.0%}")


def run_checks(rep, results_dir, r, D):
    """The two checks that need the run folders: score ties with three checkpoints, and checkpoint 0."""
    runs = [p for p in find_runs(results_dir)]
    if not runs:
        rep(f"\n(No run folders in {results_dir}: ties and checkpoint-0 checks skipped.)")
        return
    ties, zero = [], []
    for path in runs:
        run = load_run(path)
        if run.dataset not in D:
            continue
        final = run.preds_te[:, -1]
        wrong = final != run.true_te
        scorer = Scorer(run.preds_te)
        x = r[(r["dataset"] == run.dataset) & (r["seed"] == run.seed) & (r["k"] == 3)]
        diverse = [int(i) for i in x[(x["method"] == "diverse") & (x["lab"] == "R0 10%")]["checkpoints"].iloc[0].split()]
        for name, idx in [("last 3 epochs", last_epochs(run.T_te, run.per_epoch, 3)),
                          ("evenly spaced, whole run", uniform_in(0, run.T_te - 2, 3)),
                          ("diverse after R0 10%", list(run.to_test(diverse))), ("all checkpoints", list(range(run.T_te)))]:
            score = scorer(idx)
            tied = score == 0
            ties.append(dict(dataset=NAME[run.dataset], selection=name, **{
                "points with score 0 (%)": 100 * tied.mean(),
                "their error rate (%)": 100 * wrong[tied].mean() if tied.any() else np.nan,
                "distinct scores": len(np.unique(score))}))
        a0 = run.preds_te[:, 0] != final
        zero.append(dict(dataset=NAME[run.dataset], **{"test accuracy (%)": 100 * (run.preds_te[:, 0] == run.true_te).mean(),
                                                       "J (%)": 100 * (a0[wrong].mean() - a0[~wrong].mean()),
                                                       "disagrees with the final model (%)": 100 * a0.mean()}))
    rep("\n== Ties: test points that SPTD gives a score of 0 with three checkpoints (k = 3), mean over seeds ==")
    rank = {NAME[d]: i for i, d in enumerate(D)}
    t = pd.DataFrame(ties).sort_values("dataset", key=lambda c: c.map(rank), kind="stable")
    t = t.groupby(["selection", "dataset"], sort=False).mean().round(1)
    rep(t.to_string())
    rep("\n== Checkpoint 0 (after one SGD step), test, mean over seeds ==")
    rep(pd.DataFrame(zero).sort_values("dataset", key=lambda c: c.map(rank), kind="stable").groupby("dataset", sort=False).mean().round(1).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"))
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    args = parser.parse_args()
    out = Path(args.out)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    lines = []

    def rep(text=""):
        print(text)
        lines.append(str(text))

    r = label(pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""}))
    ep = pd.read_csv(out / "deep" / "epochs.csv")
    te = ep[ep["split"] == "test"]
    D = ordered(r["dataset"].unique())
    rep(f"Tables for docs/report/report.md: {len(r.groupby(['dataset', 'seed']))} runs ({', '.join(NAME.get(d, d) for d in D)})\n")
    accuracy(rep, te, D)
    whole_run(rep, r, pd.read_csv(out / "start_curve_summary.csv"), D)
    starts_and_verdicts(rep, r, pd.read_csv(out / "starts_summary.csv").fillna({"setting": ""}),
                        pd.read_csv(out / "deep" / "rule_bootstrap.csv").fillna({"setting": ""}), D)
    separation(rep, te, pd.read_csv(out / "deep" / "onset.csv"), D)
    controls(rep, r, D)
    sptd_vs_sr(rep, pd.read_csv(out / "deep" / "sptd_vs_sr.csv"), D)
    checkpoint_zero_share(rep, r, pd.read_csv(out / "start_curve.csv"))
    run_checks(rep, args.results, r, D)
    (out / "report_tables.txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved in {out / 'report_tables.txt'}")


if __name__ == "__main__":
    main()
