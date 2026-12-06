"""The numbers behind the verdicts on the expectations (tasks 4.10, 5.2 and 5.3).

Reads the output of run_pipeline.py and deep_analysis.py (run them first) and prints, for each
expectation, the quantities its verdict is based on. One file per phase of the study:
    <out>/check_expectations.txt         Phase 4 (CIFAR-10, CIFAR-100, SVHN): expectations.md,
                                         verdicts in docs/report/results_vs_expectations.md
    <out>/check_expectations_phase5.txt  Phase 5 (FashionMNIST, GTSRB): expectations_phase5.md and
                                         predictions M1-M6 of deep_analysis.md section 8, verdicts in
                                         docs/report/results_vs_expectations_phase5.md
    <out>/check_expectations_cars_food.txt  Task 5.3 (Food-101, Stanford Cars): N1, N5 and N6 of
                                         expectations_cars_food.md, verdicts in
                                         docs/report/results_vs_expectations_cars_food.md (N2-N4, N7 and N8
                                         are in budget_sweep.txt and budget_posthoc.txt)
The verdict criteria are the ones fixed in expectations.md:
  - a start is in range if it is for all 3 seeds;
  - A is better (worse) than B if its test AURC is lower (higher) in every seed, otherwise a tie.

Usage, from the repository root:
    python experiments/analysis/check_expectations.py [--out experiments/analysis/output]
"""
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from deep_analysis import in_every_seed
from sptd_analysis.mechanisms import plateau_check

REPO = Path(__file__).resolve().parents[2]
# Checkpoints per epoch (every 50 batches of 128 over the 90% training split); T = 100 epochs x this.
PER_EPOCH = {"cifar10": 8, "cifar100": 8, "svhn": 11, "fashionmnist": 9, "gtsrb": 6, "food": 11, "cars": 2}
DATASETS = list(PER_EPOCH)  # narrowed to the datasets of the phase being checked, in main()
KS = (3, 5, 10)
WINDOW = "random in 25 epochs after start"
# One file per phase: (file in <out>, its datasets, header).
PHASES = [("check_expectations.txt", ["cifar10", "cifar100", "svhn"], None),
          ("check_expectations_phase5.txt", ["fashionmnist", "gtsrb"],
           "Phase 5: numbers for docs/report/results_vs_expectations_phase5.md (expectations in "
           "docs/report/expectations_phase5.md and deep_analysis.md section 8)\n\n"),
          ("check_expectations_cars_food.txt", ["food", "cars"],
           "Task 5.3: numbers for docs/report/results_vs_expectations_cars_food.md (expectations N1, N5 and N6 in "
           "docs/report/expectations_cars_food.md, committed in 5c8db01 before the runs were trained)\n\n")]
FIVE = ["cifar10", "cifar100", "svhn", "fashionmnist", "gtsrb"]  # Phases 4 and 5
R4, R5 = "R4 >=70%", "R5 >=90% of final"  # the two rules of the report's section 8.8 (N5, N6)


def load(out):
    r = pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""})
    r["lab"] = (r["rule"] + " " + r["setting"]).str.strip()
    s = pd.read_csv(out / "rule_starts.csv")
    s["lab"] = s["rule"] + " " + s["setting"]
    return r, s, pd.read_csv(out / "start_curve.csv")


def sign_verdict(diff):
    """diff = A - B per seed; '+' A better in every seed, '-' worse in every seed, '=' otherwise."""
    return "+" if (diff < 0).all() else "-" if (diff > 0).all() else "="


def rule_starts(s):
    print("== Where each rule starts (epoch, per seed) ==")
    table = s.pivot_table(index="lab", columns=["dataset", "seed"], values="start_epoch", aggfunc="first")
    print(table.reindex(list(dict.fromkeys(s["lab"]))).to_string(float_format="%.0f"))
    spread = s.groupby(["dataset", "lab"])["start_epoch"].agg(lambda x: x.max() - x.min())
    print("\nSpread across seeds (max - min epoch), largest per dataset:")
    for d in DATASETS:
        print(f"  {d}: " + ", ".join(f"{lab} {v:.0f}" for lab, v in spread[d].sort_values(ascending=False).head(4).items()))


def start_curve(sc):
    print("\n== Test AURC (x1000) against the starting epoch, mean over seeds ==")
    epochs = [0, 1, 2, 3, 5, 8, 10, 12, 15, 20, 24, 25, 26, 30, 40, 49, 50, 51, 60]
    for d in DATASETS:
        m = sc[sc["dataset"] == d].groupby(["k", "start_epoch"])["test_aurc"].mean().unstack(0)
        print(f"{d}\n{(m.loc[epochs] * 1000).round(1).T.to_string()}")
        for k in KS:
            x = sc[(sc["dataset"] == d) & (sc["k"] == k)]
            per_seed = [int(x[x["seed"] == s].set_index("start_epoch")["test_aurc"].idxmin()) for s in sorted(x["seed"].unique())]
            print(f"  k={k}: best start epoch {m[k].idxmin()} (per seed {per_seed}); "
                  f"best-worst gap over starts 0-30: {(m[k].loc[:30].max() - m[k].loc[:30].min()) * 1000:.1f}")


def rules_vs_r0(r):
    print("\n== Diverse selection per rule: mean test AURC (x1000), and verdict against R0 10% ==")
    dv = r[r["method"] == "diverse"]
    base = dv[dv["lab"] == "R0 10%"].set_index(["dataset", "k", "seed"])["test_aurc"].sort_index()
    order = list(dict.fromkeys(dv["lab"]))
    for d in DATASETS:
        print(f"{d}\n{'rule':20s}" + "".join(f"{'k=' + str(k):>12s}" for k in KS))
        for lab in order:
            cells = []
            for k in KS:
                g = dv[(dv["dataset"] == d) & (dv["k"] == k) & (dv["lab"] == lab)].set_index("seed")["test_aurc"]
                if len(g) < 3:
                    cells.append(f"{f'{len(g)} seeds':>12s}")
                    continue
                cells.append(f"{g.mean() * 1000:9.1f} {sign_verdict(g - base.loc[(d, k)]):>2s}")
            print(f"{lab:20s}" + "".join(cells))
    ranks = dv.groupby(["dataset", "k", "lab"])["test_aurc"].mean().groupby(["dataset", "k"]).rank()
    print("\nMean rank over datasets and k (lower is better), top 8:")
    print(ranks.groupby("lab").mean().sort_values().head(8).round(1).to_string())


def diversity_controls(r, s):
    print("\n== H3: where diverse selection picks, and diverse against controls after the same start ==")
    dv = r[r["method"] == "diverse"].merge(s[["dataset", "seed", "lab", "start"]], on=["dataset", "seed", "lab"])
    for d in DATASETS:
        per_epoch = PER_EPOCH[d]
        last = 100 * per_epoch - 2
        for k in KS:
            x = dv[(dv["dataset"] == d) & (dv["k"] == k)]
            anchor, window = [], []
            for _, row in x.iterrows():
                if not isinstance(row["checkpoints"], str):  # the rule fired at the last checkpoint: no picks (task 5.3)
                    continue
                idx = [int(i) for i in row["checkpoints"].split()]
                anchor.append(last in idx)
                window.append(all(i < row["start"] + 25 * per_epoch for i in idx if i != last))
            t = r[(r["dataset"] == d) & (r["k"] == k)].pivot_table(index=["lab", "seed"], columns="method", values="test_aurc")
            t = t.dropna(subset=["diverse"])
            n_seeds = t.index.get_level_values("seed").nunique()
            t = t[t.groupby("lab")["diverse"].transform("size") == n_seeds]  # "in all seeds" needs a start in every seed
            wins = {m: int((t["diverse"] < t[m]).groupby("lab").all().sum()) for m in (WINDOW, "random after start", "uniform after start")}
            loses = (t["diverse"] > t[WINDOW]).groupby("lab").all()
            print(f"{d:9s} k={k:2d}: T-2 picked {np.mean(anchor):.0%}, other picks within 25 epochs {np.mean(window):.0%}; "
                  f"of {t.index.get_level_values('lab').nunique()} rules, diverse better in all seeds than: "
                  f"window {wins[WINDOW]}, random after start {wins['random after start']}, "
                  f"uniform after start {wins['uniform after start']}; worse than window: {list(loses[loses].index)}")


def references(r):
    print("\n== Reference rows (x1000, per seed) ==")
    for d in DATASETS:
        get = lambda m: r[(r["dataset"] == d) & (r["method"] == m)].set_index("seed")["test_aurc"] * 1000
        sr, all_ = get("Softmax Response"), get("SPTD, all checkpoints")
        best10 = r[(r["dataset"] == d) & (r["method"] == "diverse") & (r["k"] == 10)].groupby("lab")["test_aurc"].mean().min() * 1000
        r0 = r[(r["dataset"] == d) & (r["method"] == "diverse") & (r["lab"] == "R0 10%") & (r["k"] == 3)].set_index("seed")["test_aurc"] * 1000
        uni = get("uniform, whole run")
        uni3 = r[(r["dataset"] == d) & (r["method"] == "uniform, whole run") & (r["k"] == 3)].set_index("seed")["test_aurc"] * 1000
        print(f"{d:9s} SR {sr.round(1).tolist()}  all checkpoints {all_.round(1).tolist()} "
              f"(all - SR {(all_ - sr).round(2).tolist()})  best diverse k=10 {best10:.1f} "
              f"(ratio to SR {best10 / sr.mean():.2f})  k=3: diverse R0 10% {r0.round(1).tolist()} vs uniform {uni3.round(1).tolist()}")
    chosen = r[r["method"] == "diverse, setting chosen on validation"].groupby(["dataset", "k", "rule"])["test_aurc"].mean()
    per_setting = r[r["method"] == "diverse"].groupby(["dataset", "k", "rule", "lab"])["test_aurc"].mean()
    rows = [(d, v / per_setting.loc[(d, k, rule)].min() - 1) for (d, k, rule), v in chosen.items()
            if len(per_setting.loc[(d, k, rule)]) > 1]
    excess = pd.DataFrame(rows, columns=["dataset", "excess"])
    print("\nS2: setting chosen on validation, excess test AURC over the rule's best setting:")
    for d, g in excess.groupby("dataset"):
        print(f"  {d}: within 10% in {(g['excess'] <= 0.10).mean():.0%} of {len(g)} cases, median {g['excess'].median():.1%}, max {g['excess'].max():.1%}")


def accuracy_and_curves(out):
    """The final model (the last checkpoint) and when its validation curves settle, per seed."""
    print("\n== Accuracy and training curves: the last checkpoint, and the first epoch at which each validation curve settles ==")
    c = pd.read_csv(out / "curves.csv")
    path = out / "deep" / "epochs.csv"
    final = pd.read_csv(path).query("split == 'test' and epoch == 0").set_index(["dataset", "seed"])["final_error"] \
        if path.exists() else None
    for d in DATASETS:
        rows = {}
        for seed, g in c[c["dataset"] == d].groupby("seed"):
            first = lambda mask: round(float(g.loc[mask, "epoch"].min()), 1) if mask.any() else "never"
            val = 100 * g.loc[g["checkpoint"].idxmax(), "val_accuracy"]
            test = 100 * (1 - final.loc[(d, seed)]) if final is not None else np.nan
            rows[seed] = {"test accuracy %": round(test, 2), "validation accuracy %": round(val, 2),
                          "validation - test": round(val - test, 2),
                          "agreement >= 90% from epoch": first(g["agreement_with_final"] >= 0.9),
                          "1-epoch change < 5% from epoch": first(g["change_1_epoch"] < 0.05)}
        print(f"{d}\n{pd.DataFrame(rows).to_string()}")
    if final is None:
        print("(no test accuracy: deep_analysis.py writes it to deep/epochs.csv)")


def window_by_start(r, s):
    """P4 in expectations_phase5.md: diverse against the 25-epoch window control, by where the rule starts."""
    print("\n== Diverse against the window control by mean start epoch (rules that start in every seed): "
          "better / tie / worse in all seeds ==")
    t = r[r["method"].isin(["diverse", WINDOW])].pivot_table(index=["dataset", "k", "lab", "seed"], columns="method",
                                                             values="test_aurc").dropna()
    n_seeds = t.index.get_level_values("seed").nunique()
    t = t[t.groupby(["dataset", "k", "lab"])["diverse"].transform("size") == n_seeds]
    start = s.groupby(["dataset", "lab"])["start_epoch"].mean()
    g = t.groupby(["dataset", "k", "lab"])
    verdict = pd.Series(np.select([g.apply(lambda x: (x["diverse"] < x[WINDOW]).all()),
                                   g.apply(lambda x: (x["diverse"] > x[WINDOW]).all())], ["better", "worse"], "tie"),
                        index=g.size().index)
    for d in DATASETS:
        for k in KS:
            v = verdict.loc[(d, k)]
            early = v.index.map(lambda lab: start[(d, lab)] <= 5)
            cells = [f"start <= 5: {(v[early] == 'better').sum()} / {(v[early] == 'tie').sum()} / {(v[early] == 'worse').sum()}",
                     f"start > 5: {(v[~early] == 'better').sum()} / {(v[~early] == 'tie').sum()} / {(v[~early] == 'worse').sum()}"]
            other = [f"{lab} ({start[(d, lab)]:.1f}, {v[lab]})" for lab in v.index if v[lab] != "better"]
            print(f"{d:12s} k={k:2d}: {'; '.join(cells)}; not better: {', '.join(other) or 'none'}")


def rank_and_starts(r, s):
    """Expectations of Phase 5 sections 4 and 5 that the tables above leave implicit."""
    print("\n== Rules that use only predictions (R1-R4): latest start, and largest spread across seeds of R1, R2, R4 ==")
    for d in DATASETS:
        x = s[(s["dataset"] == d) & s["rule"].isin(["R1", "R2", "R3", "R4"])]
        never = sorted(set(x.loc[x["start_epoch"].isna(), "lab"]))
        late = x.loc[x["start_epoch"].idxmax()]
        spread = x[x["rule"] != "R3"].groupby("lab")["start_epoch"].agg(lambda v: v.max() - v.min())
        print(f"{d:12s} latest start {late['start_epoch']:.2f} ({late['lab']}, seed {late['seed']}); never: {never or 'none'}; "
              f"largest spread {spread.max():.2f} ({', '.join(spread[spread == spread.max()].index)})")
    print("\n== Mean rank over datasets and k (lower is better): every rule, with its mean start epoch per dataset ==")
    dv = r[r["method"] == "diverse"]
    ranks = dv.groupby(["dataset", "k", "lab"])["test_aurc"].mean().groupby(["dataset", "k"]).rank().groupby("lab").mean().sort_values()
    start = s.pivot_table(index="lab", columns="dataset", values="start_epoch", aggfunc="mean")
    table = pd.DataFrame({"mean rank": ranks.round(1), "position": range(1, len(ranks) + 1)}).join(start.round(1))
    print(table.to_string())


def deep_predictions(out):
    """Predictions M1-M6 in docs/report/deep_analysis.md section 8, from the tables deep_analysis.py writes."""
    deep = out / "deep"
    ep = pd.read_csv(deep / "epochs.csv")
    te = ep[(ep["split"] == "test") & ep["dataset"].isin(DATASETS)]
    print("\n== M1: SPTD on one epoch's checkpoints, test AURC x1000, mean over the last 15 epochs of phase 1 (10-24) "
          "and phase 2 (35-49), per seed ==")
    for d in DATASETS:
        m = te[(te["dataset"] == d) & (te["epoch"] % 25 >= 10)].groupby(["seed", "phase"])["aurc_one_epoch"].mean().unstack() * 1000
        print(f"{d:12s} phase 1 {m[0].round(1).tolist()}  phase 2 {m[1].round(1).tolist()}  ratio {(m[1] / m[0]).round(2).tolist()}; "
              f"phase 2 higher in every seed: {bool((m[1] > m[0]).all())}")
    print("\n== M2: onset of the useful region on test (first epoch where J reaches 90% of its phase-1 maximum), per seed ==")
    on = pd.read_csv(deep / "onset.csv").query("split == 'test'")
    for d in DATASETS:
        g = on[on["dataset"] == d].sort_values("seed")
        print(f"{d:12s} onset {g['onset_epoch'].tolist()}, peak {g['peak_epoch'].tolist()}; at epoch 3 or earlier in every seed: "
              f"{bool((g['onset_epoch'] <= 3).all())}")
    print("\n== M3: Spearman correlation across starts 0-60 between diverse selection's test AURC and its picks' J, per seed ==")
    picks = pd.read_csv(deep / "picks.csv")
    for d in DATASETS:
        for k in KS:
            g = picks[(picks["dataset"] == d) & (picks["k"] == k)]
            rho = np.array([x["test_aurc"].corr(x["picks_J"], method="spearman") for _, x in g.groupby("seed")])
            print(f"{d:12s} k={k:2d}: {rho.round(2).tolist()}; -0.8 or lower in every seed: {bool((rho <= -0.8).all())}")
    print("\n== M4: does the phase-1 plateau of a rule's quantity tell whether R1, R2, R4, R5 start in phase 1? (run x setting cases) ==")
    check = plateau_check(pd.read_csv(deep / "plateaus.csv"), pd.read_csv(deep / "starts.csv"))
    for d in DATASETS:
        g = check[check["dataset"] == d]
        print(f"{d:12s} {int(g['agree'].sum())} of {len(g)} agree ({g['agree'].mean():.0%})")
        if not g["agree"].all():
            print(g[~g["agree"]].to_string(index=False))
    print("\n== M5: share of the picks other than T-2 in a later learning-rate phase than the start, k = 3 "
          "(mean over the rules that start in every seed, and seeds) ==")
    ctl = in_every_seed(pd.read_csv(deep / "controls.csv"))
    for d in DATASETS:
        x = ctl[(ctl["dataset"] == d) & (ctl["k"] == 3)].groupby("method")["crossed"].mean()
        print(f"{d:12s} diverse {x['diverse']:.1%}, random in 25 epochs {x['random in 25 epochs']:.1%}; "
              f"diverse under 10% and below the control: {bool(x['diverse'] < 0.10 and x['diverse'] < x['random in 25 epochs'])}")
    print("\n== M6: rules better than R0 10% beyond test noise (95% bootstrap interval below 0) in every seed "
          "(rules that start in every seed) ==")
    rb = in_every_seed(pd.read_csv(deep / "rule_bootstrap.csv"))
    for d in DATASETS:
        g = rb[rb["dataset"] == d].groupby(["k", "rule", "setting"])
        better = g["hi"].apply(lambda v: (v < 0).all())
        worse = g["lo"].apply(lambda v: (v > 0).all())
        print(f"{d:12s} " + "; ".join(f"k={k}: better {int(better.loc[k].sum())}, worse {int(worse.loc[k].sum())} of {len(better.loc[k])}"
                                     for k in KS)
              + (f"; better: {[f'k={k} {a} {b}' for (k, a, b) in better[better].index]}" if better.any() else ""))


def rule_regret(r, sc):
    """Exploratory, not an expectation: how far diverse selection after each rule lands above the lowest point of its
    dataset's AURC-vs-start curve, in % of that point (means over seeds; rules that start in every seed). Rows (k, rule),
    one column per dataset."""
    dv = r[r["method"] == "diverse"]
    dv = dv[dv.groupby(["dataset", "k", "lab"])["seed"].transform("nunique") == dv.groupby("dataset")["seed"].transform("nunique")]
    mean = dv.groupby(["dataset", "k", "lab"])["test_aurc"].mean()
    best = sc.groupby(["dataset", "k", "start_epoch"])["test_aurc"].mean().groupby(["dataset", "k"]).min()
    excess = 100 * (mean / best.reindex(mean.index.droplevel("lab")).to_numpy() - 1)
    out = excess.unstack("dataset")
    return out[[d for d in PER_EPOCH if d in out.columns] + sorted(set(out.columns) - set(PER_EPOCH))]


def print_rule_regret(r, sc):
    print("\n== Exploratory, not an expectation: diverse selection after each rule, % above the lowest point of the "
          "AURC-vs-start curve, every dataset in the output (mean over seeds). 'worst' is the largest over the datasets "
          "where the rule starts in every seed ('datasets') ==")
    x = rule_regret(r, sc)
    for k in KS:
        t = x.loc[k]
        t = t.assign(worst=t.max(axis=1), datasets=t.notna().sum(axis=1)).sort_values(["datasets", "worst"], ascending=[False, True])
        print(f"k={k}\n{t.round(1).to_string()}")


def cars_food(r, s, sc):
    """N5 and N6 in docs/report/expectations_cars_food.md: where R4 >=70% and R5 >=90% of final start, and how far diverse
    selection after them lands above the lowest point of the AURC-vs-start curve, as in the report's Table 17."""
    print("\n== N5, N6: where R4 >=70% and R5 >=90% of final start (epoch, per seed) ==")
    for d in DATASETS:
        for lab in (R4, R5):
            e = s[(s["dataset"] == d) & (s["lab"] == lab)].sort_values("seed")["start"] / PER_EPOCH[d]  # in epochs, as in the report
            print(f"{d:5s} {lab:18s} {' / '.join('never' if pd.isna(v) else f'{v:.2f}' for v in e)};  "
                  f"epoch 25 or later in every seed: {bool((e >= 25).all())};  epoch 50 or later in every seed: {bool((e >= 50).all())}")
    print("\n== N6: diverse selection after each rule, % above the lowest point of the AURC-vs-start curve (whole-epoch starts "
          "0-60, means over seeds; Table 17's distances) ==")
    x = rule_regret(r, sc)
    for d in DATASETS:
        for lab in (R5, R4):
            cells = []
            for k in KS:
                v = x[d].get((k, lab), np.nan) if d in x.columns else np.nan
                cells.append(f"k={k}: " + ("doesn't start in every seed" if pd.isna(v) else
                                           f"{v:.1f}% ({'within' if v <= 25 else 'more than'} 25%)"))
            print(f"{d:5s} {lab:18s} " + ";  ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    out = Path(parser.parse_args().out)
    pd.set_option("display.width", 250)
    r_all, s_all, sc_all = load(out)
    for name, keep, header in PHASES:
        keep = set(keep)
        r, s, sc = (df[df["dataset"].isin(keep)] for df in (r_all, s_all, sc_all))  # mean ranks included
        if r.empty:
            continue
        DATASETS[:] = [d for d in PER_EPOCH if d in keep]
        text = io.StringIO()
        with redirect_stdout(text):
            if header:
                print(header, end="")
            rule_starts(s)
            start_curve(sc)
            rules_vs_r0(r)
            diversity_controls(r, s)
            references(r)
            if name == "check_expectations_phase5.txt":  # the checks Phase 5 adds
                accuracy_and_curves(out)
                window_by_start(r, s)
                rank_and_starts(r, s)
                deep_predictions(out)
                print_rule_regret(*(df[df["dataset"].isin(FIVE)] for df in (r_all, sc_all)))
            elif name == "check_expectations_cars_food.txt":  # N1 (accuracy), N5 and N6
                accuracy_and_curves(out)
                cars_food(r, s, sc)
                print_rule_regret(r_all, sc_all)
        print(text.getvalue(), end="")
        (out / name).write_text(text.getvalue())
        print(f"\n(saved in {out / name})\n")


if __name__ == "__main__":
    main()
