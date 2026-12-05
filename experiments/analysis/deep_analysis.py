"""Deep analysis (task 4.11): why the rules and the selection methods worked or failed.

Runs the diagnostics in sptd_analysis/mechanisms.py on every finished run, writes their tables to
<out>/deep/ and prints one report per phase of the study:
    <out>/deep_analysis.txt         Phase 4 (CIFAR-10, CIFAR-100, SVHN): the numbers docs/report/deep_analysis.md is based on
    <out>/deep_analysis_phase5.txt  Phase 5 (FashionMNIST, GTSRB), the same diagnostics, for
                                    docs/report/results_vs_expectations_phase5.md
    <out>/deep_analysis_cars_food.txt  Task 5.3 (Food-101, Stanford Cars), the same diagnostics, for
                                    docs/report/results_vs_expectations_cars_food.md
The diagnostics use labels to explain results; they select nothing.

Usage, from the repository root:
    python experiments/analysis/deep_analysis.py [--results sptd_code/results] [--out experiments/analysis/output]
    python experiments/analysis/deep_analysis.py --report-only     # reprint the report from saved tables

Tables written to <out>/deep/:
    epochs.csv          per run, split and epoch: separation (TPR, FPR, J), change decomposition,
                        within-epoch fluctuation, AURC of SPTD using only that epoch's checkpoints
    onset.csv           per run: first epoch where J reaches 90% of its first-phase maximum
    picks.csv           per run, k and start epoch: diverse selection's AURC and its picks' separation
    plateaus.csv        per run and learning-rate phase: each rule's quantity at the end of the phase
    starts.csv          where each rule starts (same as rule_starts.csv from run_pipeline.py)
    controls.csv        diverse selection against random and evenly spaced picks to the next drop
    rule_bootstrap.csv  each rule against R0 10%, with paired bootstrap intervals (task 4.8)
    sptd_vs_sr.csv      SPTD with all checkpoints against Softmax Response, with bootstrap intervals
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from sptd_analysis.data import find_runs, load_run
from sptd_analysis.mechanisms import (epoch_table, phase_plateaus, picks_table, plateau_check, rule_bootstrap,
                                      selection_controls, sptd_vs_sr, starts_after_drops,
                                      useful_region_onset)
from sptd_analysis.pipeline import rule_starts

REPO = Path(__file__).resolve().parents[2]
ORDER = ["cifar10", "cifar100", "svhn", "fashionmnist", "gtsrb", "food", "cars"]
SHOW_EPOCHS = [1, 2, 3, 5, 8, 10, 15, 20, 24, 25, 26, 30, 49, 50, 51, 74, 75, 76, 99]
CONTROLS = ["random in 25 epochs", "random to next drop", "evenly spaced to next drop"]
# One report per phase: (file in <out>, its datasets, the document it is for).
REPORTS = [("deep_analysis.txt", ["cifar10", "cifar100", "svhn"], "docs/report/deep_analysis.md"),
           ("deep_analysis_phase5.txt", ["fashionmnist", "gtsrb"], "docs/report/results_vs_expectations_phase5.md"),
           ("deep_analysis_cars_food.txt", ["food", "cars"], "docs/report/results_vs_expectations_cars_food.md")]


def analyze(args):
    path, n_draws, n_boot = args
    t = time.time()
    run = load_run(path)
    starts = rule_starts(run)
    out = dict(
        epochs=pd.concat([epoch_table(run, "test"), epoch_table(run, "val")]),
        picks=picks_table(run),
        plateaus=phase_plateaus(run),
        starts=starts,
        controls=selection_controls(run, starts, n_draws=n_draws),
        rule_bootstrap=rule_bootstrap(run, starts, n_boot=n_boot),
        sptd_vs_sr=pd.DataFrame([sptd_vs_sr(run, n_boot=n_boot)]),
    )
    print(f"  {run.name}: {time.time() - t:.0f}s", flush=True)
    return out


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(str(text))

    def section(self, title):
        self(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def datasets(df):
    return [d for d in ORDER if d in set(df["dataset"])] + sorted(set(df["dataset"]) - set(ORDER))


def pct(x, digits=1):
    return (x * 100).round(digits)


def in_every_seed(df):
    """Keep the rules that start in every seed of their dataset: a verdict "in every seed" needs all
    of them (on CIFAR-100, R1 m=2 < 5% starts in one seed only)."""
    n = df.groupby("dataset")["seed"].transform("nunique")
    return df[df.groupby(["dataset", "rule", "setting"])["seed"].transform("nunique") == n]


def q1(rep, ep, onset, picks):
    rep.section("Q1. Where the useful checkpoints are: separation per checkpoint, SPTD on one epoch, and the AURC-vs-start curve")
    te = ep[ep["split"] == "test"]
    m = te.groupby(["dataset", "epoch"]).mean(numeric_only=True)
    for d in datasets(te):
        x = m.loc[d]
        shown = [e for e in SHOW_EPOCHS if e in x.index]
        rep(f"\n{d} (test, mean over seeds; final error {x['final_error'].iloc[0]:.1%}). "
            "TPR, FPR, J in %; one-epoch SPTD AURC x1000; fluct = % of points whose prediction changes within the epoch")
        rep(pd.DataFrame({"TPR": pct(x.loc[shown, "tpr"]), "FPR": pct(x.loc[shown, "fpr"]), "J": pct(x.loc[shown, "J"]),
                          "one-epoch AURC": (x.loc[shown, "aurc_one_epoch"] * 1000).round(1),
                          "fluct": pct(x.loc[shown, "fluct"]), "fluct (final errors)": pct(x.loc[shown, "fluct_wrong"])}).T.to_string())
        phase_means = te[te["dataset"] == d].assign(late=lambda g: g["epoch"] % 25 >= 10)
        pm = phase_means[phase_means["late"]].groupby("phase")["aurc_one_epoch"].mean() * 1000
        rep("  one-epoch AURC, mean over the last 15 epochs of each phase (x1000): "
            + ", ".join(f"phase {p + 1}: {v:.1f}" for p, v in pm.items())
            + f"  (phase 2 / phase 1: {pm.iloc[1] / pm.iloc[0]:.2f})")
        best = te[(te["dataset"] == d)].groupby("seed").apply(lambda g: int(g.loc[g["aurc_one_epoch"].idxmin(), "epoch"]))
        rep(f"  best single epoch per seed: {best.tolist()}")
        for drop in (25, 50, 75):
            if drop + 1 in x.index:
                b, a = x.loc[drop - 1], x.loc[drop + 1]
                rep(f"  across the drop at epoch {drop} (epoch {drop - 1} -> {drop + 1}): TPR {b['tpr']:.1%} -> {a['tpr']:.1%}, "
                    f"FPR {b['fpr']:.1%} -> {a['fpr']:.1%}, J {b['J']:.1%} -> {a['J']:.1%}, "
                    f"fluct among final errors {b['fluct_wrong']:.1%} -> {a['fluct_wrong']:.1%}")
    o = onset[onset["split"] == "test"]
    rep("\nOnset of the useful region: first epoch where J reaches 90% of its first-phase maximum (test; per seed), and where J peaks")
    for d in datasets(o):
        g = o[o["dataset"] == d].sort_values("seed")
        j0 = pct(te[(te["dataset"] == d) & (te["epoch"] == 0)].sort_values("seed")["J"]).tolist()
        rep(f"  {d:12s} onset {g['onset_epoch'].tolist()}  peak {g['peak_epoch'].tolist()}  peak J {pct(g['peak_J']).tolist()}  "
            f"J in epoch 0 {j0}")
    rep("\nSpearman correlation, across starts 0-60, between diverse selection's test AURC and the mean J of its picks (T-2 left out), per seed:")
    for (d, k), g in picks.groupby(["dataset", "k"]):
        rho = [g2["test_aurc"].corr(g2["picks_J"], method="spearman") for _, g2 in g.groupby("seed")]
        rep(f"  {d:12s} k={k:2d}: {np.round(rho, 2).tolist()}")
    rep("\nDiverse selection's test AURC (x1000) against its start epoch, k = 3, mean over seeds (figures/start_curve.png)")
    c = picks[picks["k"] == 3].groupby(["dataset", "start_epoch"])["test_aurc"].mean().unstack(0) * 1000
    shown = [e for e in [0, 2, 5, 8, 10, 15, 20, 22, 24, 25, 26, 30, 40, 49, 50, 51, 55, 60] if e in c.index]
    rep(c.loc[shown, [d for d in datasets(picks) if d in c.columns]].round(1).T.to_string())


def q2(rep, ep, plateaus, starts):
    rep.section("Q2 and Q4. Why rules R1-R5 start where they do: their quantities per learning-rate phase, and what the change rate is made of")
    rep("\nEach rule's quantity on validation, mean over the last 5 epochs of each phase (mean over seeds; [min, max] over seeds for phase 1)")
    for d in datasets(plateaus):
        g = plateaus[plateaus["dataset"] == d]
        m = g.groupby("phase").mean(numeric_only=True)
        p1 = g[g["phase"] == 0]
        rng = lambda c, f=100: f"[{p1[c].min() * f:.1f}, {p1[c].max() * f:.1f}]"
        rep(f"\n{d}")
        rep(pd.DataFrame({"R1 recent change m=2 (%)": pct(m["recent_change_m2"]),
                          "R2 change / peak (%)": pct(m["change_vs_peak"]),
                          "R4 agreement (%)": pct(m["agreement"]),
                          "R5 accuracy / final (%)": pct(m["accuracy_vs_final"])}).T.rename(columns=lambda p: f"phase {p + 1}").to_string())
        rep(f"  phase 1 range over seeds: R1 {rng('recent_change_m2')}, R2 {rng('change_vs_peak')}, "
            f"R4 {rng('agreement')}, R5 {rng('accuracy_vs_final')}")
    check = plateau_check(plateaus, starts)
    rep(f"\nDoes the phase-1 plateau tell whether a rule starts in phase 1? (R1, R2, R4, R5; every run and setting) "
        f"{int(check['agree'].sum())} of {len(check)} cases agree. The others:")
    rep(check[~check["agree"]].to_string(index=False))
    inside = check.groupby(["dataset", "rule", "setting"])["starts_in_phase1"].all()
    rep("  settings that start in phase 1 in every seed: "
        + ", ".join(f"{d} {int(inside[d].sum())} of {len(inside[d])}" for d in datasets(check)))
    rep("\nShare of the starts of R1-R5 within 3 epochs after a learning-rate drop (epochs 25-27, 50-52, 75-77):")
    rep(starts_after_drops(starts).round(2).to_string(index=False))
    rep("\nStart epochs per seed of R1-R5 (rules that never start are left out):")
    s = starts[starts["rule"].isin(["R1", "R2", "R3", "R4", "R5"])]
    table = s.assign(lab=s["rule"] + " " + s["setting"]).pivot_table(index="lab", columns="dataset", values="start_epoch",
                                                                       aggfunc=lambda v: "/".join("never" if pd.isna(x) else str(int(x)) for x in v), dropna=False)
    rep(table[[d for d in datasets(s) if d in table.columns]].to_string())
    rep("\nThe one-epoch change rate, decomposed, mean over epochs 20-24 (end of phase 1) and seeds, % of all points unless noted")
    for split in ("val", "test"):
        x = ep[(ep["split"] == split) & ep["epoch"].between(20, 24)].groupby("dataset").mean(numeric_only=True)
        x = x.loc[[d for d in datasets(ep) if d in x.index]]
        out = pd.DataFrame({
            "change": pct(x["change"]),
            "final errors (% of points)": pct(x["final_error"]),
            "change among final errors": pct(x["change_wrong"]),
            "change among correct": pct(x["change_right"]),
            "share of the change from final errors": pct(x["change_wrong"] * x["final_error"] / x["change"]),
            "right->wrong": pct(x["right_to_wrong"]), "wrong->right": pct(x["wrong_to_right"]),
            "wrong->other wrong": pct(x["wrong_to_wrong"]),
            "share of the change that is wrong->other wrong": pct(x["wrong_to_wrong"] / x["change"]),
        }).T
        rep(f"\n{split}\n{out.to_string()}")
        if {"cifar10", "cifar100"} <= set(x.index):
            a, b = x.loc["cifar100"], x.loc["cifar10"]
            gap = a["change"] - b["change"]
            from_errors = a["change_wrong"] * a["final_error"] - b["change_wrong"] * b["final_error"]
            ww = a["wrong_to_wrong"] - b["wrong_to_wrong"]
            rep(f"  CIFAR-100 minus CIFAR-10: {gap * 100:.1f} points of change rate; {from_errors * 100:.1f} of them "
                f"({from_errors / gap:.0%}) from the final model's errors, {ww * 100:.1f} ({ww / gap:.0%}) wrong->other-wrong switches")
    rep("\nWhat R4 measures, split: disagreement with the final model (test, mean over seeds) falls between the epochs shown; "
        "points of it from the final model's correct predictions (FPR x share correct) and from its errors (TPR x share wrong)")
    te = ep[ep["split"] == "test"]
    m = te.assign(correct=te["fpr"] * (1 - te["final_error"]), errors=te["tpr"] * te["final_error"]
                  ).groupby(["dataset", "epoch"])[["correct", "errors"]].mean() * 100
    for d in datasets(te):
        parts = []
        for a, b in [(1, 10), (10, 24), (24, 26)]:
            c, e = m.loc[(d, a)] - m.loc[(d, b)] if (d, b) in m.index else (np.nan, np.nan)
            parts.append(f"epochs {a}->{b}: {c + e:.1f} ({c:.1f} correct, {e:.1f} errors: {e / (c + e):.0%})")
        rep(f"  {d:12s} " + "; ".join(parts))


def q3(rep, controls, ep):
    rep.section("Q3. What diverse selection does that random picks from the same window don't (controls after each rule's start)")
    rep("Rules that start in every seed of their dataset.")
    controls = in_every_seed(controls)
    t = controls.pivot_table(index=["dataset", "k", "rule", "setting", "seed"], columns="method", values="test_aurc")
    for ctrl in CONTROLS:
        by_rule = ["dataset", "k", "rule", "setting"]
        better = (t["diverse"] < t[ctrl]).groupby(by_rule).all().groupby(["dataset", "k"]).sum()
        worse = (t["diverse"] > t[ctrl]).groupby(by_rule).all().groupby(["dataset", "k"]).sum()
        n = t.groupby(by_rule).size().groupby(["dataset", "k"]).size()
        gap = ((t[ctrl] - t["diverse"]) / t["diverse"]).groupby(["dataset", "k"]).median() * 100
        rep(f"\nDiverse against '{ctrl}': rules where diverse is better in every seed, worse in every seed, number of rules, "
            "median relative gap (control - diverse) / diverse in %")
        rep(pd.DataFrame({"better": better, "worse": worse, "rules": n, "median gap %": gap.round(1)}).T.to_string())
    d = controls.pivot_table(index=["dataset", "k"], columns="method", values="test_aurc", aggfunc="mean")
    gap = lambda c: d[c] - d["diverse"]
    total = gap("random in 25 epochs")
    rep("\nThe mean gap between the 25-epoch window control and diverse selection, split into three parts (% of the gap):")
    rep(pd.DataFrame({"gap x1000": (total * 1000).round(2),
                      "staying before the next drop": (100 * (total - gap("random to next drop")) / total).round(0),
                      "even spacing instead of random": (100 * (gap("random to next drop") - gap("evenly spaced to next drop")) / total).round(0),
                      "the rest (diverse vs evenly spaced)": (100 * gap("evenly spaced to next drop") / total).round(0)}).to_string())
    rep("\nWhy diverse picks stay before the next drop: Hamming distance of each epoch's checkpoints to T-2 "
        "(validation, % of points, mean over seeds); diverse selection starts from T-2 and adds the farthest checkpoints")
    v = ep[ep["split"] == "val"].groupby(["dataset", "epoch"])["distance_to_second_last"].mean().unstack(0)
    rep(pct(v.loc[[10, 20, 24, 26, 30, 49, 51, 74, 76]]).T.rename(columns=lambda e: f"epoch {e}").to_string())
    rep("\nWhat the picks look like (mean over rules and seeds): share of picks in a later phase than the start (%), mean pick epoch, "
        "J of the picks (%), share of test points no pick flags (%), error rate among them (%)")
    s = controls.groupby(["dataset", "k", "method"])[["crossed", "mean_pick_epoch", "picks_J", "unflagged", "unflagged_error"]].mean()
    for c in ["crossed", "picks_J", "unflagged", "unflagged_error"]:
        s[c] = pct(s[c])
    rep(s.round(1).to_string())
    w = (t["diverse"] > t["evenly spaced to next drop"]).groupby(["dataset", "k", "rule", "setting"]).all()
    st = controls[controls["method"] == "diverse"].groupby(["dataset", "rule", "setting"])["start_epoch"].mean()
    pj = controls.groupby(["dataset", "k", "rule", "setting", "method"])[["picks_J", "mean_pick_epoch"]].mean()
    rep("\nRules for which diverse is worse than evenly spaced picks in every seed (mean start epoch in brackets), "
        "with the picks' J and mean pick epoch, diverse vs evenly spaced (mean over seeds):")
    for (dd, k, rule, setting), v in w[w].items():
        a, b = pj.loc[(dd, k, rule, setting, "diverse")], pj.loc[(dd, k, rule, setting, "evenly spaced to next drop")]
        rep(f"  {dd} k={k} {rule} {setting} (start {st[(dd, rule, setting)]:.0f}): J {a['picks_J']:.1%} vs {b['picks_J']:.1%}, "
            f"pick epoch {a['mean_pick_epoch']:.1f} vs {b['mean_pick_epoch']:.1f}")


def q5(rep, sr):
    rep.section("Q5. SPTD with all checkpoints against Softmax Response (exact AURC x1000; 95% paired bootstrap interval over test points)")
    x = sr.copy()
    for c in ["aurc_sptd_all", "aurc_sr", "diff", "lo", "hi"]:
        x[c] = (x[c] * 1000).round(2)
    cols = ["dataset", "seed", "aurc_sptd_all", "aurc_sr", "diff", "lo", "hi", "p_better", "auroc_sptd_all", "auroc_sr"]
    rep(x[cols].sort_values(["dataset", "seed"]).round(3).to_string(index=False))
    rep("\nErrors SR is confident about (SR uncertainty below the median point): share of SR's errors, and their mean uncertainty "
        "percentile under each score (1 = most uncertain). Points no checkpoint flags (SPTD score 0) and their error rate. "
        "Errors among the 10% of points each score trusts most, and the last epoch at which SPTD's ones changed prediction:")
    cols = ["dataset", "seed", "sr_confident_errors", "their_percentile_sptd_all", "their_percentile_sr", "unflagged", "unflagged_error",
            "errors_in_trusted_tenth_sptd_all", "errors_in_trusted_tenth_sr", "their_last_change_epoch"]
    rep(x[cols].sort_values(["dataset", "seed"]).round(3).to_string(index=False))
    risk = sr.groupby("dataset")[[c for c in sr.columns if c.startswith("risk_")]].mean() * 100
    rep("\nSelective risk (%) at each coverage, mean over seeds")
    rep(risk.round(2).T.to_string())


def s2(rep, picks):
    rep.section("S2. Does validation rank the starts as test does? (Spearman correlation across starts 0-60, per seed)")
    for (d, k), g in picks.groupby(["dataset", "k"]):
        rho = [g2["val_aurc"].corr(g2["test_aurc"], method="spearman") for _, g2 in g.groupby("seed")]
        bv = [int(g2.loc[g2["val_aurc"].idxmin(), "start_epoch"]) for _, g2 in g.groupby("seed")]
        bt = [int(g2.loc[g2["test_aurc"].idxmin(), "start_epoch"]) for _, g2 in g.groupby("seed")]
        rep(f"  {d:12s} k={k:2d}: rho {np.round(rho, 2).tolist()}; best start on validation {bv}, on test {bt}")


def bootstrap(rep, rb, starts, ep):
    rep.section("Task 4.8. Each rule against R0 10% (diverse selection, test AURC): sign in every seed vs 95% bootstrap interval in every seed")
    rep("'+' = rule better than R0 10%, '-' = worse. 'sign' counts rules lower (higher) in every seed, Phase 4's criterion;\n"
        "'interval' counts rules whose interval excludes 0 in every seed, so the difference exceeds test-sampling noise in every seed.\n"
        "Rules that start in every seed of their dataset.")
    rb = in_every_seed(rb)
    g = rb.groupby(["dataset", "k", "rule", "setting"])
    v = pd.DataFrame({"+ sign": g["diff"].apply(lambda s: (s < 0).all()), "+ interval": g["hi"].apply(lambda s: (s < 0).all()),
                      "- sign": g["diff"].apply(lambda s: (s > 0).all()), "- interval": g["lo"].apply(lambda s: (s > 0).all())})
    rep(v.groupby(["dataset", "k"]).sum().T.to_string())
    mark = pd.Series(np.select([v["+ interval"], v["- interval"], v["+ sign"], v["- sign"]], ["++", "--", "+", "-"], "="), index=v.index)
    epochs = ep.groupby(["dataset", "seed"])["epoch"].max().rename("epochs") + 1
    s = starts.join(epochs, on=["dataset", "seed"]).sort_values("seed")
    at = s.groupby(["dataset", "rule", "setting"]).apply(
        lambda x: "/".join("never" if pd.isna(f) else f"{f * n:.1f}" for f, n in zip(x["start_fraction"], x["epochs"])), include_groups=False)
    rep("\nEvery rule against R0 10%, by k: '++' ('--') better (worse) beyond noise in every seed, '+' ('-') in every seed by sign only, "
        "'=' mixed; with each seed's start epoch (decimal)")
    for d in datasets(rb):
        x = mark.loc[d].unstack("k")
        x.insert(0, "start epoch", at.loc[d].reindex(x.index))
        rep(f"\n{d}\n{x.sort_values('start epoch', key=lambda c: pd.to_numeric(c.str.split('/').str[0], errors='coerce')).to_string()}")
    plus = v[v["+ sign"]].reset_index()
    rep("\nRules better than R0 10% in every seed, with their per-seed differences x1000 and intervals:")
    for _, r in plus.iterrows():
        x = rb[(rb["dataset"] == r["dataset"]) & (rb["k"] == r["k"]) & (rb["rule"] == r["rule"]) & (rb["setting"] == r["setting"])].sort_values("seed")
        cells = ", ".join(f"{a * 1000:.2f} [{b * 1000:.2f}, {c * 1000:.2f}]" for a, b, c in zip(x["diff"], x["lo"], x["hi"]))
        rep(f"  {r['dataset']:9s} k={r['k']:2d} {r['rule']} {r['setting']:16s} {cells}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"))
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    parser.add_argument("--draws", type=int, default=100, help="random draws per control")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--jobs", type=int, default=min(9, os.cpu_count() or 1))
    parser.add_argument("--report-only", action="store_true", help="reprint the report from the tables in <out>/deep")
    args = parser.parse_args()
    out = Path(args.out)
    names = ["epochs", "picks", "plateaus", "starts", "controls", "rule_bootstrap", "sptd_vs_sr"]
    if args.report_only:
        tables = {name: pd.read_csv(out / "deep" / f"{name}.csv") for name in names}
    else:
        runs = find_runs(args.results)
        if not runs:
            raise SystemExit(f"no finished runs in {args.results}")
        print(f"{len(runs)} runs; {args.jobs} processes")
        with Pool(args.jobs) as pool:
            parts = pool.map(analyze, [(p, args.draws, args.boot) for p in runs])
        tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in names}
        (out / "deep").mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(out / "deep" / f"{name}.csv", index=False)
    onset = useful_region_onset(tables["epochs"])
    onset.to_csv(out / "deep" / "onset.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for name, keep, doc in REPORTS:
        keep = set(keep)
        t = {k: v[v["dataset"].isin(keep)] for k, v in tables.items()}
        if t["sptd_vs_sr"].empty:
            continue
        rep = Report()
        rep(f"Deep analysis of {len(t['sptd_vs_sr'])} runs ({', '.join(datasets(t['starts']))}); numbers for {doc}")
        q1(rep, t["epochs"], onset[onset["dataset"].isin(keep)], t["picks"])
        q2(rep, t["epochs"], t["plateaus"], t["starts"])
        q3(rep, t["controls"], t["epochs"])
        q5(rep, t["sptd_vs_sr"])
        s2(rep, t["picks"])
        bootstrap(rep, t["rule_bootstrap"], t["starts"], t["epochs"])
        (out / name).write_text("\n".join(rep.lines) + "\n")
        print(f"\nThis report in {out / name}")
    print(f"Tables in {out / 'deep'}")


if __name__ == "__main__":
    main()
