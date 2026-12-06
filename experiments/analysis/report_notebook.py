"""The code behind report.ipynb, the notebook that is the report: it runs the analysis chain on the recorded
predictions, then builds each table of the report from the chain's outputs (and, for a few, from the predictions).

Every table function takes the chain's output folder `out` (and, where it needs the predictions, the data folder
`data`) and returns a pandas DataFrame laid out like the report's table, named in the comment above it. Four
of them (start_curve, rule_starts, separation, unflagged) give the tables of technical_notes.md instead. The
figures come from deep_figures.py. Means are over the 3 seeds; AURC is the exact test AURC, x 1000 where the report says so.

Usage, from a notebook whose working folder holds src/, data/ and outputs/:
    import report_notebook as rn
    rn.run_chain(DATA, OUT)    # about 15-20 minutes with 15 processes
    rn.budget_table(OUT)       # the report's Table 6
"""
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from budget_sweep import ALL, CLOSE, DIV0, DIV4, EVEN, EVEN0, SR, add_ratio
from check_expectations import rule_regret
from deep_analysis import in_every_seed
from sptd_analysis.data import find_runs, load_run
from sptd_analysis.metrics import exact_aurc
from sptd_analysis.selection import Scorer, last_epochs

HERE = Path(__file__).resolve().parent
NAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN", "fashionmnist": "FashionMNIST", "gtsrb": "GTSRB",
        "food": "Food-101"}
FIVE = ("cifar10", "cifar100", "svhn", "fashionmnist", "gtsrb")  # Phases 4 and 5
SIX = FIVE + ("food",)  # with Food-101 (task 5.3, the last round of results)
KS = (3, 5, 10)
WINDOW = "random in 25 epochs after start"
SELECTION_NAME = {DIV0: "Diverse after R0 10%", DIV4: "Diverse after R4 ≥ 70%", EVEN: "Evenly spaced over the run",
                  EVEN0: "Evenly spaced after R0 10%"}


# --------------------------------------------------------------------------------------------- the analysis chain
def chain(data, out, jobs):
    """The scripts, in order (technical_notes.md, section 6), with their arguments."""
    d, o, j = str(data), str(out), str(jobs)
    return [("run_pipeline.py", "--results", d, "--out", o),
            ("deep_analysis.py", "--results", d, "--out", o, "--jobs", j),
            ("check_expectations.py", "--out", o),
            ("phase5_posthoc.py", "--results", d, "--out", o),
            ("budget_sweep.py", "--results", d, "--out", o, "--jobs", j),
            ("budget_posthoc.py", "--results", d, "--out", o, "--jobs", j),
            ("report_tables.py", "--results", d, "--out", o),
            ("deep_figures.py", "--out", o)]


def run_chain(data, out, jobs=None):
    """Run every analysis script on the predictions in `data`, writing its tables, reports and figures to `out`.
    Each script prints a long report; it is saved in `out` (the .txt files), and only the timing is shown here."""
    data, out = Path(data).resolve(), Path(out).resolve()
    jobs = jobs or min(15, os.cpu_count() or 1)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for script, *args in chain(data, out, jobs):
        t = time.time()
        done = subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True, cwd=HERE)
        if done.returncode:
            print(done.stdout[-2000:], done.stderr[-4000:])
            raise RuntimeError(f"{script} failed")
        print(f"{script:24s} {time.time() - t:6.0f} s")
    print(f"{'all':24s} {time.time() - start:6.0f} s, with {jobs} processes; outputs in {out.name}/")


# --------------------------------------------------------------------------------------------- helpers
def results(out):
    r = pd.read_csv(Path(out) / "results.csv").fillna({"rule": "", "setting": ""})
    return r.assign(lab=(r["rule"] + " " + r["setting"]).str.strip())


def sweep(out):
    return add_ratio(pd.read_csv(Path(out) / "budget_sweep.csv"))


@lru_cache(maxsize=2)
def runs(data):
    """Every run in the data folder, sorted by dataset and seed."""
    order = list(NAME)
    return sorted((load_run(p) for p in find_runs(data)), key=lambda r: (order.index(r.dataset), r.seed))


def test_epochs(out):
    ep = pd.read_csv(Path(out) / "deep" / "epochs.csv")
    return ep[ep["split"] == "test"]


def columns(df, ds):
    """Rename dataset keys to names, in the report's order."""
    return df[[d for d in ds if d in df.columns]].rename(columns=NAME)


def verdict_marks(rb):
    """Each rule's verdict against R0 10% from the paired bootstrap: ++ (--) better (worse) beyond noise in every seed,
    + (-) better (worse) in every seed by sign only, = otherwise. Rules that start in every seed only."""
    rb = in_every_seed(rb.fillna({"setting": ""}))
    rb = rb.assign(lab=(rb["rule"] + " " + rb["setting"]).str.strip())
    g = rb.groupby(["dataset", "k", "lab"])
    v = pd.DataFrame({"better": g["diff"].apply(lambda s: (s < 0).all()), "better beyond noise": g["hi"].apply(lambda s: (s < 0).all()),
                      "worse": g["diff"].apply(lambda s: (s > 0).all()), "worse beyond noise": g["lo"].apply(lambda s: (s > 0).all())})
    v["mark"] = np.select([v["better beyond noise"], v["worse beyond noise"], v["better"], v["worse"]], ["++", "--", "+", "-"], "=")
    return v


# --------------------------------------------------------------------------------------------- section 3
def zero_shares(out, data):
    """Share of test points at score 0 with three checkpoints: the last 3 epochs, and diverse after R0 10%."""
    r = results(out)
    rows = []
    for run in runs(data):
        if run.dataset not in SIX:
            continue
        score = Scorer(run.preds_te)
        x = r[(r["dataset"] == run.dataset) & (r["seed"] == run.seed) & (r["k"] == 3) & (r["method"] == "diverse")
              & (r["lab"] == "R0 10%")]
        diverse = list(run.to_test([int(i) for i in x["checkpoints"].iloc[0].split()]))
        for name, idx in (("last k epochs", last_epochs(run.T_te, run.per_epoch, 3)), ("diverse", diverse)):
            rows.append(dict(dataset=run.dataset, method=name, share=(score(idx) == 0).mean()))
    return pd.DataFrame(rows).groupby(["dataset", "method"])["share"].mean()


# report, Table 1
def three_checkpoints(out, data):
    """Three checkpoints chosen in different ways (k = 3), against all checkpoints and SR."""
    r = results(out)
    r = r[r["dataset"].isin(SIX)]
    zero = zero_shares(out, data)
    sc = pd.read_csv(Path(out) / "start_curve_summary.csv")
    err = test_epochs(out).groupby(["dataset", "seed"])["final_error"].first().groupby("dataset").mean()
    mean = lambda d, method, lab="", k=3: 1000 * r[(r["dataset"] == d) & (r["method"] == method) & (r["lab"] == lab)
                                                 & ((r["k"] == k) if k else True)]["test_aurc"].mean()
    table = {}
    for d in SIX:
        best = sc[(sc["dataset"] == d) & (sc["k"] == 3)].sort_values("test_mean").iloc[0]
        table[NAME[d]] = {
            "Last 3 epochs": f"{mean(d, 'last k epochs'):.1f} ({zero[(d, 'last k epochs')]:.0%})",
            "Evenly spaced over the run*": f"{mean(d, 'uniform, whole run'):.1f}",
            "Random over the run": f"{mean(d, 'random, whole run'):.1f}",
            "Diverse, after 10% of training": f"{mean(d, 'diverse', 'R0 10%'):.1f} ({zero[(d, 'diverse')]:.0%})",
            "Diverse, best start (epoch)": f"{1000 * best['test_mean']:.1f} ({best['start_epoch']:.0f})",
            "SPTD, all checkpoints (T = 600–1,100)": f"{mean(d, 'SPTD, all checkpoints', k=None):.1f}",
            "SR (one forward pass)": f"{mean(d, 'Softmax Response', k=None):.1f}",
            "A random ranking": f"{1000 * err[d]:.0f}"}
    return pd.DataFrame(table)


# --------------------------------------------------------------------------------------------- section 5
SETUP = {  # what the predictions don't record: images, split sizes and augmentation (report, section 5)
    "cifar10": ("32×32 colour (10)", "45,000 / 5,000 / 10,000", "crop, flip"),
    "cifar100": ("32×32 colour (100)", "45,000 / 5,000 / 10,000", "crop, flip"),
    "svhn": ("32×32 colour digits (10)", "65,931 / 7,326 / 26,032", "crop, rotation"),
    "fashionmnist": ("28×28 greyscale (10)", "54,000 / 6,000 / 10,000", "none"),
    "gtsrb": ("traffic signs at 32×32 (43)", "35,288 / 3,921 / 12,630", "none"),
    "food": ("dishes at 224×224 (101)", "68,175 / 7,575 / 25,250", "strong†"),
}


# report, Table 3
def datasets_and_runs(data):
    """Datasets and runs: what the runs record (checkpoints, test accuracy), next to what they don't."""
    rows = {}
    for d in NAME:
        rs = [r for r in runs(data) if r.dataset == d]
        if not rs:
            continue
        acc = [100 * (r.preds_te[:, -1] == r.true_te).mean() for r in rs]
        images, split, aug = SETUP[d]
        rows[NAME[d]] = {"Images (classes)": images, "Train / validation / test": split, "Augmentation": aug,
                         "Checkpoints per epoch (T)": f"{rs[0].per_epoch} ({rs[0].T_te:,})",
                         "Test accuracy, 3 seeds": f"{min(acc):.1f}–{max(acc):.1f}%"}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------------- section 7
def kstar(x):
    """The smallest budget within 10% of all checkpoints in every seed, or None."""
    worst = x.groupby("k")["ratio"].max()
    ok = [k for k in sorted(worst.index) if worst[k] <= CLOSE]
    return ok[0] if ok else None


# report, Table 6
def budget_table(out):
    """Test AURC with k checkpoints over that of all checkpoints, and k*."""
    s = sweep(out)
    rows = []
    for d in SIX:
        x = s[s["dataset"] == d]
        head = f"{NAME[d]} (T = {int(x['T'].iloc[0]):,}; SR {x[x['selection'] == SR]['ratio'].mean():.2f})"
        for sel in (DIV0, DIV4, EVEN, EVEN0):
            y = x[x["selection"] == sel]
            m = y.groupby("k")["ratio"].mean()
            k = kstar(y)
            rows.append({"Dataset": head, "Selection": SELECTION_NAME[sel], **{f"k = {b}": round(m[b], 2) for b in (3, 10, 20, 50, 100, 400)},
                         "k*": "not reached" if k is None else k})
    return pd.DataFrame(rows).set_index(["Dataset", "Selection"])


def paired(diff, lo, hi):
    return "; ".join(f"{1000 * a:+.2f} [{1000 * b:.2f}, {1000 * c:.2f}]" for a, b, c in zip(diff, lo, hi))


# report, Table 7
def sptd_vs_sr(out):
    """SPTD with all checkpoints against SR, with the per-seed paired bootstrap."""
    sr = pd.read_csv(Path(out) / "deep" / "sptd_vs_sr.csv")
    rows = {}
    for d in SIX:
        x = sr[sr["dataset"] == d].sort_values("seed")
        lower, higher = (x["diff"] < 0).all(), (x["diff"] > 0).all()
        beyond = int(((x["hi"] < 0) | (x["lo"] > 0)).sum())
        if lower or higher:
            who = "SPTD better" if lower else "SR better"
            verdict = f"{who} beyond noise" if beyond == 3 else (
                f"{'SPTD' if lower else 'SR'} lower in every seed, " + ("within noise" if beyond == 0 else f"beyond noise in {beyond} of 3"))
        else:
            verdict = "tie"
        rows[NAME[d]] = {"SPTD": round(1000 * x["aurc_sptd_all"].mean(), 1), "SR": round(1000 * x["aurc_sr"].mean(), 1),
                         "SPTD − SR, per seed [95% interval]": paired(x["diff"], x["lo"], x["hi"]), "Verdict": verdict}
    return pd.DataFrame(rows).T


START_EPOCHS = [0, 1, 2, 5, 10, 20, 24, 25, 30, 50, 60]


# technical notes, Table T2
def start_curve(out):
    """The AURC-vs-start curve at some start epochs (k = 3, x 1000)."""
    sc = pd.read_csv(Path(out) / "start_curve_summary.csv")
    sc = sc[(sc["k"] == 3) & sc["start_epoch"].isin(START_EPOCHS)]
    t = (1000 * sc.pivot(index="dataset", columns="start_epoch", values="test_mean")).round(1)
    return t.loc[list(SIX)].rename(index=NAME).rename_axis(index=None, columns="Start epoch")


# report, Table 8
def rule_counts(out):
    """Rules better or worse than R0 10% in every seed, at k = 3 / 5 / 10 (beyond noise in brackets)."""
    v = verdict_marks(pd.read_csv(Path(out) / "deep" / "rule_bootstrap.csv"))
    counts = v.groupby(["dataset", "k"])[["better", "better beyond noise", "worse", "worse beyond noise"]].sum().astype(int)
    n = v.groupby(["dataset", "k"]).size()
    rows = {}
    for d in SIX:
        c = counts.loc[d]
        cell = lambda a, b: " / ".join(str(c.loc[k, a]) for k in KS) + " (" + " / ".join(str(c.loc[k, b]) for k in KS) + ")"
        rows[f"{NAME[d]} ({n.loc[d].iloc[0]})"] = {"Better": cell("better", "better beyond noise"),
                                                   "Worse": cell("worse", "worse beyond noise")}
    return pd.DataFrame(rows).T.rename_axis("Dataset (rules compared)")


# report, Table 9
def controls(out):
    """Diverse selection against controls with the same start (rules for which it is lower in every seed), and the
    share of its advantage over the window control that comes from staying before the next drop."""
    r = results(out)
    c = in_every_seed(pd.read_csv(Path(out) / "deep" / "controls.csv").fillna({"setting": ""}))
    mean = c.pivot_table(index=["dataset", "k"], columns="method", values="test_aurc", aggfunc="mean")
    total = mean["random in 25 epochs"] - mean["diverse"]
    share = 100 * (total - (mean["random to next drop"] - mean["diverse"])) / total
    rows = {}
    for d in SIX:
        wins, n = {m: [] for m in (WINDOW, "random after start", "uniform after start")}, None
        for k in KS:
            t = r[(r["dataset"] == d) & (r["k"] == k)].pivot_table(index=["lab", "seed"], columns="method", values="test_aurc")
            t = t.dropna(subset=["diverse"])
            t = t[t.groupby("lab")["diverse"].transform("size") == t.index.get_level_values("seed").nunique()]
            n = t.index.get_level_values("lab").nunique()
            for m in wins:
                wins[m].append(int((t["diverse"] < t[m]).groupby("lab").all().sum()))
        rows[f"{NAME[d]} ({n})"] = {"vs random in 25 epochs": " / ".join(map(str, wins[WINDOW])),
                                    "vs random after the start": " / ".join(map(str, wins["random after start"])),
                                    "vs evenly spaced after the start": " / ".join(map(str, wins["uniform after start"])),
                                    "Share from staying before the drop": " / ".join(f"{share[(d, k)]:.0f}" for k in KS) + "%"}
    return pd.DataFrame(rows).T.rename_axis("Dataset (rules)")


# --------------------------------------------------------------------------------------------- section 8
def floors(out):
    return pd.read_csv(Path(out) / "budget_floor.csv").fillna({"rule": ""})


# report, Table 10
def start_floors(out):
    """The floor of some starts: SPTD with all checkpoints from the start on, over all checkpoints."""
    f = floors(out)
    rows = {}
    for d in SIX:
        x = f[f["dataset"] == d]
        col = {"checkpoint 2": x[x["start"] == 2]["ratio"].mean()}
        for e in (1, 2, 5, 10, 25):
            col[f"epoch {e}" + (" (R0 10%)" if e == 10 else "")] = x[np.isclose(x["start_epoch"], e)]["ratio"].mean()
        col = {k: f"{v:.2f}" for k, v in col.items()}
        r4 = x[x["rule"] == "R4 >=70%"]
        ep, ck = r4["start_epoch"], r4["start"]
        where = (f"checkpoint {ck.iloc[0]}" if ep.max() < 1 and ck.nunique() == 1 else
                 f"epoch {ep.min():.1f}–{ep.max():.1f}" if ep.max() - ep.min() >= 0.05 else f"epoch {ep.mean():.0f}")
        col["R4 ≥ 70%'s start"] = f"{r4['ratio'].mean():.2f} ({where})"
        rows[NAME[d]] = col
    return pd.DataFrame(rows).rename_axis("Start")


def floor_split(out):
    """For both diverse selections: mean over seeds of the ratio, the floor of its start, and ratio / floor."""
    s, f = sweep(out), floors(out)
    fl = f[f["rule"] != ""].set_index(["dataset", "seed", "rule"])["ratio"]
    parts = []
    for sel, rule in ((DIV0, "R0 10%"), (DIV4, "R4 >=70%")):
        x = s[s["selection"] == sel].copy()
        x["floor"] = [fl[(d, seed, rule)] for d, seed in zip(x["dataset"], x["seed"])]
        x["left"] = x["ratio"] / x["floor"]
        parts.append(x.groupby(["dataset", "k"])[["ratio", "floor", "left"]].mean().assign(selection=sel))
    return pd.concat(parts).reset_index()


# report, Table 11
def floor_times_cost(out):
    """Ratio to all checkpoints = floor x ratio to the floor, at k = 20 and 50."""
    g = floor_split(out).set_index(["dataset", "selection", "k"])
    cell = lambda d, sel, k: "{ratio:.2f} = {floor:.2f} × {left:.2f}".format(**g.loc[(d, sel, k)])
    return pd.DataFrame({NAME[d]: {f"After R0 10%: k = 20": cell(d, DIV0, 20), "k = 50": cell(d, DIV0, 50),
                                   "After R4 ≥ 70%: k = 20": cell(d, DIV4, 20), "k = 50 ": cell(d, DIV4, 50)}
                         for d in SIX}).T


SEPARATION_EPOCHS = [0, 1, 2, 3, 5, 10, 24, 26, 49, 99]


# technical notes, Table T4
def separation(out):
    """J (%) and SPTD on one epoch's checkpoints (AURC x 1000), test, mean over the epoch's checkpoints and seeds."""
    m = test_epochs(out).groupby(["dataset", "epoch"]).mean(numeric_only=True)
    rows = {}
    for d in SIX:
        rows[f"{NAME[d]}: J"] = (100 * m.loc[d].loc[SEPARATION_EPOCHS, "J"]).round(1)
        rows[f"{NAME[d]}: AURC"] = (1000 * m.loc[d].loc[SEPARATION_EPOCHS, "aurc_one_epoch"]).round(1)
    return pd.DataFrame(rows).T.rename_axis(columns="Epoch")


def phase_levels(out):
    """SPTD on one epoch, mean over the last 15 epochs of each learning-rate phase (x 1000)."""
    te = test_epochs(out)
    late = te[te["epoch"] % 25 >= 10].groupby(["dataset", "phase"])["aurc_one_epoch"].mean().unstack() * 1000
    late = late.loc[list(SIX)].rename(index=NAME, columns=lambda p: f"phase {p + 1}")
    return late.assign(**{"phase 2 / phase 1": late["phase 2"] / late["phase 1"]}).round(2)


# technical notes, Table T5
def unflagged(out):
    """Test points that no pick flags (score 0), and their error rate, at k = 3, mean over rules and seeds."""
    c = in_every_seed(pd.read_csv(Path(out) / "deep" / "controls.csv").fillna({"setting": ""}))
    c = c[c["k"] == 3].groupby(["dataset", "method"])[["unflagged", "unflagged_error"]].mean()
    cell = lambda d, m: f"{c.loc[(d, m), 'unflagged']:.1%} ({c.loc[(d, m), 'unflagged_error']:.1%})"
    return pd.DataFrame({NAME[d]: {"Diverse": cell(d, "diverse"), "Evenly spaced to the next drop": cell(d, "evenly spaced to next drop"),
                                   "Random in 25 epochs": cell(d, "random in 25 epochs")} for d in SIX}).T


# report, Table 12
def score_zero(out):
    """At k = 10: test points at score 0 (their error rate), and the final model's errors with a nonzero score."""
    s = sweep(out)
    s = s[(s["k"] == 10) & s["dataset"].isin(SIX)].groupby(["dataset", "selection"])[["zero_share", "zero_error", "errors_flagged"]].mean()
    ds = [d for d in SIX if d != "gtsrb"]
    zero = lambda d, sel: f"{s.loc[(d, sel), 'zero_share']:.1%} ({s.loc[(d, sel), 'zero_error']:.1%})"
    return pd.DataFrame({
        "Points at score 0 (their error rate): diverse after R0 10%": {NAME[d]: zero(d, DIV0) for d in ds},
        "Same, evenly spaced over the run": {NAME[d]: zero(d, EVEN) for d in ds},
        "Same, evenly spaced after R0 10%": {NAME[d]: zero(d, EVEN0) for d in ds},
        "Errors with a nonzero score: diverse after R0 10% / evenly spaced over the run / after R0 10%": {
            NAME[d]: " / ".join(f"{s.loc[(d, sel), 'errors_flagged']:.1%}" for sel in (DIV0, EVEN, EVEN0)) for d in ds},
    }).T


# report, Table 13
def checkpoint_1(out, data):
    """GTSRB: diverse selection after R4 >= 70%, without -> with checkpoint 1 added (ratio to all checkpoints)."""
    s = sweep(out)
    rows = {}
    for run in runs(data):
        if run.dataset != "gtsrb":
            continue
        score, y, final = Scorer(run.preds_te), run.true_te, run.preds_te[:, -1]
        base = exact_aurc(y, final, score(range(run.T_te)))
        cells = {}
        for k in (10, 20, 50, 400):
            x = s[(s["dataset"] == "gtsrb") & (s["seed"] == run.seed) & (s["selection"] == DIV4) & (s["k"] == k)]
            idx = [int(i) for i in x["checkpoints"].iloc[0].split()]
            without = exact_aurc(y, final, score(run.to_test(idx))) / base
            with1 = exact_aurc(y, final, score(run.to_test(sorted(set(idx) | {1})))) / base
            cells[f"k = {k}"] = f"{without:.3f} → {with1:.3f}"
        rows[run.seed] = cells
    return pd.DataFrame(rows).T.rename_axis("Seed")


REGRET_RULES = ["R5 >=90% of final", "R4 >=70%", "R5 >=95% of final", "R4 >=80%", "R1 m=2, <20%", "R2 <50% of peak",
                "R3 knee", "R0 0%", "R0 10%", "R6 first LR drop"]


# report, Table 14
def rule_distances(out):
    """Distance from the best start (%): per dataset at k = 3; the worst over the five datasets of Phases 4-5 at each
    k (where the two rules were picked out); and Food-101, which came after (expectation N6)."""
    sc = pd.read_csv(Path(out) / "start_curve.csv")
    g = rule_regret(results(out), sc)
    rows = {}
    for lab in REGRET_RULES:
        row = {NAME[d]: round(g.loc[(3, lab), d], 1) for d in FIVE}
        for k in KS:
            row[f"Worst of the five, k = {k}"] = round(max(g.loc[(k, lab), d] for d in FIVE), 1)
        row["Food-101, k = 3 / 5 / 10"] = " / ".join(f"{g.loc[(k, lab), 'food']:.1f}" for k in KS)
        rows[lab.replace(">=", "≥ ").replace("<", "< ").replace("m=2,", "m = 2,")] = row
    return pd.DataFrame(rows).T.rename_axis("Rule")


# report, Table 15
def cifar100_vs_food(out, data):
    """CIFAR-100 against Food-101: where the useful checkpoints are, and where diverse selection picks."""
    rows = {}
    span_rows = {}
    for run in runs(data):
        if run.dataset not in ("cifar100", "food"):
            continue
        T, p = run.T_val, run.per_epoch
        score, y, final = Scorer(run.preds_te), run.true_te, run.preds_te[:, -1]
        base = exact_aurc(y, final, score(range(run.T_te)))
        for name, idx in (("10-24", list(range(10 * p, 25 * p)) + [T - 2]), ("25-99", list(range(25 * p, T - 1)))):
            span_rows.setdefault((run.dataset, name), []).append(exact_aurc(y, final, score(run.to_test(idx))) / base)
    te = test_epochs(out)
    late = phase_levels(out)
    best = te.loc[te.groupby(["dataset", "seed"])["aurc_one_epoch"].idxmin()].set_index(["dataset", "seed"])["epoch"]
    m = te.groupby(["dataset", "epoch"])["J"].mean()
    s = sweep(out)
    div = s[s["selection"] == DIV0].groupby(["dataset", "k"])[["phase1_share", "phase2_share", "phase3_share", "phase4_share", "ratio"]].mean()
    for d in ("cifar100", "food"):
        phases = lambda k: " / ".join(f"{100 * div.loc[(d, k), f'phase{i}_share']:.0f}" for i in range(1, 5)) + "%"
        rows[NAME[d]] = {
            "SPTD with all checkpoints of epochs 10–24 (and T − 2), ratio to all": f"{np.mean(span_rows[(d, '10-24')]):.2f}",
            "The same with epochs 25–99": f"{np.mean(span_rows[(d, '25-99')]):.2f}",
            "SPTD on one epoch, AURC × 1000, last 15 epochs of phases 1 / 2 / 3 / 4": " / ".join(
                f"{late.loc[NAME[d], f'phase {i}']:.1f}" for i in range(1, 5)),
            "Best single epoch (lowest one-epoch AURC), per seed": ", ".join(str(int(e)) for e in best.loc[d]),
            "J (%) at epochs 10 / 24 / 49 / 74 / 99": " / ".join(f"{100 * m.loc[(d, e)]:.0f}" for e in (10, 24, 49, 74, 99)),
            "Diverse after R0 10%: picks in phases 1 / 2 / 3 / 4, k = 10": phases(10),
            "The same, k = 20": phases(20),
            "Diverse after R0 10% at k = 20, ratio to all": f"{div.loc[(d, 20), 'ratio']:.2f}",
        }
    return pd.DataFrame(rows)


SHARE_EPOCHS = (1, 2, 5, 10, 15, 20, 25, 30, 50, 100)


# report, section 8.9
def one_class_start(data):
    """Section 8.9 (post hoc): how long each model keeps putting most images in one class. Two tables, means over seeds:
    - the share (%) of validation predictions in the most frequent class, at checkpoint 1 (after 51 SGD steps) and at
      the last checkpoint of each epoch shown; its range over seeds at epoch 10; and, on the datasets with 100 classes
      or more, the first of the epochs shown where it is under 10%, in each seed;
    - test accuracy (%) at the last checkpoint of epochs 10, 25, 50 and 100, and epoch 10's as a share of epoch 100's."""
    share = lambda preds: 100 * np.bincount(preds).max() / len(preds)
    rows, acc = [], []
    for run in runs(data):
        s = {e: share(run.preds_val[:, e * run.per_epoch - 1]) for e in SHARE_EPOCHS}  # the last checkpoint of epoch e
        first = next((str(e) for e in SHARE_EPOCHS if s[e] < 10), "never")
        rows.append({"dataset": NAME[run.dataset], "checkpoint 1": share(run.preds_val[:, 1]),
                     **{f"epoch {e}": v for e, v in s.items()},
                     "first": first if run.true_te.max() + 1 >= 100 else "—"})
        correct = run.preds_te == run.true_te[:, None]
        acc.append({"dataset": NAME[run.dataset],
                    **{f"epoch {e}": 100 * correct[:, e * run.per_epoch - 1].mean() for e in (10, 25, 50, 100)}})
    g = pd.DataFrame(rows).groupby("dataset", sort=False)
    shares = g.mean(numeric_only=True).round(1)
    shares["epoch 10, range over seeds"] = g["epoch 10"].agg(lambda x: f"{x.min():.1f}–{x.max():.1f}")
    shares["first epoch shown under 10%, per seed"] = g["first"].agg(lambda x: "—" if set(x) == {"—"} else ", ".join(x))
    acc = pd.DataFrame(acc).groupby("dataset", sort=False).mean()
    acc["epoch 10, % of epoch 100"] = 100 * acc["epoch 10"] / acc["epoch 100"]
    return shares.rename_axis(None), acc.round(1).rename_axis(None)


# report, section 8.9
def anchors_food(out):
    """Food-101: each diverse selection with and without the anchors (ratio to all checkpoints, mean over seeds)."""
    s = sweep(out)
    x = s[(s["dataset"] == "food") & s["selection"].str.startswith("diverse")]
    t = x.groupby(["selection", "k"])["ratio"].mean().unstack("k")[[5, 10, 20, 50, 100, 400]]
    return t.round(3).rename_axis(index="Food-101", columns="k")


# --------------------------------------------------------------------------------------------- technical notes
# technical notes, Table T3
def rule_starts(out, k=3):
    """Each rule's start epoch (mean over seeds) -> diverse selection's test AURC at k (x 1000), with its verdict
    against R0 10%."""
    r = results(out)
    st = pd.read_csv(Path(out) / "starts_summary.csv").fillna({"setting": ""})
    st = st.assign(lab=(st["rule"] + " " + st["setting"]).str.strip()).set_index(["dataset", "lab"])
    mark = verdict_marks(pd.read_csv(Path(out) / "deep" / "rule_bootstrap.csv"))["mark"]
    aurc = 1000 * r[(r["method"] == "diverse") & (r["k"] == k)].groupby(["dataset", "lab"])["test_aurc"].mean()
    labs = list(dict.fromkeys(st.index.get_level_values("lab")))

    def cell(d, lab):
        s = st.loc[(d, lab)]
        if s["never"] == s["seeds"]:
            return "never"
        if s["never"]:
            return f"{int(s['seeds'] - s['never'])} of {int(s['seeds'])} seeds only"
        v = mark.get((d, k, lab), "")
        return f"{s['epoch_mean']:.1f} → {aurc[(d, lab)]:.1f} {v}".strip()

    return pd.DataFrame({NAME[d]: [cell(d, lab) for lab in labs] for d in SIX},
                        index=[lab.replace(">=", "≥ ").replace("<", "< ") for lab in labs]).rename_axis("Rule")


# --------------------------------------------------------------------------------------------- the outputs
def outputs(out):
    """Every file the analysis wrote, with its size."""
    out = Path(out)
    files = sorted(f for f in out.rglob("*") if f.is_file())
    return pd.DataFrame({"file": [f.relative_to(out).as_posix() for f in files],
                         "kB": [round(f.stat().st_size / 1000) for f in files]}).set_index("file")
