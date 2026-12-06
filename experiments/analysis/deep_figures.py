"""Figures for the report (tasks 4.9 and 4.11), drawn from the tables that run_pipeline.py and
deep_analysis.py write. Static PNGs for a light page.

Usage, from the repository root (after both scripts):
    python experiments/analysis/deep_figures.py [--out experiments/analysis/output]

Writes to <out>/figures/:
    start_curve.png          test AURC of diverse selection against its start epoch (k = 3), each rule as a point
                             coloured by its verdict against R0 10% (task 4.9)
    one_epoch_staircase.png  SPTD with only one epoch's checkpoints, relative to its level late in the first phase
    separation.png           how often each checkpoint disagrees with the final model, on its errors and on its
                             correct predictions
    rule_quantity.png        R1's quantity (recent change, m = 2, validation) with R1's thresholds and starts
    picks.png                where a few rules start and which checkpoints diverse selection then picks (one
                             seed); with rule_quantity.png, the figure of task 4.9
    budget_curve.png         test AURC with k checkpoints over that of all checkpoints, against k (Phase 7;
                             needs budget_sweep.csv from budget_sweep.py, and is skipped without it)

Each figure function takes the output folder and returns the figure, so the report's notebook (built by
build_notebook.py) draws the same figures inline. With more than 3 datasets, the per-dataset panels wrap after 3.
Stanford Cars is left out of every figure (LEFT_OUT): its runs didn't train.

Colours: datasets take the reference palette's categorical slots in a fixed order (the colour
follows the dataset in every figure); verdicts use its blue/red diverging pair with a gray middle.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SLOTS = {"cifar10": "#257de0", "cifar100": "#f47230", "svhn": "#00b894", "fashionmnist": "#f2a600", "gtsrb": "#ee7fac",
         "food": "#008a17", "cars": "#6a4ce2"}  # the palette's slots 1-7, in order (task 5.3 adds green and violet)
NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN", "fashionmnist": "FashionMNIST", "gtsrb": "GTSRB",
         "food": "Food-101", "cars": "Stanford Cars"}
VERDICT = {"better": ("#257de0", "better than R0 10% in every seed"), "tie": ("#9c9c9c", "tie"),
           "worse": ("#ec4647", "worse than R0 10% in every seed")}
DROPS = (25, 50, 75)

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "legend.frameon": False, "legend.labelcolor": INK2, "savefig.dpi": 200,
})


# Stanford Cars' runs didn't train (3.6-5.0% test accuracy; report section 8.10), so its panels would say nothing
# about checkpoint selection: the figures leave it out.
LEFT_OUT = ("cars",)


def datasets(df):
    return [d for d in SLOTS if d in set(df["dataset"]) and d not in LEFT_OUT]


def panels(n, width, height, **kw):
    """One panel per dataset, at most 3 per row; unused panels are hidden. Returns the figure, the n
    axes and the number of columns."""
    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), squeeze=False, **kw)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat[:n], cols


def mark_drops(ax, label=True):
    """Hairline at each learning-rate drop, labelled once at the top."""
    for i, d in enumerate(DROPS):
        if d < ax.get_xlim()[1]:
            ax.axvline(d, color=AXIS, linewidth=0.8, zorder=0)
            if label:
                ax.annotate("LR halved" if i == 0 else "", (d, 1), xycoords=("data", "axes fraction"),
                            xytext=(3, -2), textcoords="offset points", va="top", fontsize=7.5, color=INK2)


LABEL_AT = {("food", "R0 10%"): (2, 8)}  # above the point: below it, the label would run into R0 20%'s point


def start_curve(out, k=3):
    sc = pd.read_csv(out / "start_curve.csv")
    res = pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""})
    st = pd.read_csv(out / "rule_starts.csv")
    dv = res[(res["method"] == "diverse") & (res["k"] == k)].assign(lab=lambda d: (d["rule"] + " " + d["setting"]).str.strip())
    st = st.assign(lab=st["rule"] + " " + st["setting"])
    ds = datasets(sc)
    fig, axes, cols = panels(len(ds), 3.6, 3.3)
    s = 3.3 / fig.get_figheight()  # margins below scale with the number of rows (1 for one row)
    for ax, d in zip(axes, ds):
        x = sc[(sc["dataset"] == d) & (sc["k"] == k)].groupby("start_epoch")["test_aurc"].agg(["mean", "min", "max"]) * 1000
        ax.fill_between(x.index, x["min"], x["max"], color=SLOTS[d], alpha=0.12, linewidth=0)
        ax.plot(x.index, x["mean"], color=SLOTS[d], linewidth=1.6, solid_capstyle="round", zorder=2)
        base = dv[(dv["dataset"] == d) & (dv["lab"] == "R0 10%")].set_index("seed")["test_aurc"]
        for lab, g in dv[dv["dataset"] == d].groupby("lab"):
            g = g.set_index("seed")["test_aurc"]
            if len(g) < 3:
                continue  # the rule didn't start in every seed: no verdict
            diff = g - base.loc[g.index]
            verdict = "better" if (diff < 0).all() else "worse" if (diff > 0).all() else "tie"
            if lab == "R0 10%":
                verdict = "tie"
            epoch = st[(st["dataset"] == d) & (st["lab"] == lab)]["start_epoch"].mean()
            if epoch > 80:
                continue  # off the x-axis (Food-101's R4 >=90% starts at the last checkpoint)
            ax.plot(epoch, g.mean() * 1000, "o", markersize=6, color=VERDICT[verdict][0], markeredgecolor=SURFACE,
                    markeredgewidth=1.2, zorder=3)
            if lab in ("R0 10%", "R6 first LR drop"):
                ax.annotate(lab.replace(" first LR drop", ""), (epoch, g.mean() * 1000), xytext=LABEL_AT.get((d, lab), (4, -10)),
                            textcoords="offset points", fontsize=7.5, color=INK2)
        ax.set_xlim(0, 80)
        mark_drops(ax)
        ax.set_title(NAMES[d], loc="left")
        ax.set_xlabel("epoch where diverse selection starts")
    for ax in axes[::cols]:
        ax.set_ylabel(f"test AURC x1000 (k = {k})")
    handles = [plt.Line2D([], [], color=INK2, linewidth=1.6, label="any start (mean of 3 seeds; band: min-max)")]
    handles += [plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=c, markeredgecolor=SURFACE, label=lab)
                for c, lab in VERDICT.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02 * s))
    fig.suptitle("Test AURC of diverse selection against where it starts; each point is a rule (mean start over seeds)",
                 x=0.01, ha="left", fontsize=10, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07 * s, 1, 1 - 0.05 * s))
    return fig


def one_epoch_staircase(out):
    ep = pd.read_csv(out / "deep" / "epochs.csv")
    te = ep[ep["split"] == "test"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for d in datasets(te):
        x = te[te["dataset"] == d].groupby("epoch")["aurc_one_epoch"].mean()
        level = x.loc[10:24].mean()
        y = x / level
        ax.plot(y.index, y, color=SLOTS[d], linewidth=1.6, label=NAMES[d], solid_capstyle="round")
    ax.set_xlim(0, 100)
    ax.axhline(1, color=AXIS, linewidth=0.8, zorder=0)
    mark_drops(ax)
    ax.set_xlabel("epoch whose checkpoints SPTD uses")
    ax.set_ylabel("test AURC / its mean over epochs 10-24")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8)
    ax.set_title("SPTD on one epoch's checkpoints: AURC steps up at the drops, except on GTSRB", loc="left")
    fig.tight_layout()
    return fig


def separation(out):
    ep = pd.read_csv(out / "deep" / "epochs.csv")
    te = ep[ep["split"] == "test"]
    ds = datasets(te)
    fig, axes, cols = panels(len(ds), 3.6, 3.2, sharey=True)
    s = 3.2 / fig.get_figheight()
    for ax, d in zip(axes, ds):
        x = te[te["dataset"] == d].groupby("epoch")[["tpr", "fpr"]].mean() * 100
        ax.plot(x.index, x["tpr"], color=SLOTS[d], linewidth=1.6, label="on the final model's errors (TPR)")
        ax.plot(x.index, x["fpr"], color="#9c9c9c", linewidth=1.6, label="on its correct predictions (FPR)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        mark_drops(ax)
        ax.set_title(NAMES[d], loc="left")
        ax.set_xlabel("epoch")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=7.5)
    for ax in axes[::cols]:
        ax.set_ylabel("% of points where the checkpoint\ndisagrees with the final model")
    fig.suptitle("A checkpoint is useful to SPTD when the first line is high and the second low (test, mean of 3 seeds)",
                 x=0.01, ha="left", fontsize=10, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.06 * s))
    return fig


def rule_quantity(out, m=2):
    c = pd.read_csv(out / "curves.csv")
    st = pd.read_csv(out / "rule_starts.csv")
    col = f"recent_change_m{m}"
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for thr in (5, 10, 15, 20):
        ax.axhline(thr, color="#9c9c9c", linewidth=0.8, zorder=1.8)  # above the gridlines
        ax.annotate(f"R1 < {thr}%", (100, thr), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK2, annotation_clip=False)
    for d in datasets(c):
        x = c[c["dataset"] == d]
        y = x.groupby("checkpoint").agg(epoch=("epoch", "first"), value=(col, "mean")).dropna()
        ax.plot(y["epoch"], y["value"] * 100, color=SLOTS[d], linewidth=1.2, label=NAMES[d], zorder=2)
        s = st[(st["dataset"] == d) & (st["rule"] == "R1") & st["setting"].str.startswith(f"m={m},")].dropna(subset=["start"])
        for _, r in s.iterrows():  # each seed's start, at that seed's own value (just below the threshold)
            v = x[(x["seed"] == r["seed"]) & (x["checkpoint"] == int(r["start"]))].iloc[0]
            ax.plot(v["epoch"], v[col] * 100, "o", markersize=5.5, color=SLOTS[d], markeredgecolor=SURFACE,
                    markeredgewidth=1.2, zorder=3)
    ax.set_yscale("log")
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.2%", "0.5%", "1%", "2%", "5%", "10%", "20%", "50%"])
    ax.set_ylim(0.2, 80)  # GTSRB falls below 0.2% after epoch 5 and leaves the plot
    ax.set_xlim(0, 100)
    mark_drops(ax)
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"mean one-epoch change rate,\nlast {m} epochs (validation)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=6, fontsize=8, frameon=False)  # below: no room inside
    ax.set_title("What R1 measures: it steps down at the drops; on GTSRB it is near 0 by epoch 5", loc="left", pad=16)
    ax.annotate(f"mean of 3 seeds; dots: where R1 (m = {m}) starts, for every threshold and seed", (0, 1),
                xycoords="axes fraction", xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    fig.tight_layout()
    return fig


PICK_RULES = [("R0 0%", "R0 0%"), ("R0 10%", "R0 10%"), ("R1 m=2, <15%", "R1 < 15%, m = 2"), ("R3 knee", "R3 knee"),
              ("R4 >=70%", "R4 ≥ 70%"), ("R5 >=90% of final", "R5 ≥ 90%"), ("R6 first LR drop", "R6 first drop")]


def picks(out, k=5, seed=42):
    res = pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""})
    res = res[(res["method"] == "diverse") & (res["k"] == k) & (res["seed"] == seed)].assign(
        lab=lambda x: (x["rule"] + " " + x["setting"]).str.strip())
    st = pd.read_csv(out / "rule_starts.csv").assign(lab=lambda x: x["rule"] + " " + x["setting"])
    c = pd.read_csv(out / "curves.csv")
    ds = datasets(res)
    fig, axes = plt.subplots(len(ds), 1, figsize=(7.6, 1.6 * len(ds) + 0.8), sharex=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        to_epoch = c[(c["dataset"] == d) & (c["seed"] == seed)].set_index("checkpoint")["epoch"]
        second_last = to_epoch.index.max() - 1  # picked in every case; not drawn
        for i, (lab, _) in enumerate(PICK_RULES):
            y = len(PICK_RULES) - 1 - i
            row = res[(res["dataset"] == d) & (res["lab"] == lab)]
            start = st[(st["dataset"] == d) & (st["seed"] == seed) & (st["lab"] == lab)]["start"]
            if row.empty or start.isna().all():
                ax.annotate("never starts", (1, y), va="center", fontsize=7, color=INK2)
                continue
            ax.plot(to_epoch[int(start.iloc[0])], y, marker="|", markersize=11, markeredgewidth=1.6, color=INK, zorder=3)
            idx = [int(j) for j in row["checkpoints"].iloc[0].split() if int(j) != second_last]
            ax.plot(to_epoch.loc[idx], [y] * len(idx), "o", markersize=5, color=SLOTS[d], markeredgecolor=SURFACE,
                    markeredgewidth=0.8, zorder=4)
        ax.set_yticks(range(len(PICK_RULES)))
        ax.set_yticklabels([name for _, name in PICK_RULES][::-1], fontsize=7.5)
        ax.set_ylim(-0.7, len(PICK_RULES) - 0.3)
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        mark_drops(ax, label=d == ds[0])
        ax.set_title(NAMES[d], loc="left", fontsize=9)
    first = np.atleast_1d(axes)[0]
    first.legend(handles=[plt.Line2D([], [], marker="|", linestyle="", markersize=9, markeredgewidth=1.6, color=INK, label="start"),
                          plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=INK2, label="picks")],
                 loc="upper right", bbox_to_anchor=(1.0, 0.98), fontsize=7.5, ncol=2)
    np.atleast_1d(axes)[-1].set_xlabel("epoch")
    h = fig.get_figheight()
    fig.suptitle("Diverse selection's picks stay between the start and the next learning-rate drop",
                 x=0.01, y=1 - 0.08 / h, ha="left", va="top", fontsize=10, color=INK, fontweight="bold")
    fig.text(0.01, 1 - 0.33 / h, f"k = {k}, seed {seed}; checkpoint T-2, picked in every case, is not drawn",
             ha="left", va="top", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 0.78 / h)  # room for the title, the subtitle and the first panel's title
    return fig


# Budget sweep (Phase 7): selection in budget_sweep.csv, colour (None: the dataset's), dashes, marker, label.
GRAY = "#9c9c9c"
BUDGET_LINES = [("diverse after R0 10%", None, "-", "o", "diverse after R0 10%"),
                ("diverse after R4 >=70%", None, (0, (4, 2)), "D", "diverse after R4 \u2265 70%"),
                ("evenly spaced after R0 10%", GRAY, "-", "o", "evenly spaced after R0 10%"),
                ("evenly spaced over the run", GRAY, (0, (4, 2)), "D", "evenly spaced over the run")]
BUDGET_TICKS = (3, 5, 10, 20, 50, 100, 200, 400)
RATIO_TICKS = (0.5, 0.6, 0.8, 1, 1.1, 1.25, 1.5, 2, 3, 4, 6, 8, 10, 15)


def ratio_ticks(lo, hi, gap=0.065):
    """Ticks from RATIO_TICKS between lo and hi (log axis), always 1, at least gap of the axis height apart."""
    span = np.log(hi / lo)
    up, down = [1.0], [1.0]
    for t in (t for t in RATIO_TICKS if 1 < t <= hi):
        if np.log(t / up[-1]) >= gap * span:
            up.append(t)
    for t in (t for t in sorted(RATIO_TICKS, reverse=True) if lo <= t < 1):
        if np.log(down[-1] / t) >= gap * span:
            down.append(t)
    return sorted(set(up + down))


def budget_curve(out):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    df = pd.read_csv(out / "budget_sweep.csv")
    base = df[df["selection"] == "SPTD, all checkpoints"].set_index(["dataset", "seed"])["test_aurc"]
    df["ratio"] = df["test_aurc"].to_numpy() / base.reindex(pd.MultiIndex.from_arrays([df["dataset"], df["seed"]])).to_numpy()
    ds = datasets(df)
    fig, axes, cols = panels(len(ds), 3.6, 3.0)
    s = 3.0 / fig.get_figheight()
    for i, (ax, d) in enumerate(zip(axes, ds)):
        x = df[df["dataset"] == d]
        sr = x[x["selection"] == "Softmax Response"]["ratio"].mean()
        lo, hi = min(1.0, sr), max(1.1, sr)
        ax.axhspan(1.0, 1.1, color="#ececec", linewidth=0, zorder=0)
        ax.axhline(1.0, color=AXIS, linewidth=0.8, zorder=0.5)
        ax.axhline(sr, color=INK2, linewidth=1.0, linestyle=(0, (1, 2)), zorder=1)
        ax.annotate("SR", (0, sr), xycoords=("axes fraction", "data"), xytext=(3, 2), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7.5, color=INK2)
        for sel, colour, dashes, marker, _ in BUDGET_LINES:
            g = x[x["selection"] == sel].groupby("k")["ratio"].agg(["mean", "min", "max"])
            c = colour or SLOTS[d]
            ax.fill_between(g.index, g["min"], g["max"], color=c, alpha=0.12, linewidth=0)
            ax.plot(g.index, g["mean"], color=c, linestyle=dashes, linewidth=1.5, marker=marker, markersize=3.2,
                    markeredgecolor=SURFACE, markeredgewidth=0.6, zorder=2 if colour is None else 1.5)
            lo, hi = min(lo, g["min"].min()), max(hi, g["max"].max())
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(2.6, 470)
        ax.set_ylim(lo / 1.06, hi * 1.06)
        ax.axvline(50, color=AXIS, linewidth=0.8, zorder=0.5)
        ax.annotate("\u2190 a few", (50, 1), xycoords=("data", "axes fraction"), xytext=(-3, -2), textcoords="offset points",
                    ha="right", va="top", fontsize=7.5, color=INK2)
        ax.xaxis.set_major_locator(FixedLocator(BUDGET_TICKS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(k) for k in BUDGET_TICKS])
        ax.yaxis.set_major_locator(FixedLocator(ratio_ticks(lo / 1.06, hi * 1.06)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(NAMES[d], loc="left")
    for ax in axes[::cols]:
        ax.set_ylabel("test AURC / all checkpoints (log)")
    for ax in axes[-cols:]:
        ax.set_xlabel("checkpoints kept, k (log)")
    handles = [plt.Line2D([], [], color=INK if colour is None else GRAY, linestyle=dashes, marker=marker, markersize=3.2,
                          linewidth=1.5, label=label + (" (dataset colour)" if colour is None else ""))
               for _, colour, dashes, marker, label in BUDGET_LINES]
    handles.append(plt.Line2D([], [], color=INK2, linewidth=1.0, linestyle=(0, (1, 2)), label="Softmax Response (1 forward pass)"))
    handles.append(plt.matplotlib.patches.Patch(color="#ececec", label="within 10% of all checkpoints"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.01 * s))
    fig.suptitle("SPTD with k checkpoints, relative to all of them (mean of 3 seeds; band: min-max over seeds)",
                 x=0.01, ha="left", fontsize=10, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.1 * s, 1, 1 - 0.05 * s))
    return fig


FIGURES = {"start_curve": start_curve, "one_epoch_staircase": one_epoch_staircase, "separation": separation,
           "rule_quantity": rule_quantity, "picks": picks, "budget_curve": budget_curve}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    out = Path(parser.parse_args().out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")  # files only, no windows
    for name, draw in FIGURES.items():
        if name == "budget_curve" and not (out / "budget_sweep.csv").exists():
            print("Skipping budget_curve.png: run budget_sweep.py first.")
            continue
        fig = draw(out)
        fig.savefig(figs / f"{name}.png")
        plt.close(fig)
    print(f"Figures in {figs}")


if __name__ == "__main__":
    main()
