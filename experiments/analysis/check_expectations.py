"""The numbers behind docs/report/results_vs_expectations.md (task 4.10).

Reads the pipeline's output (run_pipeline.py first) and prints, for each expectation in
docs/report/expectations.md, the quantities its verdict is based on. The verdict criteria are the
ones fixed in that document:
  - a start is in range if it is for all 3 seeds;
  - A is better (worse) than B if its test AURC is lower (higher) in every seed, otherwise a tie.

Usage, from the repository root:
    python experiments/analysis/check_expectations.py [--out experiments/analysis/output]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
# Checkpoints per epoch (every 50 batches of 128 over the 90% training split); T = 100 epochs x this.
PER_EPOCH = {"cifar10": 8, "cifar100": 8, "svhn": 11, "fashionmnist": 9, "gtsrb": 6}
DATASETS = list(PER_EPOCH)  # narrowed to the datasets present in the output, in load()
KS = (3, 5, 10)
WINDOW = "random in 25 epochs after start"


def load(out):
    r = pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""})
    r["lab"] = (r["rule"] + " " + r["setting"]).str.strip()
    s = pd.read_csv(out / "rule_starts.csv")
    s["lab"] = s["rule"] + " " + s["setting"]
    DATASETS[:] = [d for d in PER_EPOCH if d in set(r["dataset"])]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    out = Path(parser.parse_args().out)
    pd.set_option("display.width", 250)
    r, s, sc = load(out)
    rule_starts(s)
    start_curve(sc)
    rules_vs_r0(r)
    diversity_controls(r, s)
    references(r)


if __name__ == "__main__":
    main()
