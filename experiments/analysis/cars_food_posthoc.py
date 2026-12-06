"""Checks added after seeing the results of task 5.3 (Food-101 and Stanford Cars), to test the explanations in
docs/report/results_vs_expectations_cars_food.md ("What Stanford Cars shows" and section 9), where they are marked
post hoc. They use labels and test data to explain results; they select nothing.

1. The one-class start: the share of validation predictions in the most frequent class during training, on every
   dataset, and test accuracy early in training.
2. Stanford Cars' final models: how their test predictions split between that class and the rest, how confident
   they are, and how SPTD with all checkpoints scores the two groups.
3. The loss the code trains on (mean cross-entropy plus 1.28 times the mean entropy: main.py's entropy term), for a
   model that can't tell the classes apart: spreading the probability evenly against putting most of it on one class.

Needs the runs: folders in sptd_code/results/, or the .npz files of submission/data/.
Prints the checks and saves them to <out>/cars_food_posthoc.txt.

Usage, from the repository root:
    python experiments/analysis/cars_food_posthoc.py [--results sptd_code/results] [--out experiments/analysis/output]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sptd_analysis.data import find_runs, load_run
from sptd_analysis.selection import Scorer

REPO = Path(__file__).resolve().parents[2]
ORDER = ("cifar10", "cifar100", "svhn", "fashionmnist", "gtsrb", "food", "cars")
MANY_CLASSES = ("cifar100", "food", "cars")
EPOCHS = (1, 2, 5, 10, 15, 20, 25, 30, 50, 100)
# main.py, train(): beta_entropy (0.01) times the entropy summed over the mini-batch (128), added to a mean cross-entropy
ENTROPY_WEIGHT = 0.01 * 128
# SGD steps per epoch, ceil(training images / 128), from the sizes in expectations_cars_food.md, section 1
STEPS_PER_EPOCH = {"food": 533, "cars": 58}


def last_of_epoch(run, e):
    """Index of the last checkpoint recorded during epoch e (counted from 1)."""
    return e * run.per_epoch - 1


def largest_class_share(preds):
    """Share of the points predicted as the most frequent class."""
    return np.bincount(preds).max() / len(preds)


def one_class_start(rep, runs):
    rep("== 1. The one-class start ==")
    rep("Share of validation predictions in the most frequent class (%), mean over seeds: at checkpoint 1 (after 51 SGD")
    rep("steps) and at the last checkpoint of each epoch shown")
    rows, acc = [], []
    for run in runs:
        row = {"dataset": run.dataset, "seed": run.seed, "ckpt 1": largest_class_share(run.preds_val[:, 1])}
        row.update({f"ep {e}": largest_class_share(run.preds_val[:, last_of_epoch(run, e)]) for e in EPOCHS})
        rows.append(row)
        correct = run.preds_te == run.true_te[:, None]
        acc.append({"dataset": run.dataset, "seed": run.seed,
                    **{f"ep {e}": correct[:, last_of_epoch(run, e)].mean() for e in (10, 25, 50, 100)}})
    shares, acc = pd.DataFrame(rows), pd.DataFrame(acc)
    present = [d for d in ORDER if d in set(shares["dataset"])]
    mean = shares.drop(columns="seed").groupby("dataset").mean().reindex(present) * 100
    rep(mean.round(1).to_string())
    ep10 = shares.groupby("dataset")["ep 10"].agg(["min", "max"]).reindex(present) * 100
    rep("  epoch 10, range over seeds: " + "; ".join(f"{d} {r['min']:.1f}-{r['max']:.1f}" for d, r in ep10.iterrows()))

    rep("\nFirst epoch whose last checkpoint has under 10% of the validation predictions in one class, per seed")
    rep("(the three datasets with 100 classes or more), with the SGD steps by then where known:")
    for d in MANY_CLASSES:
        firsts = []
        for _, r in shares[shares["dataset"] == d].sort_values("seed").iterrows():
            below = [e for e in EPOCHS if r[f"ep {e}"] < 0.10]
            firsts.append(min(below) if below else None)
        text = ", ".join("never (by epoch 100)" if f is None else f"epoch {f}" for f in firsts)
        if d in STEPS_PER_EPOCH:
            text += "; " + ", ".join("-" if f is None else f"{f * STEPS_PER_EPOCH[d]:,} steps" for f in firsts)
            text += f"; steps at learning rate 0.01 (epochs 1-25): {25 * STEPS_PER_EPOCH[d]:,}"
        rep(f"  {d:9s} {text}")
    rep("  (only the epochs shown above are checked)")

    rep("\nTest accuracy (%) at the last checkpoint of epochs 10, 25, 50 and 100, mean over seeds, and epoch 10's share of")
    rep("the final accuracy:")
    a = acc.drop(columns="seed").groupby("dataset").mean().reindex(present) * 100
    a["ep 10 / final %"] = a["ep 10"] / a["ep 100"] * 100
    rep(a.round(1).to_string())


def cars_final_models(rep, runs):
    rep("\n== 2. Stanford Cars' final models (test points unless noted) ==")
    rep("'its class' = the class the final model predicts most often; score = SPTD with all checkpoints")
    rows = {}
    for run in runs:
        if run.dataset != "cars":
            continue
        T, y = run.T_te, run.true_te
        final = run.preds_te[:, T - 1]
        top = np.bincount(final).argmax()
        inside, right = final == top, final == y
        p = run.softmax_te.astype(np.float64)
        ce = -np.log(p[np.arange(len(y)), y] + 1e-12)
        entropy = -(p * np.log(p + 1e-12)).sum(1)
        score = Scorer(run.preds_te)(range(T))
        highest = score >= np.quantile(score, 0.9)
        first = run.preds_val[:, 1]
        rows[f"seed {run.seed}"] = {
            "classes the final model predicts": len(np.unique(final)),
            "points in its class (%)": inside.mean() * 100,
            "accuracy on them (%)": right[inside].mean() * 100,
            "accuracy on the other points (%)": right[~inside].mean() * 100,
            "mean top softmax probability": p.max(1).mean(),
            "mean cross-entropy": ce.mean(),
            "  an even spread's (ln 196)": np.log(p.shape[1]),
            "mean entropy": entropy.mean(),
            "cross-entropy + 1.28 x entropy": ce.mean() + ENTROPY_WEIGHT * entropy.mean(),
            "  an even spread's": np.log(p.shape[1]) * (1 + ENTROPY_WEIGHT),
            "checkpoint 1: validation points in one class (%)": largest_class_share(first) * 100,
            "checkpoint 1: that class is the final model's (1 = yes)": int(np.bincount(first).argmax() == top),
            "checkpoint 1: validation agreement with the final model (%)": (first == run.preds_val[:, -1]).mean() * 100,
            "points at score 0 (%)": (score == 0).mean() * 100,
            "error rate at score 0 (%)": (~right[score == 0]).mean() * 100,
            "points in its class at score 0 (%)": (score[inside] == 0).mean() * 100,
            "other points at score 0 (%)": (score[~inside] == 0).mean() * 100,
            "highest-scored tenth: share of points (%)": highest.mean() * 100,
            "highest-scored tenth: accuracy (%)": right[highest].mean() * 100,
            "all points: accuracy (%)": right.mean() * 100,
        }
    rep(pd.DataFrame(rows).round(2).to_string())


def uninformed_loss(rep, classes):
    rep("\n== 3. The code's training loss for a model that can't tell the classes apart ==")
    rep(f"loss = mean cross-entropy + {ENTROPY_WEIGHT:.2f} x mean entropy (main.py: 0.01 x the entropy summed over a mini-batch")
    rep("of 128). Labels spread evenly over the classes; the prediction puts probability q on one class and spreads 1 - q")
    rep("evenly over the others. q = 1/C is the even spread.")
    q = np.linspace(1e-4, 1 - 1e-4, 100_000)
    for name, C in classes:
        ce = (C - 1) / C * -np.log((1 - q) / (C - 1)) + 1 / C * -np.log(q)
        entropy = -q * np.log(q) - (1 - q) * np.log((1 - q) / (C - 1))
        loss = ce + ENTROPY_WEIGHT * entropy
        best = loss.argmin()
        at90 = np.abs(q - 0.9).argmin()
        rep(f"  {name:13s} C = {C:3d}: even spread: cross-entropy {np.log(C):.2f}, loss {np.log(C) * (1 + ENTROPY_WEIGHT):.2f};  "
            f"q = 0.90: cross-entropy {ce[at90]:.2f}, loss {loss[at90]:.2f};  lowest loss at q = {q[best]:.2f}: "
            f"cross-entropy {ce[best]:.2f}, loss {loss[best]:.2f}")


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

    runs = sorted((load_run(p) for p in find_runs(args.results)), key=lambda r: (ORDER.index(r.dataset), r.seed))
    rep("Post hoc checks for docs/report/results_vs_expectations_cars_food.md ('What Stanford Cars shows', section 9)\n")
    one_class_start(rep, runs)
    cars_final_models(rep, runs)
    uninformed_loss(rep, [("Stanford Cars", 196), ("Food-101", 101), ("CIFAR-100", 100)])
    (out / "cars_food_posthoc.txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved in {out / 'cars_food_posthoc.txt'}")


if __name__ == "__main__":
    main()
