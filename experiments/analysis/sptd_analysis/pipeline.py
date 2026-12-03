"""Every rule and selection method on one run, and the aggregation over seeds.

All choices (rule starts, diverse picks, settings chosen on validation) use validation data only;
test data is used once, to report each choice's exact AURC.
"""
import numpy as np
import pandas as pd

from .metrics import exact_aurc
from .rules import (SMOOTH_M, accuracy_curve, agreement_with_final, change_rate, default_settings,
                    recent_change)
from .selection import (Scorer, get_a_t, hamming_matrix, last_epochs, random_in, random_notebook,
                        select_diverse, softmax_response, uniform_in, uniform_notebook)

K_VALUES = (3, 5, 10)
N_DRAWS = 100  # random draws per random baseline
WINDOW_EPOCHS = 25  # window after the start for the control of hypothesis H3 (docs/report/expectations.md)
MAX_START_EPOCH = 60  # the AURC-vs-start curve (task 4.4) covers starts at epochs 0, ..., 60


class Evaluator:
    """Validation and test exact AURC of SPTD with a given set of validation checkpoints."""

    def __init__(self, run):
        self.run = run
        self.val_scorer = Scorer(run.preds_val)
        self.te_scorer = Scorer(run.preds_te)
        self.final_val = run.preds_val[:, -1]
        self.final_te = run.preds_te[:, -1]

    def val(self, idx):
        return exact_aurc(self.run.true_val, self.final_val, self.val_scorer(idx))

    def test(self, idx):
        return exact_aurc(self.run.true_te, self.final_te, self.te_scorer(self.run.to_test(idx)))


def rule_starts(run, settings=None):
    """Where each rule ends the initial stage: checkpoint, epoch, share of training, and how many
    checkpoints are left for selection."""
    rows = []
    for rs in settings or default_settings():
        start = rs.start(run)
        rows.append(dict(
            dataset=run.dataset, seed=run.seed, rule=rs.rule, setting=rs.setting, needs=rs.needs,
            start=start,
            start_epoch=np.nan if start is None else run.epoch_of(start),
            start_fraction=np.nan if start is None else start / run.T_val,
            candidates=0 if start is None else max(0, run.T_val - 1 - start),
        ))
    return pd.DataFrame(rows)


def curves(run):
    """Training-dynamics curves on validation, one row per checkpoint (for the figure in task 4.9)."""
    p = run.per_epoch
    df = pd.DataFrame(dict(
        dataset=run.dataset, seed=run.seed, checkpoint=np.arange(run.T_val),
        epoch=np.arange(run.T_val) / p,
        change_1_epoch=change_rate(run.preds_val, p),
        recent_change_m2=recent_change(run.preds_val, p, 2),
        recent_change_m3=recent_change(run.preds_val, p, 3),
        agreement_with_final=agreement_with_final(run.preds_val),
        val_accuracy=accuracy_curve(run.preds_val, run.true_val),
    ))
    df.attrs["smooth_m"] = SMOOTH_M
    return df


def _row(run, k, method, idx=None, rule="", setting="", val=np.nan, test=np.nan, val_sd=np.nan, test_sd=np.nan):
    return dict(dataset=run.dataset, seed=run.seed, k=k, method=method, rule=rule, setting=setting,
                val_aurc=val, test_aurc=test, val_aurc_sd=val_sd, test_aurc_sd=test_sd,
                checkpoints="" if idx is None else " ".join(map(str, idx)))


def _random_rows(run, ev, k, method, draw, n_draws, rng, rule="", setting=""):
    """Mean and sd of validation and test AURC over n_draws random selections."""
    vals, tests = [], []
    for _ in range(n_draws):
        idx = draw(rng)
        vals.append(ev.val(idx))
        tests.append(ev.test(idx))
    return _row(run, k, method, None, rule, setting, np.mean(vals), np.mean(tests), np.std(vals), np.std(tests))


def analyze_run(run, settings=None, ks=K_VALUES, n_draws=N_DRAWS, seed=0, log=print):
    """Rule starts and the AURC of every selection method on one run.

    Returns (starts, results): one row per rule setting, and one row per (k, method, rule setting).
    """
    settings = settings or default_settings()
    ev = Evaluator(run)
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])  # the final checkpoint is never a candidate
    T = run.T_val
    rng = np.random.RandomState(seed)
    starts = rule_starts(run, settings)
    rows = []

    # References that don't select checkpoints.
    # Every checkpoint of each split (in the old seed-42 run, 100 validation and 800 test).
    all_te = exact_aurc(run.true_te, ev.final_te, ev.te_scorer(range(run.T_te)))
    rows.append(_row(run, run.T_te, "SPTD, all checkpoints", None, val=ev.val(range(T)), test=all_te))
    if run.softmax_te is not None:
        pred, score = softmax_response(run.softmax_te)
        rows.append(_row(run, 0, "Softmax Response", None, test=exact_aurc(run.true_te, pred, score)))

    for k in ks:
        log(f"  {run.name}: k={k}")
        # Baselines over the whole run.
        for method, idx in [("uniform (notebook)", uniform_notebook(T, k)),
                            ("uniform, whole run", uniform_in(0, T - 2, k)),
                            ("last k epochs", last_epochs(T, run.per_epoch, k))]:
            rows.append(_row(run, k, method, idx, val=ev.val(idx), test=ev.test(idx)))
        rows.append(_random_rows(run, ev, k, "random, whole run",
                                 lambda r: random_notebook(T, k, r.randint(2**31)), n_draws, rng))

        # Each rule setting: diverse selection after the rule's start, and random and evenly
        # spaced picks from the same candidates (task 4.7: diversity vs training phase).
        for rs, start in zip(settings, starts["start"]):
            if pd.isna(start):
                continue
            start = int(start)
            idx = select_diverse(a_val, k, start, dist)
            rows.append(_row(run, k, "diverse", idx, rs.rule, rs.setting, ev.val(idx), ev.test(idx)))
            idx = uniform_in(start, T - 2, k)
            rows.append(_row(run, k, "uniform after start", idx, rs.rule, rs.setting, ev.val(idx), ev.test(idx)))
            rows.append(_random_rows(run, ev, k, "random after start",
                                     lambda r, s=start: random_in(r, s, T, k), n_draws, rng, rs.rule, rs.setting))
            # H3: random picks from the first WINDOW_EPOCHS epochs after the start, plus T-2,
            # which is where diverse selection's picks are expected to fall.
            end = start + WINDOW_EPOCHS * run.per_epoch
            rows.append(_random_rows(run, ev, k, f"random in {WINDOW_EPOCHS} epochs after start",
                                     lambda r, s=start, e=end: random_in(r, s, T, k, e), n_draws, rng,
                                     rs.rule, rs.setting))

    results = pd.DataFrame(rows)
    return starts, pd.concat([results, chosen_on_validation(results)], ignore_index=True)


def start_curve(run, ks=K_VALUES, max_epoch=MAX_START_EPOCH):
    """Task 4.4: validation and test AURC of diverse selection started at each epoch 0, ..., max_epoch.

    Each rule's start (rule_starts) is a point on this curve, so whether a rule worked can be read
    off it (hypothesis H1 in docs/report/expectations.md).
    """
    ev = Evaluator(run)
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])
    rows = []
    for k in ks:
        for epoch in range(min(max_epoch, run.epochs - 1) + 1):
            start = epoch * run.per_epoch
            idx = select_diverse(a_val, k, start, dist)
            rows.append(dict(dataset=run.dataset, seed=run.seed, k=k, start_epoch=epoch, start=start,
                             val_aurc=ev.val(idx), test_aurc=ev.test(idx),
                             first_pick_epoch=run.epoch_of(idx[0]),
                             checkpoints=" ".join(map(str, idx))))
    return pd.DataFrame(rows)


def summarize_start_curve(curve):
    """Mean and sd over seeds of the AURC-vs-start curve."""
    return (curve.groupby(["dataset", "k", "start_epoch"], sort=False)
            .agg(test_mean=("test_aurc", "mean"), test_sd=("test_aurc", "std"),
                 val_mean=("val_aurc", "mean"), val_sd=("val_aurc", "std"), seeds=("seed", "nunique"))
            .reset_index())


def chosen_on_validation(results):
    """For each rule and k, the diverse selection whose setting has the lowest validation AURC
    (task 4.6: settings are chosen on validation, then evaluated on test once)."""
    diverse = results[results["method"] == "diverse"]
    if diverse.empty:
        return diverse
    best = diverse.loc[diverse.groupby(["dataset", "seed", "k", "rule"])["val_aurc"].idxmin()].copy()
    best["method"] = "diverse, setting chosen on validation"
    return best


def summarize(results):
    """Mean, sd and number of seeds of validation and test AURC, per dataset, k, method and rule setting."""
    keys = ["dataset", "k", "method", "rule", "setting"]
    out = (results.groupby(keys, sort=False)
           .agg(test_mean=("test_aurc", "mean"), test_sd=("test_aurc", "std"),
                val_mean=("val_aurc", "mean"), val_sd=("val_aurc", "std"), seeds=("seed", "nunique"))
           .reset_index())
    return out


def summarize_starts(starts):
    """Mean and range over seeds of where each rule ends the initial stage (task 4.3)."""
    keys = ["dataset", "rule", "setting", "needs"]
    return (starts.groupby(keys, sort=False)
            .agg(epoch_mean=("start_epoch", "mean"), epoch_min=("start_epoch", "min"),
                 epoch_max=("start_epoch", "max"), never=("start", lambda s: int(s.isna().sum())),
                 seeds=("seed", "nunique"))
            .reset_index())
