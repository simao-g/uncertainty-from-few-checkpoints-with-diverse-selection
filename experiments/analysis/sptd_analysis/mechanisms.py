"""Why the rules and the selection methods work or fail (task 4.11 in docs/next_steps.md).

These are diagnostics, not selection methods. Most of them look at labels (test labels, or
validation labels), which no rule or selection method may use, so their results explain what
happened in these runs; they choose nothing.

    separation             how differently each checkpoint treats the final model's errors and its correct predictions
    change_decomposition   what the one-epoch change rate is made of: final errors vs correct points, and kinds of switch
    epoch_table            the above per epoch, plus within-epoch fluctuation and SPTD restricted to one epoch
    useful_region_onset    the first epoch where the separation reaches most of its first-phase maximum
    picks_table            the separation of diverse selection's picks, for each start of the AURC-vs-start curve
    phase_plateaus         each rule's quantity at the end of each learning-rate phase (validation)
    plateau_check          whether the first-phase plateau tells if a rule starts in the first phase
    selection_controls     diverse selection against random and evenly spaced picks that stop at the next drop
    rule_bootstrap         diverse selection after each rule's start against R0 at 10%, with paired bootstrap intervals
    sptd_vs_sr             SPTD with all checkpoints against Softmax Response, with paired bootstrap intervals
"""
import numpy as np
import pandas as pd

from .metrics import exact_aurc, paired_bootstrap, selective_accuracy
from .pipeline import rule_starts
from .rules import SMOOTH_M, accuracy_curve, agreement_with_final, default_settings, recent_change
from .selection import (Scorer, get_a_t, hamming_matrix, random_in, select_diverse, softmax_response,
                        uniform_in)

REFERENCE = "R0 10%"  # the fixed baseline every rule is compared with (docs/report/expectations.md)
COVERAGES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)


# --------------------------------------------------------------------------- per checkpoint
def separation(preds, labels):
    """For each checkpoint t, how well its disagreement flag a_t separates the final model's errors
    from its correct predictions.

    TPR[t]: share of the final model's errors on which checkpoint t predicts something else.
    FPR[t]: the same share among the final model's correct predictions.
    J[t] = TPR[t] - FPR[t] (Youden's J). The AUROC of a_t as an error detector is (1 + J) / 2.
    """
    final = preds[:, -1]
    wrong = final != labels
    a = preds != final[:, None]
    tpr, fpr = a[wrong].mean(0), a[~wrong].mean(0)
    return tpr, fpr, tpr - fpr


def change_decomposition(preds, labels, lag):
    """What the one-epoch change rate (checkpoint t against t - lag) is made of.

    Returns a dict of arrays over checkpoints (NaN for t < lag):
      change                     share of all points whose prediction changed (the rules' change rate)
      change_right, change_wrong the change rate among the final model's correct and wrong points
      right_to_wrong, wrong_to_right, wrong_to_wrong
                                 the changes by kind, as shares of all points; they add up to `change`.
                                 Accuracy moves only with right_to_wrong and wrong_to_right, and only
                                 by their difference; wrong_to_wrong switches leave it unchanged.
    """
    T = preds.shape[1]
    final_wrong = preds[:, -1] != labels
    now, before = preds[:, lag:], preds[:, :-lag]
    changed = now != before
    ok_now, ok_before = now == labels[:, None], before == labels[:, None]
    out = {}

    def put(name, values):
        out[name] = np.concatenate([np.full(lag, np.nan), values])

    put("change", changed.mean(0))
    put("change_right", changed[~final_wrong].mean(0))
    put("change_wrong", changed[final_wrong].mean(0))
    put("right_to_wrong", (changed & ok_before & ~ok_now).mean(0))
    put("wrong_to_right", (changed & ~ok_before & ok_now).mean(0))
    put("wrong_to_wrong", (changed & ~ok_before & ~ok_now).mean(0))
    assert all(len(v) == T for v in out.values())
    return out


# --------------------------------------------------------------------------- per epoch
def epoch_table(run, split="test"):
    """One row per epoch: the mean over the epoch's checkpoints of the separation, of the change
    decomposition and of the Hamming distance to checkpoint T-2 (where diverse selection starts),
    the share of points whose prediction changes within the epoch, and the AURC of SPTD using only
    that epoch's checkpoints. The final model is left out of the last epoch (it never disagrees
    with itself)."""
    preds, labels = (run.preds_te, run.true_te) if split == "test" else (run.preds_val, run.true_val)
    p, T = run.per_epoch, preds.shape[1]
    final = preds[:, -1]
    wrong = final != labels
    tpr, fpr, J = separation(preds, labels)
    ch = change_decomposition(preds, labels, p)
    a = preds != final[:, None]
    to_second_last = (a != a[:, [T - 2]]).mean(0)  # Hamming distance to T-2, where diverse selection starts
    score = Scorer(preds)
    rows = []
    for e in range(run.epochs):
        idx = np.arange(e * p, min((e + 1) * p, T - 1))
        block = preds[:, idx]
        fluct = (block != block[:, :1]).any(1)
        row = dict(dataset=run.dataset, seed=run.seed, split=split, epoch=e,
                   phase=e // run.schedule_interval, final_error=wrong.mean(),
                   tpr=tpr[idx].mean(), fpr=fpr[idx].mean(), J=J[idx].mean(),
                   distance_to_second_last=to_second_last[idx].mean(),
                   fluct=fluct.mean(), fluct_right=fluct[~wrong].mean(), fluct_wrong=fluct[wrong].mean(),
                   aurc_one_epoch=exact_aurc(labels, final, score(idx)))
        with np.errstate(invalid="ignore"):
            row.update({k: np.nanmean(v[idx]) if e > 0 else np.nan for k, v in ch.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def useful_region_onset(epochs, share=0.9):
    """Per run: the first epoch whose separation J reaches `share` of its maximum over the first
    learning-rate phase. Before it, checkpoints still disagree with the final model on many
    points it gets right (high FPR)."""
    first = epochs[epochs["phase"] == 0]
    rows = []
    for (d, s, split), g in first.groupby(["dataset", "seed", "split"]):
        J = g.set_index("epoch")["J"]
        rows.append(dict(dataset=d, seed=s, split=split, onset_epoch=int(J.index[(J >= share * J.max()).argmax()]),
                         peak_epoch=int(J.idxmax()), peak_J=J.max()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- diverse selection
def picks_table(run, ks=(3, 5, 10), max_epoch=60):
    """For each k and each start epoch 0, ..., max_epoch: diverse selection's validation and test
    AURC, and the mean separation J (on test) of its picks other than T-2. The questions are
    whether the AURC-vs-start curve follows the separation of what gets picked, and whether
    validation ranks the starts as test does."""
    assert run.aligned, "needs validation and test recorded at the same checkpoints"
    _, _, J = separation(run.preds_te, run.true_te)
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])
    score_te, score_val = Scorer(run.preds_te), Scorer(run.preds_val)
    final_te, final_val = run.preds_te[:, -1], run.preds_val[:, -1]
    rows = []
    for k in ks:
        for epoch in range(min(max_epoch, run.epochs - 1) + 1):
            idx = select_diverse(a_val, k, epoch * run.per_epoch, dist)
            early = [i for i in idx if i != run.T_val - 2]
            rows.append(dict(dataset=run.dataset, seed=run.seed, k=k, start_epoch=epoch,
                             val_aurc=exact_aurc(run.true_val, final_val, score_val(idx)),
                             test_aurc=exact_aurc(run.true_te, final_te, score_te(idx)),
                             picks_J=J[early].mean(), last_pick_epoch=run.epoch_of(max(early))))
    return pd.DataFrame(rows)


def _phase_end(run, start):
    """First checkpoint of the next learning-rate phase after checkpoint `start` (at most T-2)."""
    phase = run.epoch_of(start) // run.schedule_interval
    return min(run.T_val - 2, (phase + 1) * run.schedule_interval * run.per_epoch)


def _pick_stats(run, idx, start, J, score):
    s = score(idx)
    final = run.preds_te[:, -1]
    wrong = final != run.true_te
    unflagged = s == 0  # no picked checkpoint disagrees with the final model on these points
    early = [i for i in idx if i != run.T_val - 2]
    start_phase = run.epoch_of(start) // run.schedule_interval
    return dict(test_aurc=exact_aurc(run.true_te, final, s), picks_J=J[early].mean(),
                crossed=np.mean([run.epoch_of(i) // run.schedule_interval > start_phase for i in early]),
                mean_pick_epoch=np.mean(early) / run.per_epoch,
                unflagged=unflagged.mean(), unflagged_error=wrong[unflagged].mean() if unflagged.any() else np.nan)


def selection_controls(run, starts=None, ks=(3, 5, 10), n_draws=100, seed=0, window_epochs=25):
    """Diverse selection after each rule's start against three controls with the same start, all
    of them with checkpoint T-2 plus k - 1 picks:
      random in 25 epochs         random picks from the 25 epochs after the start (Phase 4's control for H3)
      random to next drop         random picks from the start to the next learning-rate drop
      evenly spaced to next drop  evenly spaced picks from the start to the next drop
    Random controls are averaged over n_draws draws. Picks are made on validation; AURC and the
    other statistics are on test.
    """
    assert run.aligned
    starts = rule_starts(run) if starts is None else starts
    _, _, J = separation(run.preds_te, run.true_te)
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])
    score = Scorer(run.preds_te)
    rng = np.random.RandomState(seed)
    T, p = run.T_val, run.per_epoch
    rows = []
    for _, st in starts.dropna(subset=["start"]).iterrows():
        s0 = int(st["start"])
        end = _phase_end(run, s0)
        for k in ks:
            base = dict(dataset=run.dataset, seed=run.seed, rule=st["rule"], setting=st["setting"],
                        start_epoch=run.epoch_of(s0), k=k)
            rows.append(dict(base, method="diverse", **_pick_stats(run, select_diverse(a_val, k, s0, dist), s0, J, score)))
            even = sorted(set(uniform_in(s0, max(s0, end - 1), k - 1)) | {T - 2})
            rows.append(dict(base, method="evenly spaced to next drop", **_pick_stats(run, even, s0, J, score)))
            for name, stop in [(f"random in {window_epochs} epochs", s0 + window_epochs * p), ("random to next drop", end)]:
                draws = pd.DataFrame([_pick_stats(run, random_in(rng, s0, T, k, stop), s0, J, score)
                                      for _ in range(n_draws)])
                rows.append(dict(base, method=name, **draws.mean().to_dict()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the rules' quantities
def phase_plateaus(run, last_epochs=5):
    """Each rule's quantity on validation, averaged over the last `last_epochs` epochs of each
    learning-rate phase: R1's recent change (m = 2 and 3), R2's ratio to its peak, R4's agreement
    and R5's accuracy relative to the final value. A rule can start inside a phase only if its
    threshold is crossed before the phase ends."""
    p = run.per_epoch
    rc2 = recent_change(run.preds_val, p, 2)
    rc3 = recent_change(run.preds_val, p, SMOOTH_M)
    agree = agreement_with_final(run.preds_val)
    acc = accuracy_curve(run.preds_val, run.true_val)
    rows = []
    for phase in range(run.epochs // run.schedule_interval):
        end = (phase + 1) * run.schedule_interval * p
        idx = np.arange(end - last_epochs * p, end)
        rows.append(dict(dataset=run.dataset, seed=run.seed, phase=phase, epochs=f"{run.epoch_of(idx[0])}-{run.epoch_of(idx[-1])}",
                         recent_change_m2=np.nanmean(rc2[idx]), recent_change_m3=np.nanmean(rc3[idx]),
                         change_vs_peak=np.nanmean(rc3[idx]) / np.nanmax(rc3),
                         agreement=agree[idx].mean(), accuracy_vs_final=acc[idx].mean() / acc[-1]))
    return pd.DataFrame(rows)


def plateau_check(plateaus, starts, schedule_interval=25):
    """Does the first-phase plateau of a rule's quantity tell whether the rule starts in the first
    phase? For each run and each setting of R1, R2, R4 and R5 (R3 has no threshold): whether the
    plateau (phase_plateaus, phase 1) is past the threshold, and whether the rule started before
    the first drop."""
    params = {(rs.rule, rs.setting): dict(rs.params) for rs in default_settings() if rs.rule in ("R1", "R2", "R4", "R5")}
    p1 = plateaus[plateaus["phase"] == 0].set_index(["dataset", "seed"])
    rows = []
    for _, s in starts.iterrows():
        prm = params.get((s["rule"], s["setting"]))
        if prm is None:
            continue
        q = p1.loc[(s["dataset"], s["seed"])]
        if s["rule"] == "R1":
            passes = q[f"recent_change_m{prm['m']}"] < prm["threshold"]
        elif s["rule"] == "R2":
            passes = q["change_vs_peak"] < prm["fraction"]
        elif s["rule"] == "R4":
            passes = q["agreement"] >= prm["threshold"]
        else:
            passes = q["accuracy_vs_final"] >= prm["fraction"]
        rows.append(dict(dataset=s["dataset"], seed=s["seed"], rule=s["rule"], setting=s["setting"],
                         plateau_passes=bool(passes), start_epoch=s["start_epoch"],
                         starts_in_phase1=bool(pd.notna(s["start_epoch"]) and s["start_epoch"] < schedule_interval)))
    out = pd.DataFrame(rows)
    out["agree"] = out["plateau_passes"] == out["starts_in_phase1"]
    return out


def starts_after_drops(starts, schedule_interval=25, epochs=100, window=3, rules=("R1", "R2", "R3", "R4", "R5")):
    """Share of the starts of `rules` that fall within `window` epochs after a learning-rate drop."""
    drops = range(schedule_interval, epochs, schedule_interval)
    after = {d + j for d in drops for j in range(window)}
    s = starts[starts["rule"].isin(rules)].dropna(subset=["start_epoch"])
    s = s.assign(after_drop=s["start_epoch"].astype(int).isin(after))
    out = s.groupby("dataset")["after_drop"].agg(share="mean", starts_after_drop="sum", starts="size").reset_index()
    out["chance"] = len(after) / epochs
    return out


# --------------------------------------------------------------------------- bootstrap intervals (task 4.8)
def rule_bootstrap(run, starts=None, ks=(3, 5, 10), n_boot=1000, reference=REFERENCE):
    """Diverse selection after each rule's start against diverse selection after R0 at 10%, on
    test: the AURC difference (rule - reference) with a 95% paired bootstrap interval over test
    points. This measures test-sampling noise for one trained model; training randomness is what
    the 3 seeds are for."""
    starts = rule_starts(run) if starts is None else starts
    starts = starts.assign(label=(starts["rule"] + " " + starts["setting"]).str.strip())
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])
    score = Scorer(run.preds_te)
    y, final = run.true_te, run.preds_te[:, -1]
    ref_start = int(starts.loc[starts["label"] == reference, "start"].iloc[0])
    rows, cache = [], {}
    for k in ks:
        ref = score(run.to_test(select_diverse(a_val, k, ref_start, dist)))
        for _, st in starts.dropna(subset=["start"]).iterrows():
            if st["label"] == reference:
                continue
            key = (k, int(st["start"]))
            if key not in cache:
                s = score(run.to_test(select_diverse(a_val, k, int(st["start"]), dist)))
                cache[key] = (0.0, 0.0, 0.0, np.nan) if np.array_equal(s, ref) else \
                    paired_bootstrap(y, final, s, final, ref, n_boot=n_boot, seed=0)
            diff, lo, hi, p_better = cache[key]
            rows.append(dict(dataset=run.dataset, seed=run.seed, k=k, rule=st["rule"], setting=st["setting"],
                             start_epoch=run.epoch_of(int(st["start"])), diff=diff, lo=lo, hi=hi, p_better=p_better))
    return pd.DataFrame(rows)


def error_auroc(wrong, scores):
    """Probability that a random error gets a higher uncertainty score than a random correct
    prediction, with ties counted as half."""
    order = np.argsort(scores, kind="stable")
    _, first, counts = np.unique(scores[order], return_index=True, return_counts=True)
    ranks = np.empty(len(scores))
    ranks[order] = np.repeat(first + (counts + 1) / 2, counts)  # average 1-based rank of each tie group
    n1 = int(wrong.sum())
    n0 = len(wrong) - n1
    return (ranks[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _uncertainty_percentile(scores):
    """Rank of each point's score among all points, scaled to (0, 1]; 1 is the most uncertain."""
    order = np.argsort(scores, kind="stable")
    _, first, counts = np.unique(scores[order], return_index=True, return_counts=True)
    ranks = np.empty(len(scores))
    ranks[order] = np.repeat(first + (counts + 1) / 2, counts)
    return ranks / len(scores)


def sptd_vs_sr(run, n_boot=1000, coverages=COVERAGES):
    """SPTD with all checkpoints against Softmax Response on test: exact AURC difference with a 95%
    paired bootstrap interval, AUROC as error detectors, selective risk at several coverages, and
    how each ranks the errors SR is confident about (SR uncertainty below that of the median point)."""
    y, final = run.true_te, run.preds_te[:, -1]
    s_all = Scorer(run.preds_te)(range(run.T_te))
    pred_sr, s_sr = softmax_response(run.softmax_te)
    diff, lo, hi, p_better = paired_bootstrap(y, final, s_all, pred_sr, s_sr, n_boot=n_boot, seed=0)
    wrong_all, wrong_sr = final != y, pred_sr != y
    confident_errors = wrong_sr & (s_sr < np.median(s_sr))
    pct_all, pct_sr = _uncertainty_percentile(s_all), _uncertainty_percentile(s_sr)
    unflagged = s_all == 0
    tenth = len(y) // 10  # the 10% of points each score is most confident about
    trusted_all, trusted_sr = np.argsort(s_all, kind="stable")[:tenth], np.argsort(s_sr, kind="stable")[:tenth]
    trusted_errors = trusted_all[wrong_all[trusted_all]]
    changed = run.preds_te[trusted_errors] != final[trusted_errors, None]
    last_change = [np.flatnonzero(c).max() / run.per_epoch if c.any() else 0.0 for c in changed]
    row = dict(dataset=run.dataset, seed=run.seed, same_prediction=float((pred_sr == final).mean()),
               aurc_sptd_all=exact_aurc(y, final, s_all), aurc_sr=exact_aurc(y, pred_sr, s_sr),
               diff=diff, lo=lo, hi=hi, p_better=p_better,
               auroc_sptd_all=error_auroc(wrong_all, s_all), auroc_sr=error_auroc(wrong_sr, s_sr),
               sr_confident_errors=confident_errors.sum() / wrong_sr.sum(),
               their_percentile_sptd_all=pct_all[confident_errors].mean(), their_percentile_sr=pct_sr[confident_errors].mean(),
               unflagged=unflagged.mean(), unflagged_error=wrong_all[unflagged].mean() if unflagged.any() else np.nan,
               errors_in_trusted_tenth_sptd_all=int(wrong_all[trusted_all].sum()),
               errors_in_trusted_tenth_sr=int(wrong_sr[trusted_sr].sum()),
               their_last_change_epoch=max(last_change) if last_change else np.nan)
    for c, a, b in zip(coverages, selective_accuracy(y, final, s_all, coverages), selective_accuracy(y, pred_sr, s_sr, coverages)):
        row[f"risk_sptd_all_{c:g}"] = 1 - a
        row[f"risk_sr_{c:g}"] = 1 - b
    return row
