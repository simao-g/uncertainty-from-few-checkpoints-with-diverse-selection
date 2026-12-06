"""Tests for the sptd_analysis package (task 2.6). Plain asserts, no pytest needed:

    python experiments/analysis/test_sptd_analysis.py

The rule tests use a synthetic run whose answers can be worked out by hand: point i predicts a
wrong class until checkpoint s_i = i mod 40, then the final class. The last test loads the old
seed-42 run, if it is present, through both loading paths (folder name and config.json).
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from sptd_analysis import mechanisms, rules
from sptd_analysis.data import Run, find_runs, load_run, map_indices, run_differences, save_npz
from sptd_analysis.metrics import (bootstrap_aurcs, exact_aurc, expected_errors, paired_bootstrap,
                                   paired_interval, selective_accuracy)
from sptd_analysis.pipeline import (analyze_run, chosen_on_validation, curves, rule_starts, start_curve,
                                    summarize, summarize_start_curve)
from sptd_analysis.selection import (Scorer, anchors, get_a_t, hamming_matrix, last_epochs, random_in,
                                     select_anchored, select_diverse, sptd_score, uniform_in)

REPO = Path(__file__).resolve().parents[2]
LEGACY = REPO / "sptd_code" / "results" / "cifar10_nntd_seed42_epsiloninf"


def synthetic_run(n=4000, epochs=20, per_epoch=4, classes=10, schedule_interval=5, seed=0):
    """Point i is wrong until checkpoint s_i = i mod 40 (the first 10 epochs), then right."""
    T = epochs * per_epoch
    rng = np.random.RandomState(seed)
    final = rng.randint(0, classes, n)
    switch = np.arange(n) % 40
    wrong = (final + 1 + rng.randint(0, classes - 1, n)) % classes
    preds = np.where(np.arange(T)[None, :] >= switch[:, None], final[:, None], wrong[:, None])
    return Run(path=Path("synthetic"), dataset="synthetic", seed=seed, epochs=epochs,
               schedule_interval=schedule_interval, preds_val=preds, preds_te=preds.copy(),
               true_val=final.copy(), true_te=final.copy())


def test_curves_and_rules():
    run = synthetic_run()
    assert run.per_epoch == 4 and run.aligned and run.T_val == 80
    c = rules.change_rate(run.preds_val, 4)
    # One-epoch change: 4 of the 40 switch times per window until checkpoint 39, then 3, 2, 1, 0.
    assert np.all(np.isnan(c[:4]))
    np.testing.assert_allclose(c[4:40], 0.1)
    np.testing.assert_allclose(c[40:44], [0.075, 0.05, 0.025, 0])
    np.testing.assert_allclose(c[44:], 0)
    np.testing.assert_allclose(rules.agreement_with_final(run.preds_val)[:40], (np.arange(40) + 1) / 40)

    start = lambda fn, **kw: fn(run, **kw)
    assert start(rules.r0_fixed_fraction, fraction=0.1) == 8
    # R1, m=2: the mean of c[t] and c[t-4] first drops below 5% at t=44 ((0 + 0.075) / 2).
    assert start(rules.r1_recent_change, m=2, threshold=0.05) == 44
    assert start(rules.r1_recent_change, m=2, threshold=0.0) is None  # never strictly below 0
    # R2: the m=3 mean peaks at 0.1; below 40% of it first at t=47 ((0 + 0 + 0.1) / 3).
    assert start(rules.r2_relative_change, fraction=0.4) == 47
    assert start(rules.r4_agreement, threshold=0.5) == 19       # (19 + 1) / 40 = 0.5
    assert start(rules.r5_val_accuracy, fraction=0.5) == 19     # labels = final predictions here
    assert start(rules.r6_lr_drop) == 20                        # epoch 5 x 4 checkpoints
    # R3: the m=3 mean is 0.1 from its peak at t=12 to t=39, then falls linearly to 0 at t=51 and
    # stays there; the point farthest below the chord from (12, 0.1) to (79, 0) is that corner.
    assert start(rules.r3_knee) == 51
    for rs in rules.default_settings():  # every default setting runs and returns a valid start
        s = rs.start(run)
        assert s is None or 0 <= s < run.T_val, (rs.label, s)


def test_kneedle():
    assert rules.kneedle(np.array([1, .5, .2, .1, .05, .04, .03, .02, .01, 0])) == 2


def test_selection():
    rng = np.random.RandomState(1)
    preds = rng.randint(0, 3, (300, 30))
    a = get_a_t(preds)
    brute = np.array([[(a[:, s] != a[:, t]).sum() for t in range(30)] for s in range(30)])
    np.testing.assert_array_equal(hamming_matrix(a), brute)
    dist = hamming_matrix(a[:, :-1])
    for k in (1, 3, 5, 10):
        for start in (0, 5, 20):
            picked = select_diverse(a, k, start)
            assert picked == select_diverse(a, k, start, dist)
            assert len(picked) == min(k, 29 - start) and min(picked) >= start and 29 not in picked
            assert 28 in picked  # farthest-first starts from the last candidate
    assert select_diverse(a, 10, 25) == [25, 26, 27, 28]  # fewer candidates than k: all of them
    idx = [0, 3, 7, 28]
    np.testing.assert_array_equal(Scorer(preds)(idx), sptd_score(preds, idx))
    assert uniform_in(10, 28, 3) == [10, 19, 28]
    draw = random_in(rng, 10, 30, 4)
    assert len(draw) == 4 and 28 in draw and min(draw) >= 10 and max(draw) <= 28
    for _ in range(20):  # the H3 window control: T-2 plus picks from start, ..., end-1 only
        draw = random_in(rng, 10, 30, 4, end=14)
        assert len(draw) == 4 and 28 in draw and all(10 <= i < 14 for i in draw if i != 28)
    assert random_in(rng, 10, 30, 6, end=13) == [10, 11, 12, 28]  # window smaller than k-1: all of it
    assert last_epochs(80, 4, 3) == [67, 71, 75]
    assert map_indices([0, 50, 99], 100, 800) == [0, 404, 799]  # 50 / 99 * 799 = 403.5


def test_anchored_selection():
    rng = np.random.RandomState(2)
    preds = rng.randint(0, 3, (300, 30))
    a = get_a_t(preds)
    agreement = np.r_[0.9, np.linspace(0.1, 1.0, 29)]  # checkpoint 0 is left out even though it agrees most
    assert anchors(agreement) == [6, 14, 22]  # first t >= 1 reaching 25%, 50% and 75%
    assert anchors(agreement, (0.05, 0.08)) == [1]  # two levels met by the same checkpoint: one anchor
    assert anchors(np.full(30, 0.2)) == []  # a level never reached gives no anchor
    dist = hamming_matrix(a[:, :-1])
    assert select_anchored(a, agreement, 4, 10) is None  # 3 anchors leave no room for T-2 and one more
    previous = []
    for k in (5, 8, 12, 19):
        idx = select_anchored(a, agreement, k, 10, dist)
        assert len(idx) == k and len(set(idx)) == k and {6, 14, 22, 28} <= set(idx)
        assert set(idx) - {6} <= set(range(10, 29))  # besides the anchors, only candidates after the start
        assert set(previous) <= set(idx)  # nested in k
        previous = idx
    # an anchor that diverse selection also picks is not counted twice: k distinct checkpoints all the same
    picks = select_diverse(a, 3, 10, dist)
    level = agreement[picks[0]]
    idx = select_anchored(a, agreement, 4, 10, dist, levels=(level,))
    assert len(idx) == 4 and picks[0] in idx
    assert select_anchored(a, agreement, 30, 25, dist) == [6, 14, 22, 25, 26, 27, 28]  # all candidates, plus anchors


def test_metrics():
    rng = np.random.RandomState(2)
    labels = rng.randint(0, 2, 500)
    pred = rng.randint(0, 2, 500)
    scores = rng.rand(500)  # no ties: AURC is the plain mean of the risk at each coverage
    errors = (pred != labels)[np.argsort(scores)]
    direct = np.mean(np.cumsum(errors) / np.arange(1, 501))
    assert abs(exact_aurc(labels, pred, scores) - direct) < 1e-12
    # All scores tied: the expected risk at every coverage is the overall error rate.
    np.testing.assert_allclose(expected_errors(labels, pred, np.zeros(500)) / np.arange(1, 501),
                               (pred != labels).mean())
    np.testing.assert_allclose(selective_accuracy(labels, pred, scores, [1.0]), [(pred == labels).mean()])


def test_bootstrap_shared_resamples():
    """Scoring each method once on shared resamples gives exactly paired_bootstrap's result."""
    rng = np.random.RandomState(3)
    labels, pred_a, pred_b = rng.randint(0, 3, 300), rng.randint(0, 3, 300), rng.randint(0, 3, 300)
    scores_a, scores_b = rng.rand(300).round(1), rng.rand(300)  # with and without ties
    expected = paired_bootstrap(labels, pred_a, scores_a, pred_b, scores_b, n_boot=200, seed=5)
    observed = exact_aurc(labels, pred_a, scores_a) - exact_aurc(labels, pred_b, scores_b)
    got = paired_interval(observed, bootstrap_aurcs(labels, pred_a, scores_a, 200, 5),
                          bootstrap_aurcs(labels, pred_b, scores_b, 200, 5))
    np.testing.assert_array_equal(np.array(got), np.array(expected))


def test_pipeline_synthetic():
    run = synthetic_run(n=2000)
    starts, results = analyze_run(run, ks=(3, 5), n_draws=5, log=lambda *_: None)
    assert len(starts) == len(rules.default_settings())
    diverse = results[results["method"] == "diverse"]
    assert diverse["test_aurc"].notna().all() and diverse["val_aurc"].notna().all()
    triggered = starts["start"].notna().sum()
    assert len(diverse) == 2 * triggered
    chosen = results[results["method"] == "diverse, setting chosen on validation"]
    assert len(chosen) == 2 * diverse["rule"].nunique()
    assert len(chosen_on_validation(results[results["method"] == "diverse"])) == len(chosen)
    assert set(summarize(results)["seeds"]) == {1}
    assert len(curves(run)) == run.T_val
    window = results[results["method"] == "random in 25 epochs after start"]
    assert len(window) == len(diverse) and window["test_aurc"].notna().all()
    sc = start_curve(run, ks=(3,), max_epoch=60)
    assert list(sc["start_epoch"]) == list(range(run.epochs))  # capped at the run's last epoch
    assert (sc["first_pick_epoch"] >= sc["start_epoch"]).all()
    # Starting at a rule's start gives the same picks as that rule's diverse row.
    r0 = diverse[(diverse["k"] == 3) & (diverse["rule"] == "R0") & (diverse["setting"] == "10%")]
    assert sc.loc[sc["start"] == 8, "checkpoints"].item() == r0["checkpoints"].item()
    assert summarize_start_curve(sc)["seeds"].eq(1).all()


def run_with_errors(seed=0):
    """The synthetic run, with 20% of the labels changed so the final model makes errors, and
    softmax outputs whose argmax is the final prediction."""
    run = synthetic_run(n=2000, seed=seed)
    rng = np.random.RandomState(seed + 1)
    for labels in (run.true_val, run.true_te):
        flip = rng.rand(len(labels)) < 0.2
        labels[flip] = (labels[flip] + 1) % 10
    soft = rng.dirichlet(np.ones(10), len(run.true_te))
    soft[np.arange(len(soft)), run.preds_te[:, -1]] += 1
    run.softmax_te = (soft / soft.sum(1, keepdims=True)).astype(np.float32)
    return run


def test_mechanisms():
    # Hand-checkable case: 4 points, 3 checkpoints, label 0 for all; points 2 and 3 end wrong.
    preds = np.array([[1, 0, 0], [0, 0, 0], [2, 1, 1], [1, 2, 1]])
    labels = np.zeros(4, dtype=int)
    tpr, fpr, J = mechanisms.separation(preds, labels)
    np.testing.assert_allclose(tpr, [0.5, 0.5, 0])
    np.testing.assert_allclose(fpr, [0.5, 0, 0])
    np.testing.assert_allclose(J, [0, 0.5, 0])
    ch = mechanisms.change_decomposition(preds, labels, lag=1)
    assert np.isnan(ch["change"][0])
    np.testing.assert_allclose(ch["change"][1:], [0.75, 0.25])
    np.testing.assert_allclose(ch["wrong_to_right"][1:], [0.25, 0])     # point 0: 1 -> 0
    np.testing.assert_allclose(ch["wrong_to_wrong"][1:], [0.5, 0.25])   # points 2 and 3; then point 3: 2 -> 1
    np.testing.assert_allclose(ch["right_to_wrong"][1:], [0, 0])
    np.testing.assert_allclose(ch["change_right"][1:], [0.5, 0])
    np.testing.assert_allclose(ch["change_wrong"][1:], [1, 0.5])

    # AUROC against the brute-force count over all (error, correct) pairs, with ties.
    rng = np.random.RandomState(3)
    wrong = rng.rand(300) < 0.3
    scores = rng.randint(0, 6, 300).astype(float)
    diff = scores[wrong][:, None] - scores[~wrong][None, :]
    brute = ((diff > 0) + 0.5 * (diff == 0)).mean()
    assert abs(mechanisms.error_auroc(wrong, scores) - brute) < 1e-12

    run = run_with_errors()
    ep = mechanisms.epoch_table(run, "test")
    assert len(ep) == run.epochs and ep["aurc_one_epoch"].notna().all()
    later = ep[ep["epoch"] > 0]
    np.testing.assert_allclose(later[["right_to_wrong", "wrong_to_right", "wrong_to_wrong"]].sum(axis=1), later["change"])
    onset = mechanisms.useful_region_onset(ep)
    assert len(onset) == 1 and onset["onset_epoch"].item() <= onset["peak_epoch"].item()
    picks = mechanisms.picks_table(run, ks=(3,), max_epoch=5)
    assert len(picks) == 6 and picks[["val_aurc", "test_aurc", "picks_J"]].notna().all().all()
    plateaus = mechanisms.phase_plateaus(run)
    assert list(plateaus["phase"]) == [0, 1, 2, 3]  # 20 epochs, a drop every 5

    starts = rule_starts(run)
    controls = mechanisms.selection_controls(run, starts, ks=(3,), n_draws=3)
    n = starts["start"].notna().sum()
    assert len(controls) == 4 * n
    stay = controls[controls["method"].isin(["random to next drop", "evenly spaced to next drop"])]
    assert (stay["crossed"] == 0).all()  # these controls never pass the next drop, by construction
    boot = mechanisms.rule_bootstrap(run, starts, ks=(3,), n_boot=20)
    assert len(boot) == n - 1 and (boot["lo"] <= boot["hi"]).all()  # every rule with a start but R0 10%
    sr = mechanisms.sptd_vs_sr(run, n_boot=20)
    assert abs(sr["diff"] - (sr["aurc_sptd_all"] - sr["aurc_sr"])) < 1e-12 and sr["same_prediction"] == 1

    fake = starts.assign(start_epoch=[25, 26, 28, 51] + [np.nan] * (len(starts) - 4),
                         rule=["R1"] * 4 + ["R0"] * (len(starts) - 4), dataset="x")
    after = mechanisms.starts_after_drops(fake)
    assert after["starts_after_drop"].item() == 3 and after["starts"].item() == 4  # 28 is past the window 25-27


def test_legacy_run():
    if not LEGACY.exists():
        print("  (skipped: the old seed-42 run isn't in sptd_code/results)")
        return
    run = load_run(LEGACY)
    assert (run.dataset, run.seed, run.epochs, run.per_epoch, run.aligned) == ("cifar10", 42, 100, 1, False)
    # The same files through config.json, as a new run would be read.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "cifar10_nntd_seed42_x_v3"
        folder.mkdir()
        for f in ("preds_val_epoch100_run0.pt", "preds_te_epoch100_run0.pt", "true_val.pt", "true_te.pt"):
            (folder / f).symlink_to(LEGACY / f)
        (folder / "config.json").write_text(json.dumps(
            {"dataset": "cifar10", "seed": 7, "epochs": 100, "schedule_interval": 25}))
        # The old run (no config.json) is listed only when asked for; finished runs always are.
        assert find_runs(tmp) == [folder] and LEGACY not in find_runs(LEGACY.parent)
        assert LEGACY in find_runs(LEGACY.parent, include_legacy=True)
        again = load_run(folder)
        assert again.seed == 7 and again.softmax_te is None
        np.testing.assert_array_equal(again.preds_te, run.preds_te)


def test_npz_round_trip():
    """A run saved with save_npz loads back identical, bit for bit, and find_runs lists the file."""
    run = synthetic_run(n=500)
    rng = np.random.RandomState(1)
    run.softmax_te = rng.dirichlet(np.ones(10), size=500).astype(np.float32)
    run.config = {"dataset": "synthetic", "seed": 0, "epochs": 20, "schedule_interval": 5, "lr": 0.01,
                  "dataset_path": "/disk/someone/sptd/datasets/", "results_path": "/disk/someone/sptd/results/run_v3/"}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic_seed0.npz"
        save_npz(run, path)
        again = load_run(path)
        assert run_differences(run, again) == [] and again.preds_te.dtype == np.int64
        # the file keeps no path of the machine that trained the run
        assert again.config["dataset_path"] == "datasets/" and again.config["results_path"] == "run_v3/"
        with np.load(path) as z:
            assert again.config["lr"] == 0.01 and "someone" not in str(z["meta"])
        assert find_runs(tmp) == [path]
        with np.load(path) as z:
            assert z["preds_te"].dtype == np.uint8  # 10 classes fit in one byte
        # 300 classes need two bytes; still lossless
        run.preds_te = run.preds_te + 290
        save_npz(run, path)
        assert run_differences(run, load_run(path)) == []
        changed = load_run(path)
        changed.preds_te[0, 0] += 1  # the check notices a single changed prediction
        assert run_differences(run, changed) == ["preds_te"]


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        print(name)
        fn()
    print(f"All {len(tests)} tests passed.")
