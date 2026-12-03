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

from sptd_analysis import rules
from sptd_analysis.data import Run, find_runs, load_run, map_indices
from sptd_analysis.metrics import exact_aurc, expected_errors, selective_accuracy
from sptd_analysis.pipeline import (analyze_run, chosen_on_validation, curves, start_curve, summarize,
                                    summarize_start_curve)
from sptd_analysis.selection import (Scorer, get_a_t, hamming_matrix, last_epochs, random_in,
                                     select_diverse, sptd_score, uniform_in)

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
        assert find_runs(tmp) == [folder] and find_runs(LEGACY.parent) == []
        assert find_runs(LEGACY.parent, include_legacy=True) == [LEGACY]
        again = load_run(folder)
        assert again.seed == 7 and again.softmax_te is None
        np.testing.assert_array_equal(again.preds_te, run.preds_te)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        print(name)
        fn()
    print(f"All {len(tests)} tests passed.")
