"""Budget sweep (Phase 7, task 7.2): how close SPTD gets to all its checkpoints with very few of them.

Pre-registered in docs/report/expectations_budget.md: the design and expectations B1-B7, committed in
55fe113 before any subset of more than 10 checkpoints was scored. "A few" means 20 or fewer, 50 at
most; the budgets up to 400 only show where the curves meet SPTD with all checkpoints.

For each run and budget k, four selections are scored on test with SPTD's weights:
    diverse after R0 10%         farthest-first from T-2 among the checkpoints from 10% of training on
    diverse after R4 >=70%       the same, from the first checkpoint that agrees with the final model
                                 on 70% of validation points
    evenly spaced over the run   k checkpoints evenly spaced from 0 to T-2 (run_pipeline.py: "uniform, whole run")
    evenly spaced after R0 10%   the same from the 10% start (run_pipeline.py: "uniform after start")
and three references: SPTD with all checkpoints, SPTD with all checkpoints from the 10% start on, and
Softmax Response (SR). Comparisons get 95% paired bootstrap intervals over test points: the resamples
of paired_bootstrap with seed 0, as in deep_analysis.py, each method scored on them once.

Task 5.3, Stanford Cars and Food-101 (docs/report/expectations_cars_food.md, committed in 5c8db01 before
their runs were trained), adds:
    diverse after R0 10% + anchors    the anchors (the first checkpoints whose validation predictions agree
    diverse after R4 >=70% + anchors  with the final model's on 25%, 50% and 75% of points), then diverse
                                      picks after the start until there are k in all (select_anchored);
                                      not defined below k = the number of anchors + 2
a fourth reference, SPTD with all checkpoints from the R4 >=70% start on (that start's floor, for N7 b),
and the comparisons of each anchored selection with its plain version (N7) and with SR (N8). The anchors
were chosen after seeing the 15 runs of Phases 4-5, so on those runs these rows are post hoc. A run gets
the budgets below its number of checkpoints T: Stanford Cars (T = 200) stops at k = 100.

Checks (the script stops if one fails): at k = 3, 5 and 10 the selections reproduce results.csv from
run_pipeline.py (same picks, same AURC); farthest-first's picks are nested in k; and on one comparison
per run the shared resamples give exactly paired_bootstrap's interval.

Usage, from the repository root:
    python experiments/analysis/budget_sweep.py [--results sptd_code/results] [--out experiments/analysis/output]
    python experiments/analysis/budget_sweep.py --report-only    # reprint the report, redraw the figure

Writes to <out>:
    budget_sweep.csv          one row per run, selection and k, and one per run for each reference: test
                              AURC and diagnostics (score-0 share and its error rate, distinct scores,
                              share of errors with a nonzero score, picks per learning-rate phase)
    budget_bootstrap.csv      the paired comparisons behind B3-B7, N7 and N8, per run and k
    budget_sweep.txt          the numbers behind B1-B7 (docs/report/results_vs_expectations_budget.md) and, for
                              Stanford Cars and Food-101, behind N2-N5, N7 (a, b) and N8
                              (docs/report/results_vs_expectations_cars_food.md)
    figures/budget_curve.png  test AURC over that of all checkpoints against k (deep_figures.budget_curve)
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from sptd_analysis.data import find_runs, load_run
from sptd_analysis.metrics import bootstrap_aurcs, exact_aurc, paired_bootstrap, paired_interval
from sptd_analysis.rules import agreement_with_final, default_settings
from sptd_analysis.selection import (Scorer, get_a_t, hamming_matrix, select_anchored, select_diverse, softmax_response,
                                     uniform_in)

REPO = Path(__file__).resolve().parents[2]
ORDER = ["cifar10", "cifar100", "svhn", "fashionmnist", "gtsrb", "food", "cars"]
NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN", "fashionmnist": "FashionMNIST", "gtsrb": "GTSRB",
         "food": "Food-101", "cars": "Stanford Cars"}
NEW = ("food", "cars")  # task 5.3: expectations N1-N8 in docs/report/expectations_cars_food.md
BUDGETS = (3, 5, 10, 15, 20, 30, 50, 100, 200, 400)  # a run gets those below its T (budgets_of)
FEW, AT_MOST = 20, 50  # "a few" checkpoints: 20 or fewer, 50 at most
CLOSE = 1.10  # close to all checkpoints: test AURC within 10% of theirs
DIV0, DIV4 = "diverse after R0 10%", "diverse after R4 >=70%"
EVEN, EVEN0 = "evenly spaced over the run", "evenly spaced after R0 10%"
SELECTIONS = (DIV0, DIV4, EVEN, EVEN0)  # the four of expectations_budget.md
DIV0A, DIV4A = "diverse after R0 10% + anchors", "diverse after R4 >=70% + anchors"  # task 5.3
ANCHORED = {DIV0: DIV0A, DIV4: DIV4A}
ALL_SELECTIONS = SELECTIONS + (DIV0A, DIV4A)
LABEL = {DIV0A: "diverse R0 10% + anchors", DIV4A: "diverse R4 >=70% + anchors"}  # shorter, for the tables
ALL, ALL0, SR = "SPTD, all checkpoints", "SPTD, all checkpoints after R0 10%", "Softmax Response"
ALL4 = "SPTD, all checkpoints after R4 >=70%"  # that start's floor (task 5.3, N7 b)
START_RULE = {DIV0: "R0 10%", DIV4: "R4 >=70%", EVEN0: "R0 10%",  # evenly spaced over the run starts at 0
              DIV0A: "R0 10%", DIV4A: "R4 >=70%"}
# B6 compares every selection with SR; for the anchored ones that is N8 of expectations_cars_food.md.
COMPARISONS = ([("B3", DIV0, EVEN), ("B4", DIV0, EVEN0), ("B5", DIV4, DIV0)] + [("B6", s, SR) for s in ALL_SELECTIONS]
               + [("N7", DIV0A, DIV0), ("N7", DIV4A, DIV4)])
PIPELINE = {DIV0: ("diverse", "R0", "10%"), DIV4: ("diverse", "R4", ">=70%"),
            EVEN: ("uniform, whole run", "", ""), EVEN0: ("uniform after start", "R0", "10%")}
# B2 in docs/report/expectations_budget.md: the smallest k within 10% of all checkpoints in every seed.
EXPECTED_KSTAR = {
    ("cifar10", DIV0): "100-200", ("cifar10", DIV4): "not reached", ("cifar10", EVEN): "200",
    ("cifar100", DIV0): "15-20", ("cifar100", DIV4): "50-100", ("cifar100", EVEN): "30-50",
    ("svhn", DIV0): "200-400", ("svhn", DIV4): "400", ("svhn", EVEN): "400",
    ("fashionmnist", DIV0): "200-400", ("fashionmnist", DIV4): "200-400", ("fashionmnist", EVEN): "not reached",
    ("gtsrb", DIV0): "above 50", ("gtsrb", DIV4): "20-50", ("gtsrb", EVEN): "no prediction",
    # N3 in docs/report/expectations_cars_food.md; "more" = more checkpoints than diverse after R0 10%, or not reached
    ("food", DIV0): "<= 20 (N3)", ("food", EVEN): "more (N3)", ("cars", DIV0): "<= 20 (N3)", ("cars", EVEN): "more (N3)",
}


# --------------------------------------------------------------------------- the sweep, one run at a time
def budgets_of(T):
    """The budgets of a run with T checkpoints: those below T. Stanford Cars' runs (T = 200) get k = 3-100
    (docs/report/expectations_cars_food.md, section 1); the other datasets get all ten."""
    return tuple(k for k in BUDGETS if k < T)


def select(name, k, T, start, a_val, dist, agreement=None):
    """The picks of one selection; None where an anchored one isn't defined."""
    if name in (DIV0A, DIV4A):
        return select_anchored(a_val, agreement, k, start, dist)
    if name in (DIV0, DIV4):
        return select_diverse(a_val, k, start, dist)
    return uniform_in(start, T - 2, k)


def sweep_run(job):
    """Every selection at every budget, and the references, on one run: (rows, comparisons, log line)."""
    path, n_boot = job
    t0 = time.time()
    run = load_run(path)
    T, y, final = run.T_val, run.true_te, run.preds_te[:, -1]
    wrong = final != y
    rules = {s.label: s for s in default_settings()}
    start = {name: int(rules[rule].start(run)) for name, rule in START_RULE.items()}
    start[EVEN] = 0
    a_val = get_a_t(run.preds_val)
    dist = hamming_matrix(a_val[:, :-1])  # the final checkpoint is never a candidate
    agreement = agreement_with_final(run.preds_val)  # for the anchors
    score = Scorer(run.preds_te)
    rows, boot, comps = [], {}, []

    def record(key, kind, first, idx, s, pred=final):
        name, k = key
        aurc = exact_aurc(y, pred, s)
        boot[key] = aurc, bootstrap_aurcs(y, pred, s, n_boot)
        row = dict(dataset=run.dataset, seed=run.seed, T=T, kind=kind, selection=name, k=k or 0, test_aurc=aurc)
        if idx is not None:
            idx = list(idx)
            phase = np.array([run.epoch_of(t) // run.schedule_interval for t in idx])
            zero = s == 0
            row.update(start=first, start_epoch=run.epoch_of(first), n_checkpoints=len(idx),
                       zero_share=zero.mean(), zero_error=wrong[zero].mean() if zero.any() else np.nan,
                       distinct_scores=len(np.unique(s)), errors_flagged=(s[wrong] > 0).mean(),
                       **{f"phase{p + 1}_share": float(np.mean(phase == p)) for p in range(4)},
                       first_pick_epoch=run.epoch_of(idx[0]), median_pick_epoch=float(np.median([run.epoch_of(t) for t in idx])),
                       checkpoints=" ".join(map(str, idx)) if kind == "selection" else "")
        rows.append(row)

    record((ALL, None), "reference", 0, range(run.T_te), score(range(run.T_te)))
    after = list(range(start[DIV0], T - 1))
    record((ALL0, None), "reference", start[DIV0], after, score(run.to_test(after)))
    pred_sr, s_sr = softmax_response(run.softmax_te)
    record((SR, None), "reference", 0, None, s_sr, pred=pred_sr)
    after4 = list(range(start[DIV4], T - 1))
    record((ALL4, None), "reference", start[DIV4], after4, score(run.to_test(after4)))
    for name in ALL_SELECTIONS:
        previous = []
        for k in budgets_of(T):
            idx = select(name, k, T, start[name], a_val, dist, agreement)
            if idx is None:  # an anchored selection needs room for its anchors and two diverse picks
                continue
            assert name in (EVEN, EVEN0) or set(previous) <= set(idx), f"{run.name}: {name} not nested at k={k}"
            previous = idx
            record((name, k), "selection", start[name], idx, score(run.to_test(idx)))

    def compare(expectation, k, a, b):
        (aurc_a, boot_a), (aurc_b, boot_b) = boot[a], boot[b]
        diff, lo, hi, p_better = paired_interval(aurc_a - aurc_b, boot_a, boot_b)
        comps.append(dict(dataset=run.dataset, seed=run.seed, expectation=expectation, k=k or 0, a=a[0], b=b[0],
                          diff=diff, lo=lo, hi=hi, p_better=p_better))

    for k in budgets_of(T):
        for expectation, a, b in COMPARISONS:
            other = (b, None) if b == SR else (b, k)
            if (a, k) in boot and other in boot:  # the anchored selections start at k = anchors + 2
                compare(expectation, k, (a, k), other)
    compare("B7", 0, (ALL0, None), (ALL, None))

    # The shared resamples must give exactly what paired_bootstrap gives (B3 at k = 3).
    s_a = score(run.to_test(select(DIV0, 3, T, start[DIV0], a_val, dist)))
    s_b = score(run.to_test(select(EVEN, 3, T, start[EVEN], a_val, dist)))
    expected = paired_bootstrap(y, final, s_a, final, s_b, n_boot=n_boot, seed=0)
    got = next(c for c in comps if c["expectation"] == "B3" and c["k"] == 3)
    assert np.array_equal([got["diff"], got["lo"], got["hi"], got["p_better"]], expected), f"{run.name}: bootstrap mismatch"
    return rows, comps, f"  {run.name}: {time.time() - t0:.0f} s"


def check_pipeline(sweep, out):
    """The selections at k = 3, 5, 10 and the references must equal results.csv from run_pipeline.py."""
    res = pd.read_csv(out / "results.csv").fillna({"rule": "", "setting": ""})
    pairs = [(name, k, *PIPELINE[name]) for name in SELECTIONS for k in (3, 5, 10)]
    pairs += [(ALL, None, ALL, "", ""), (SR, None, SR, "", "")]
    worst, n = 0.0, 0
    for name, k, method, rule, setting in pairs:
        mine = sweep[(sweep["selection"] == name) & ((sweep["k"] == k) if k else True)].set_index(["dataset", "seed"])
        theirs = res[(res["method"] == method) & (res["rule"] == rule) & (res["setting"] == setting)
                     & ((res["k"] == k) if k else True)].set_index(["dataset", "seed"])
        joined = mine.join(theirs, rsuffix="_pipeline", how="inner")
        assert len(joined) == len(mine) == len(theirs), f"{name} k={k}: {len(mine)} rows here, {len(theirs)} in results.csv"
        worst = max(worst, float((joined["test_aurc"] - joined["test_aurc_pipeline"]).abs().max()))
        if k:
            same = joined["checkpoints"].astype(str) == joined["checkpoints_pipeline"].astype(str)
            assert same.all(), f"{name} k={k}: different picks from results.csv"
        n += len(joined)
    assert worst < 1e-12, f"AURC differs from results.csv by {worst}"
    return (f"Check: the {n} rows at k = 3, 5, 10 and the two references in results.csv are reproduced "
            "(same picks; AURC equal to within 1e-12).")


# --------------------------------------------------------------------------- the report
class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(str(text))

    def section(self, title):
        self(f"\n{'=' * 110}\n{title}\n{'=' * 110}")


def datasets(df):
    return [d for d in ORDER if d in set(df["dataset"])] + sorted(set(df["dataset"]) - set(ORDER))


def line(label, cells, width=30, cell=8):
    return f"  {label:<{width}s}" + "".join(f"{c:>{cell}s}" for c in cells)


def add_ratio(sweep):
    """ratio = test AURC / that of SPTD with all checkpoints in the same run."""
    base = sweep[sweep["selection"] == ALL].set_index(["dataset", "seed"])["test_aurc"]
    key = pd.MultiIndex.from_arrays([sweep["dataset"], sweep["seed"]])
    return sweep.assign(ratio=sweep["test_aurc"].to_numpy() / base.reindex(key).to_numpy())


def symbol(rows):
    """Verdict of A against B over the seeds: < better in every seed, > worse in every seed, = otherwise;
    * when the 95% interval also excludes 0 in every seed (beyond noise)."""
    if (rows["diff"] < 0).all():
        return "<*" if (rows["hi"] < 0).all() else "<"
    if (rows["diff"] > 0).all():
        return ">*" if (rows["lo"] > 0).all() else ">"
    return "="


def report(sweep, boot, check):
    rep = Report()
    sweep = add_ratio(sweep)
    sel = sweep[sweep["kind"] == "selection"]
    n_seeds = sweep.groupby("dataset")["seed"].nunique()
    stats = sel.groupby(["dataset", "selection", "k"])["ratio"].agg(["mean", "min", "max", "count"])
    # A cell needs every seed: an anchored selection isn't defined below k = its number of anchors + 2.
    stats = stats[stats["count"].to_numpy() == n_seeds.reindex(stats.index.get_level_values("dataset")).to_numpy()]
    short = (sel["n_checkpoints"] < sel["k"]).groupby([sel["dataset"], sel["selection"], sel["k"]]).any()
    ref = sweep[sweep["kind"] == "reference"].set_index(["dataset", "selection", "seed"]).sort_index()
    ds = datasets(sweep)
    new = [d for d in ds if d in NEW]
    shown = [s for s in ALL_SELECTIONS if (sel["selection"] == s).any()]  # tables saved before task 5.3 lack two
    anchored = [s for s in (DIV0A, DIV4A) if s in shown]

    def has(d, s, k):
        return (d, s, k) in stats.index

    def cell(d, s, k, col):
        """'-' where the selection isn't defined; a dagger where the start left fewer than k candidates in a seed."""
        if not has(d, s, k):
            return "-"
        return f"{stats.loc[(d, s, k), col]:.2f}" + ("\u2020" if short.get((d, s, k), False) else "")

    n_runs = sweep[["dataset", "seed"]].drop_duplicates().shape[0]
    rep(f"Budget sweep on {n_runs} runs ({', '.join(NAMES.get(d, d) for d in ds)}); budgets k = {', '.join(map(str, BUDGETS))}.")
    rep("Expectations: docs/report/expectations_budget.md (committed in 55fe113, before this ran).")
    if new:
        rep(f"{' and '.join(NAMES[d] for d in new)}: docs/report/expectations_cars_food.md (committed in 5c8db01, before "
            "their runs were trained).")
    rep(check)
    rep("ratio = test AURC / that of SPTD with all checkpoints in the same run (1.00 = as good as all checkpoints).")
    rep(f"'A few' = {FEW} or fewer, {AT_MOST} at most; close = ratio <= {CLOSE:.2f}. 'Evenly spaced over the run' includes")
    rep("checkpoint 0, whose weight is 0, so it uses k - 1 checkpoints that count.")
    for d in ds:
        T = int(sel[sel["dataset"] == d]["T"].iloc[0])
        if budgets_of(T) != BUDGETS:
            rep(f"{NAMES.get(d, d)} has T = {T} checkpoints per run, so its budgets stop at k = {budgets_of(T)[-1]}"
                + ("; 30 and 50 are reported, but not counted as a few (expectations_cars_food.md, section 1)." if d == "cars" else "."))
    if anchored:
        rep("'+ anchors' (task 5.3): the first checkpoints whose validation predictions agree with the final model's on 25%, 50%")
        rep("and 75% of points, then diverse picks after the start, k checkpoints in all; not defined below k = anchors + 2.")
        rep("Chosen after seeing the 15 runs of Phases 4-5 (expectations_cars_food.md, section 2): on those runs, post hoc.")
    if short.any():
        rep("\u2020 = in some seed, the start left fewer than k candidates, and the selection took all of them.")

    rep.section("1. Main result: test AURC / all checkpoints at each k (mean of 3 seeds, then the worst seed)")
    for d in ds:
        r = ref.loc[d]
        per_seed = lambda name, f="{:.2f}": " / ".join(f.format(v) for v in r.loc[name].sort_index()["ratio"])
        aurc_all = " / ".join(f"{v * 1000:.1f}" for v in r.loc[ALL].sort_index()["test_aurc"])
        rep(f"\n{NAMES.get(d, d)}: T = {int(sel[sel['dataset'] == d]['T'].iloc[0])}; all checkpoints: AURC x1000 = {aurc_all} "
            f"(seeds {', '.join(map(str, sorted(r.loc[ALL].index)))})")
        rep(f"  SR: {per_seed(SR)};  all checkpoints after R0 10%: {per_seed(ALL0, '{:.3f}')}")
        if ALL4 in r.index.get_level_values("selection"):
            rep(f"  all checkpoints after R4 >=70%: {per_seed(ALL4, '{:.3f}')}")
        rep(line("k", [str(k) for k in BUDGETS]))
        for col, title in (("mean", "mean of seeds"), ("max", "worst seed")):
            rep(f"  {title}:")
            for s in shown:
                rep(line(LABEL.get(s, s), [cell(d, s, k, col) for k in BUDGETS]))

    rep.section(f"2. How many it takes (B2), and the answer at k <= {FEW} and k <= {AT_MOST}")
    rep("k* = smallest budget within 10% of all checkpoints in every seed; 'mean' = smallest budget whose mean")
    rep("is within 10%; 'stays' = every larger budget stays within 10% in every seed.")
    if new:
        rep("For Stanford Cars and Food-101, 'expected' is N3: '<= 20' for diverse after R0 10%; 'more' for evenly spaced over")
        rep("the run (more checkpoints than diverse after R0 10%, or not reached).")
    rep(line("", ["k*", "stays", "mean", "expected"], width=44, cell=13))
    kstar = {}
    for d in ds:
        for s in shown:
            ks = [k for k in BUDGETS if has(d, s, k)]
            if not ks:
                continue
            st = stats.loc[(d, s)]
            ok = [k for k in ks if st.loc[k, "max"] <= CLOSE]
            ok_mean = [k for k in ks if st.loc[k, "mean"] <= CLOSE]
            kstar[d, s] = ok[0] if ok else None
            stays = "-" if not ok else ("yes" if all(st.loc[k, "max"] <= CLOSE for k in ks if k >= ok[0]) else "no")
            rep(line(f"{NAMES.get(d, d)}, {LABEL.get(s, s)}", [str(ok[0]) if ok else "not reached", stays,
                                                                str(ok_mean[0]) if ok_mean else "not reached",
                                                                EXPECTED_KSTAR.get((d, s), "")], width=44, cell=13))
    for budget in (FEW, AT_MOST):
        rep(f"\nWithin 10% of all checkpoints in every seed with k <= {budget}:")
        for d in ds:
            hits = [f"{s} (k = {kstar[d, s]})" for s in SELECTIONS if kstar.get((d, s)) is not None and kstar[d, s] <= budget]
            rep(f"  {NAMES.get(d, d):13s} {'; '.join(hits) if hits else 'none'}")
    rep("\nBest selection (lowest mean ratio) at small budgets:")
    for d in ds:
        cells = []
        for k in (10, FEW, AT_MOST):
            best = min(SELECTIONS, key=lambda s: stats.loc[(d, s, k), "mean"])
            cells.append(f"k={k}: {best} {stats.loc[(d, best, k), 'mean']:.2f}")
        rep(f"  {NAMES.get(d, d):13s} " + "; ".join(cells))

    rep.section("3. B1: more checkpoints help (mean ratio at k = 10 and 400; budgets where it did not go down)")
    for d in ds:
        if not has(d, DIV0, 400):
            rep(f"  ({NAMES.get(d, d)}: its largest budget instead of 400)")
    for d in ds:
        for s in SELECTIONS:
            ks = [k for k in BUDGETS if has(d, s, k)]
            m, top = stats.loc[(d, s), "mean"], ks[-1]
            up = [f"{a}->{b} ({(m[b] / m[a] - 1) * 100:+.1f}%)" for a, b in zip(ks, ks[1:]) if m[b] >= m[a]]
            rep(f"  {NAMES.get(d, d):13s} {s:28s} k=10 {m[10]:.2f}  k={top} {m[top]:.2f}  lower: {'yes' if m[top] < m[10] else 'NO'}"
                f";  not lower at: {', '.join(up) if up else 'none'}")

    def comparison(expectation, a, b, title):
        rep.section(title)
        rep("Cell: mean ratio of A over mean ratio of B (below 1: A better on average); < better in every seed,")
        rep("> worse in every seed, = neither; * also beyond noise (95% paired bootstrap interval excludes 0 in every seed).")
        rep(line("k", [str(k) for k in BUDGETS], cell=9))
        for d in ds:
            cells = []
            for k in BUDGETS:
                if not has(d, a, k) or (b != SR and not has(d, b, k)):
                    cells.append("-")
                    continue
                rows = boot[(boot["expectation"] == expectation) & (boot["a"] == a) & (boot["b"] == b)
                            & (boot["dataset"] == d) & (boot["k"] == k)]
                b_mean = ref.loc[(d, SR), "ratio"].mean() if b == SR else stats.loc[(d, b, k), "mean"]
                cells.append(f"{stats.loc[(d, a, k), 'mean'] / b_mean:.2f}{symbol(rows)}")
            rep(line(NAMES.get(d, d), cells, cell=9))

    comparison("B3", DIV0, EVEN, f"4. B3: A = {DIV0}, B = {EVEN}")
    comparison("B4", DIV0, EVEN0, f"5. B4: A = {DIV0}, B = {EVEN0}")
    comparison("B5", DIV4, DIV0, f"6. B5: A = {DIV4}, B = {DIV0}")
    rep("\nB5, the gap between the two starts (|mean ratio R4 / mean ratio R0 - 1|) at k = 10 and 400:")
    for d in ds:
        top = [k for k in BUDGETS if has(d, DIV4, k) and has(d, DIV0, k)][-1]
        g = {k: stats.loc[(d, DIV4, k), "mean"] / stats.loc[(d, DIV0, k), "mean"] - 1 for k in (10, top)}
        rep(f"  {NAMES.get(d, d):13s} k=10 {g[10] * 100:+.1f}%   k={top} {g[top] * 100:+.1f}%   smaller at {top}: "
            f"{'yes' if abs(g[top]) < abs(g[10]) else 'NO'}")
    for i, s in enumerate(shown):
        title = "B6" if s in SELECTIONS else "N8 for Food-101 (task 5.3; post hoc on the 15 runs)"
        comparison("B6", s, SR, f"7{'abcdef'[i]}. {title}: A = {s}, B = SR (one forward pass)")
    rep(f"\nBetter than SR in every seed at some k <= {FEW} (N8 expects none on Food-101):")
    for d in ds:
        hits = []
        for s in shown:
            rows = boot[(boot["expectation"] == "B6") & (boot["a"] == s) & (boot["dataset"] == d)]
            better = [k for k in BUDGETS if k <= FEW and has(d, s, k) and (rows[rows["k"] == k]["diff"] < 0).all()]
            if better:
                hits.append(f"{LABEL.get(s, s)} at k = {', '.join(map(str, better))}")
        rep(f"  {NAMES.get(d, d):13s} {'; '.join(hits) if hits else 'none'}")

    rep.section("8. B7: SPTD with all checkpoints after R0 10%, against all checkpoints")
    for d in ds:
        r7 = boot[(boot["expectation"] == "B7") & (boot["dataset"] == d)].sort_values("seed")
        ratio = ref.loc[(d, ALL0)].sort_index()["ratio"]
        flag_all = ref.loc[(d, ALL)].sort_index()["errors_flagged"]
        flag_after = ref.loc[(d, ALL0)].sort_index()["errors_flagged"]
        zero_all = ref.loc[(d, ALL)].sort_index()["zero_share"]
        zero_after = ref.loc[(d, ALL0)].sort_index()["zero_share"]
        rep(f"  {NAMES.get(d, d):13s} ratio per seed {' / '.join(f'{v:.3f}' for v in ratio)}  verdict {symbol(r7)} "
            f"(diff x1000 {' / '.join(f'{v * 1000:+.2f} [{lo * 1000:+.2f}, {hi * 1000:+.2f}]' for v, lo, hi in zip(r7['diff'], r7['lo'], r7['hi']))})")
        rep(f"  {'':13s} errors with a nonzero score: all {' / '.join(f'{v:.1%}' for v in flag_all)}, "
            f"after R0 10% {' / '.join(f'{v:.1%}' for v in flag_after)};  test points at score 0: all "
            f"{' / '.join(f'{v:.1%}' for v in zero_all)}, after R0 10% {' / '.join(f'{v:.1%}' for v in zero_after)}")
    if "gtsrb" in ds:
        rep("\n  GTSRB, the consequences B7 names:")
        ev = sel[(sel["dataset"] == "gtsrb") & (sel["selection"] == EVEN)].pivot(index="seed", columns="k", values="ratio")
        rep(f"    {EVEN}: ratio per seed at k=10 {' / '.join(f'{v:.2f}' for v in ev[10])}; "
            f"k=20 {' / '.join(f'{v:.2f}' for v in ev[20])}; k=50 {' / '.join(f'{v:.2f}' for v in ev[50])}; "
            f"mean at 50 / mean at 10 = {ev[50].mean() / ev[10].mean():.2f} (expected below 0.5)")
        dv = stats.loc[("gtsrb", DIV0)]
        rep(f"    {DIV0}: lowest mean ratio {dv['mean'].min():.2f} (k = {dv['mean'].idxmin()}), lowest worst-seed ratio "
            f"{dv['max'].min():.2f} (k = {dv['max'].idxmin()}); within 10% in every seed at some k: "
            f"{'yes' if (dv['max'] <= CLOSE).any() else 'no'}")

    rep.section("9. Diagnostics, with no prediction attached (means over seeds)")
    rep("zero = share of test points at score 0, their error rate; distinct = number of distinct scores; flagged = share")
    rep("of the final model's test errors with a nonzero score; phase 1-4 = share of picks in each learning-rate phase.")
    cols = ["zero_share", "zero_error", "distinct_scores", "errors_flagged", "phase1_share", "phase2_share",
            "phase3_share", "phase4_share", "first_pick_epoch", "median_pick_epoch"]
    header = ["zero", "err@0", "distinct", "flagged", "phase1", "phase2", "phase3", "phase4", "first", "median"]
    rep(line("", header, width=40, cell=9))
    for d in ds:
        rep(f"  {NAMES.get(d, d)}")
        x = sweep[sweep["dataset"] == d]
        for name in (ALL, ALL0, ALL4):
            if (x["selection"] == name).any():
                m = x[x["selection"] == name][cols].mean()
                rep(line(f"  {name}", fmt(m), width=40, cell=9))
        for s in shown:
            for k in (3, 10, 20, 50, 100, 400):
                if has(d, s, k):
                    m = x[(x["selection"] == s) & (x["k"] == k)][cols].mean()
                    rep(line(f"  {LABEL.get(s, s)}, k={k}", fmt(m), width=40, cell=9))

    if anchored and (boot["expectation"] == "N7").any():
        rep.section("10. N7 (a) and (b): each diverse selection with the anchors, against the same selection without them")
        rep("Task 5.3: on Stanford Cars and Food-101 this tests N7; on the 15 runs of Phases 4-5, where the anchors were chosen,")
        rep("it is post hoc. Cell: mean ratio with the anchors over mean ratio without (above 1: the anchors cost); < better in")
        rep("every seed, > worse in every seed, = neither; * also beyond noise. floor = SPTD with all checkpoints after the start.")
        rep("(a) expects at most 1.05 at k = 10, 20 and 50. (b), at k = 20 and 50: better in every seed where the floor is above")
        rep("1.10 in every seed; between 0.95 and 1.05 where it is below 1.05 in every seed; no prediction otherwise.")
        ks = [k for k in BUDGETS if k >= 5]
        rep(line("k", [str(k) for k in ks], width=44, cell=9))
        for d in ds:
            for plain, floor_ref in ((DIV0, ALL0), (DIV4, ALL4)):
                anch = ANCHORED[plain]
                if anch not in anchored or floor_ref not in ref.loc[d].index.get_level_values("selection"):
                    continue
                cells, value, sign = [], {}, {}
                for k in ks:
                    if not (has(d, anch, k) and has(d, plain, k)):
                        cells.append("-")
                        continue
                    rows = boot[(boot["expectation"] == "N7") & (boot["a"] == anch) & (boot["dataset"] == d) & (boot["k"] == k)]
                    value[k] = stats.loc[(d, anch, k), "mean"] / stats.loc[(d, plain, k), "mean"]
                    sign[k] = symbol(rows)
                    cells.append(f"{value[k]:.2f}{sign[k]}")
                rep(line(f"{NAMES.get(d, d)}, {LABEL[anch]}", cells, width=44, cell=9))
                floors = ref.loc[(d, floor_ref)].sort_index()["ratio"]
                a = [value[k] for k in (10, 20, 50) if k in value]
                b = [k for k in (20, 50) if k in value]
                if (floors > 1.10).all():
                    kind, holds = "above 1.10 in every seed", all(sign[k].startswith("<") for k in b)
                elif (floors < 1.05).all():
                    kind, holds = "below 1.05 in every seed", all(abs(value[k] - 1) <= 0.05 for k in b)
                else:
                    kind, holds = "in between", None
                rep(f"  {'':44s}floor {' / '.join(f'{v:.3f}' for v in floors)} ({kind}); (a) largest at k = 10, 20, 50: "
                    f"{max(a):.3f} ({'holds' if max(a) <= 1.05 else 'FAILS'}); (b) "
                    + ("no prediction" if holds is None else "holds" if holds else "FAILS"))
    return rep


def fmt(m):
    pct = lambda v: "-" if pd.isna(v) else f"{v * 100:.1f}%"
    return [pct(m["zero_share"]), pct(m["zero_error"]), f"{m['distinct_scores']:.0f}", pct(m["errors_flagged"]),
            pct(m["phase1_share"]), pct(m["phase2_share"]), pct(m["phase3_share"]), pct(m["phase4_share"]),
            f"{m['first_pick_epoch']:.1f}", f"{m['median_pick_epoch']:.1f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"))
    parser.add_argument("--out", default=str(REPO / "experiments" / "analysis" / "output"))
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--jobs", type=int, default=min(15, os.cpu_count() or 1))
    parser.add_argument("--report-only", action="store_true", help="reprint the report and redraw the figure from the saved tables")
    args = parser.parse_args()
    out = Path(args.out)
    if args.report_only:
        sweep, boot = pd.read_csv(out / "budget_sweep.csv"), pd.read_csv(out / "budget_bootstrap.csv")
    else:
        runs = find_runs(args.results)
        if not runs:
            raise SystemExit(f"no finished runs in {args.results}")
        print(f"{len(runs)} runs; {args.jobs} processes; {args.boot} bootstrap resamples")
        with Pool(args.jobs) as pool:
            parts = pool.map(sweep_run, [(p, args.boot) for p in runs])
        for _, _, log in parts:
            print(log)
        sweep = pd.DataFrame([r for rows, _, _ in parts for r in rows])
        boot = pd.DataFrame([c for _, comps, _ in parts for c in comps])
    check = check_pipeline(sweep, out)
    if not args.report_only:
        sweep.to_csv(out / "budget_sweep.csv", index=False)
        boot.to_csv(out / "budget_bootstrap.csv", index=False)
    pd.set_option("display.width", 250)
    rep = report(sweep, boot, check)
    (out / "budget_sweep.txt").write_text("\n".join(rep.lines) + "\n")

    import matplotlib.pyplot as plt
    from deep_figures import budget_curve
    plt.switch_backend("Agg")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig = budget_curve(out)
    fig.savefig(out / "figures" / "budget_curve.png")
    plt.close(fig)
    print(f"\nWrote budget_sweep.csv, budget_bootstrap.csv, budget_sweep.txt and figures/budget_curve.png in {out}")


if __name__ == "__main__":
    main()
