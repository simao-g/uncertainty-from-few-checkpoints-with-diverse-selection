"""Selective-classification metrics (definitions in technical_notes.md, section 3).

Scores are uncertainty scores: points are accepted from the lowest score up.
"""
import numpy as np

trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2.x / 1.x


def expected_errors(labels, predictions, scores):
    """Expected number of errors among the m lowest-score points, for m = 1, ..., n.

    Ties count as broken at random, so a partially accepted tied group contributes its
    average error rate.
    """
    order = np.argsort(scores, kind="stable")
    errors = (predictions != labels)[order].astype(float)
    _, start, counts = np.unique(scores[order], return_index=True, return_counts=True)
    group_errors = np.add.reduceat(errors, start)
    errors_before = np.concatenate([[0], np.cumsum(group_errors)[:-1]])
    m = np.arange(1, len(scores) + 1)  # number of accepted points
    g = np.searchsorted(start, m - 1, side="right") - 1  # tie group of the m-th accepted point
    return errors_before[g] + (m - start[g]) * group_errors[g] / counts[g]


def exact_aurc(labels, predictions, scores):
    """Exact AURC: mean selective risk over coverages 1/n, 2/n, ..., 1, with no threshold grid."""
    errors = expected_errors(labels, predictions, scores)
    return float(np.mean(errors / np.arange(1, len(scores) + 1)))


def selective_accuracy(labels, predictions, scores, coverages):
    """Accuracy on the round(c * n) lowest-score points, for each coverage c (the metric of the paper's Table 1)."""
    errors = expected_errors(labels, predictions, scores)
    n = len(scores)
    accepted = [max(1, int(round(c * n))) for c in coverages]
    return np.array([1 - errors[m - 1] / m for m in accepted])


def paired_bootstrap(labels, pred_a, scores_a, pred_b, scores_b, n_boot=1000, seed=0):
    """Exact AURC difference A - B with a 95% percentile interval from a paired bootstrap.

    Each resample draws n test points with replacement and recomputes both AURCs on it, so the
    interval reflects test-set sampling only (not training randomness). Returns the observed
    difference, the interval bounds, and the share of resamples in which A is better (lower).
    """
    rng = np.random.RandomState(seed)
    n = len(labels)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.randint(0, n, n)
        diffs[i] = (exact_aurc(labels[rows], pred_a[rows], scores_a[rows])
                    - exact_aurc(labels[rows], pred_b[rows], scores_b[rows]))
    observed = exact_aurc(labels, pred_a, scores_a) - exact_aurc(labels, pred_b, scores_b)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return observed, low, high, float(np.mean(diffs < 0))


def bootstrap_aurcs(labels, predictions, scores, n_boot=1000, seed=0):
    """Exact AURC of one method on each of n_boot bootstrap resamples of the test points.

    With the same seed, the resamples are the ones paired_bootstrap draws. So paired_interval on two
    methods' arrays gives exactly paired_bootstrap's result, and a method compared with several
    others is scored on the resamples only once.
    """
    rng = np.random.RandomState(seed)
    n = len(labels)
    aurcs = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.randint(0, n, n)
        aurcs[i] = exact_aurc(labels[rows], predictions[rows], scores[rows])
    return aurcs


def paired_interval(observed, boot_a, boot_b):
    """paired_bootstrap's summary from two methods' bootstrap_aurcs (same seed): the observed AURC
    difference A - B, its 95% percentile interval, and the share of resamples in which A is better."""
    diffs = boot_a - boot_b
    low, high = np.percentile(diffs, [2.5, 97.5])
    return observed, low, high, float(np.mean(diffs < 0))


def grid_aurc(labels, predictions, scores):
    """The notebook's AURC (101-point coverage grid over 100000 thresholds). Kept only to reproduce
    Phase 1 numbers: it can't resolve coverages below the share of points with the lowest score."""
    s = scores.astype(np.float32)
    thresholds = np.linspace(0.0, float(s.max()), 100000).astype(np.float32)
    correct = predictions == labels
    order = np.argsort(s, kind="stable")
    sorted_s = s[order]
    cum_correct = np.concatenate([[0], np.cumsum(correct[order])])
    n = np.searchsorted(sorted_s, thresholds, side="right")
    coverage = (n / len(s)).astype(np.float32)
    accuracy = np.where(n == 0, 1.0, cum_correct[n] / np.maximum(n, 1)).astype(np.float32)
    grid = np.linspace(0, 1, 101)
    idx = [int(np.argmin(np.abs(coverage - np.float32(c)))) for c in grid]
    return float(trapezoid(1 - accuracy[idx], grid))
