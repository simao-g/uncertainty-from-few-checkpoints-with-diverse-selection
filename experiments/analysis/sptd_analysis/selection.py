"""SPTD scores, Softmax Response, and ways to choose which checkpoints SPTD uses.

Checkpoint indices are validation indices unless a name says otherwise; Run.to_test maps them to
test. All selection methods leave out the last checkpoint T-1: it is the final model, which SPTD
compares every checkpoint with, so it never disagrees and adds nothing to the score.
"""
import numpy as np

WEIGHT_K = 3  # SPTD weighting exponent (main.py --nntd-k; the notebook and the cluster runs use 3)


def get_a_t(preds):
    """a_t[i, t] = 1 if checkpoint t disagrees with the final prediction for point i."""
    return (preds != preds[:, -1:]).astype(np.float32)


def sptd_score(preds, idx, weight_k=WEIGHT_K):
    """SPTD sum score using only checkpoints idx: sum over t in idx of (t / (T-1))^k * a_t."""
    T = preds.shape[1]
    w = np.linspace(0, 1, T).astype(np.float32) ** weight_k
    idx = np.asarray(sorted(idx), dtype=int)
    return (get_a_t(preds)[:, idx] * w[idx]).sum(1).astype(np.float32)


class Scorer:
    """sptd_score for many checkpoint sets on the same predictions, with a_t and the weights computed once."""

    def __init__(self, preds, weight_k=WEIGHT_K):
        T = preds.shape[1]
        self.weights = np.linspace(0, 1, T).astype(np.float32) ** weight_k
        self.weighted = get_a_t(preds) * self.weights

    def __call__(self, idx):
        idx = np.asarray(sorted(idx), dtype=int)
        return self.weighted[:, idx].sum(1).astype(np.float32)


def softmax_response(softmax):
    """Softmax Response: the final model's prediction and the sum of the other classes' probabilities.

    That sum equals 1 - max p, but computed without the cancellation that ties many points in
    float32 (task 1.5).
    """
    pred = softmax.argmax(1)
    others = softmax.copy()
    others[np.arange(len(others)), pred] = 0
    return pred, others.sum(1)


# --------------------------------------------------------------------------- selection
def hamming_matrix(a_t):
    """D[s, t] = number of points on which checkpoints s and t differ in their disagreement flag a_t."""
    a = a_t.astype(np.float64)
    ones = a.sum(0)
    inner = a.T @ a
    return np.rint(ones[:, None] + ones[None, :] - 2 * inner)


def select_diverse(a_t, k, start, dist=None):
    """Farthest-first selection among checkpoints start, ..., T-2 (the notebook's method).

    Starts from the last candidate, T-2, then repeatedly adds the candidate whose smallest
    Hamming distance to the ones already chosen is largest. `dist` is hamming_matrix(a_t), to
    reuse between calls.
    """
    T = a_t.shape[1]
    candidates = list(range(start, T - 1))
    if k >= len(candidates):
        return candidates
    if dist is None:
        dist = hamming_matrix(a_t[:, candidates])
    else:
        dist = dist[np.ix_(candidates, candidates)]
    selected = [len(candidates) - 1]
    remaining = list(range(len(candidates) - 1))
    while len(selected) < k:
        min_dist = dist[np.ix_(remaining, selected)].min(1)
        best = remaining[int(np.argmax(min_dist))]
        selected.append(best)
        remaining.remove(best)
    return sorted(candidates[i] for i in selected)


ANCHOR_LEVELS = (0.25, 0.5, 0.75)  # agreement levels of the anchors (task 5.3; budget_posthoc.py, check 5)


def anchors(agreement, levels=ANCHOR_LEVELS):
    """For each level, the first checkpoint from 1 on whose validation predictions agree with the final
    model's on at least that share of points (agreement_with_final in rules.py); without repeats.
    Checkpoint 0 is left out: its weight in SPTD's score is 0."""
    out = []
    for level in levels:
        hits = np.flatnonzero(agreement[1:] >= level)
        if len(hits) and int(hits[0]) + 1 not in out:
            out.append(int(hits[0]) + 1)
    return out


def select_anchored(a_t, agreement, k, start, dist=None, levels=ANCHOR_LEVELS):
    """Diverse selection after `start`, keeping the first checkpoints whatever the start (task 5.3).

    The anchors (see anchors) come first; then diverse selection's picks after `start`, in farthest-
    first order, until there are k distinct checkpoints. So T-2 is always in, and the selection is
    nested in k. Returns None if k leaves no room for T-2 and one more diverse pick next to the anchors.
    Chosen after seeing the 15 runs of Phases 4-5 (docs/report/expectations_cars_food.md, section 2).
    """
    keep = anchors(agreement, levels)
    if k < len(keep) + 2:
        return None
    n_candidates = a_t.shape[1] - 1 - start
    m = k - len(keep)
    while True:
        idx = sorted(set(keep) | set(select_diverse(a_t, m, start, dist)))
        if len(idx) >= k or m >= n_candidates:
            return idx
        m += 1


def uniform_in(start, end, k):
    """k evenly spaced checkpoints from start to end, both included (fewer if the range is short)."""
    return sorted(set(np.round(np.linspace(start, end, k)).astype(int).tolist()))


def random_in(rng, start, T, k, end=None):
    """Like diverse selection's draw, but random: checkpoint T-2 plus k-1 others from start, ..., T-3,
    or only from start, ..., end-1 if end is given (the window control of hypothesis H3 in
    docs/report/expectations.md)."""
    pool = np.arange(start, T - 2 if end is None else min(end, T - 2))
    if k - 1 >= len(pool):
        return sorted(pool.tolist() + [T - 2])
    return sorted(rng.choice(pool, k - 1, replace=False).tolist() + [T - 2])


def last_epochs(T, per_epoch, k):
    """The checkpoints 1, 2, ..., k epochs before the final model."""
    return sorted(T - 1 - (j + 1) * per_epoch for j in range(k) if T - 1 - (j + 1) * per_epoch >= 0)


def uniform_notebook(T, k):
    """The notebook's uniform selection: every (T // k)-th checkpoint from 0."""
    step = max(1, T // k)
    idx = list(range(0, T, step))[:k]
    if len(idx) < k:
        idx = sorted(set(idx) | {T - 1})
    return sorted(idx)[:k]


def random_notebook(T, k, seed=0):
    """The notebook's random selection: k checkpoints from 0, ..., T-2."""
    return sorted(np.random.RandomState(seed).choice(T - 1, size=k, replace=False).tolist())
