"""Sanity checks for the diverse checkpoint selection (NumPy only, no PyTorch needed).

Reproduces the AURC numbers in diverse_checkpoint_selection.ipynb, then adds the
control baselines and the score-resolution (ties) analysis summarised in
docs/next_steps.md.

Usage, from the repository root (by default it reads the seed-42 run):
    python experiments/analysis/sanity_checks.py
    python experiments/analysis/sanity_checks.py --results sptd_code/results/<run_folder>/ --epochs 100

Runtime: roughly 1-2 minutes on a laptop CPU.
"""
import argparse
import collections
import pickle
import zipfile
from pathlib import Path

import numpy as np

trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2.x / 1.x

K_VALUES = [3, 5, 8, 10]
N_DRAWS = 300  # draws per random baseline
WEIGHT_K = 3  # SPTD weighting exponent used in the notebook (args.nntd_k)
WINDOW = np.arange(10, 25)  # epochs 10-24: after the 10% warmup cut, before the first LR drop

# --------------------------------------------------------------------------- loading
_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name):
        self.dtype = _DTYPES[name]


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    if len(size) == 0:
        return storage[offset].copy()
    return np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=[s * storage.itemsize for s in stride]
    ).copy()


def load_pt(path):
    """Read a tensor saved with torch.save, without importing torch.

    Uses a restricted unpickler that only allows the few torch globals a plain
    tensor needs, so it cannot run arbitrary code from the file.
    """
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if module == "torch" and name in _DTYPES:
                return _StorageType(name)
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _location, _numel = pid
            return np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=storage_type.dtype)

    return _Unpickler(z.open(f"{prefix}/data.pkl")).load()


# --------------------------------------------------------------------------- notebook logic, ported
def get_a_t(preds):
    """a_t[i, t] = 1 if checkpoint t disagrees with the final prediction for point i."""
    return (preds != preds[:, -1:]).astype(np.float32)


def sptd_score(preds, idx, weight_k=WEIGHT_K):
    """SPTD sum score restricted to checkpoint indices `idx` (same as the notebook)."""
    T = preds.shape[1]
    w = np.linspace(0, 1, T).astype(np.float32) ** weight_k
    idx = np.asarray(sorted(idx), dtype=int)
    return (get_a_t(preds)[:, idx] * w[idx]).sum(1).astype(np.float32)


def aurc(labels, predictions, scores):
    """Same computation as the notebook's accuracy_coverage_aurc (101-point coverage grid)."""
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


def expected_errors(labels, predictions, scores):
    """Expected number of errors among the m lowest-score points, for m = 1, ..., n.

    Points are accepted from the lowest score up. Ties count as broken at random, so a
    partially accepted tied group contributes its average error rate.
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
    """Exact AURC: mean selective risk over coverages 1/n, 2/n, ..., 1, with no threshold grid.

    Unlike `aurc`, this resolves scores of any size. Ties count as broken at random.
    """
    errors = expected_errors(labels, predictions, scores)
    return float(np.mean(errors / np.arange(1, len(scores) + 1)))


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


def selective_accuracy(labels, predictions, scores, coverages):
    """Accuracy on the round(c * n) lowest-score points, for each coverage c (the paper's Table 1 metric).

    Ties count as broken at random, as in `exact_aurc`.
    """
    errors = expected_errors(labels, predictions, scores)
    n = len(scores)
    accepted = [max(1, int(round(c * n))) for c in coverages]
    return np.array([1 - errors[m - 1] / m for m in accepted])


def select_diverse(a_t, k, warmup_frac=0.1):
    """Greedy farthest-first selection from the notebook (starts at the last non-trivial checkpoint)."""
    T = a_t.shape[1]
    candidates = list(range(int(warmup_frac * T), T - 1))
    if k >= len(candidates):
        return candidates
    cols = a_t[:, candidates].T.astype(bool)
    dist = np.stack([(cols[i] != cols).sum(1) for i in range(len(candidates))]).astype(np.float32)
    selected = [len(candidates) - 1]
    remaining = list(range(len(candidates) - 1))
    while len(selected) < k:
        min_dist = dist[np.ix_(remaining, selected)].min(1)
        best = remaining[int(np.argmax(min_dist))]
        selected.append(best)
        remaining.remove(best)
    return sorted(candidates[i] for i in selected)


def map_indices(idx, T_source, T_target):
    """Map checkpoint indices between tensors by relative position in training."""
    out = []
    for i in idx:
        m = round(i / (T_source - 1) * (T_target - 1))
        if m not in out:
            out.append(m)
    return sorted(out)


def uniform_notebook(T, k):
    step = max(1, T // k)
    idx = list(range(0, T, step))[:k]
    if len(idx) < k:
        idx = sorted(set(idx) | {T - 1})
    return sorted(idx)[:k]


def random_notebook(T, k, seed=0):
    return sorted(np.random.RandomState(seed).choice(T - 1, size=k, replace=False).tolist())


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    repo_root = Path(__file__).resolve().parents[2]
    default_results = repo_root / "sptd_code" / "results" / "cifar10_nntd_seed42_epsiloninf"
    parser.add_argument("--results", default=str(default_results), help="run folder with preds_*.pt and true_*.pt")
    parser.add_argument("--epochs", type=int, default=100, help="epoch count in the preds_* file names")
    args = parser.parse_args()

    run = Path(args.results)
    preds_val = load_pt(run / f"preds_val_epoch{args.epochs}_run0.pt")
    preds_te = load_pt(run / f"preds_te_epoch{args.epochs}_run0.pt")
    true_val = load_pt(run / "true_val.pt")
    true_te = load_pt(run / "true_te.pt")
    T_val, T_te = preds_val.shape[1], preds_te.shape[1]
    final_val, final_te = preds_val[:, -1], preds_te[:, -1]
    a_val = get_a_t(preds_val)
    anchor = T_val - 2  # last non-trivial validation checkpoint (epoch 98 for 100 epochs)

    def test_aurc(val_idx, weight_k=WEIGHT_K):
        return aurc(true_te, final_te, sptd_score(preds_te, map_indices(val_idx, T_val, T_te), weight_k))

    def val_aurc(val_idx):
        return aurc(true_val, final_val, sptd_score(preds_val, val_idx))

    print(f"val {preds_val.shape}, test {preds_te.shape}; final accuracy val={np.mean(final_val == true_val):.4f} "
          f"test={np.mean(final_te == true_te):.4f}")
    print(f"References: all {T_te} test checkpoints AURC={aurc(true_te, final_te, sptd_score(preds_te, range(T_te))):.4f}; "
          f"epoch {anchor} alone AURC={test_aurc([anchor]):.4f}")
    softmax_path = run / "softmax_te.pt"
    if softmax_path.exists():  # saved by main.py since task 1.5
        softmax_te = load_pt(softmax_path)
        sr_pred = softmax_te.argmax(1)
        others = softmax_te.copy()
        others[np.arange(len(others)), sr_pred] = 0
        for name, s in [("1 - max p, as in the original code", 1 - softmax_te.max(1)),
                        ("stable form (sum of the other probabilities)", others.sum(1))]:
            print(f"Softmax Response, {name}: AURC={aurc(true_te, sr_pred, s):.4f} (grid), "
                  f"{exact_aurc(true_te, sr_pred, s):.4f} (exact)")
        print(f"SPTD with all {T_te} checkpoints: exact AURC="
              f"{exact_aurc(true_te, final_te, sptd_score(preds_te, range(T_te))):.4f}")

    # ---- 1. selection strategies -------------------------------------------------------------
    print("\n=== 1. Test AURC by selection strategy (selection on validation, mapped to test) ===")
    for k in K_VALUES:
        strategies = {
            "last k epochs": list(range(T_val - 1 - k, T_val - 1)),
            "uniform (notebook)": uniform_notebook(T_val, k),
            "random seed 0 (notebook)": random_notebook(T_val, k, 0),
            "diverse (notebook)": select_diverse(a_val, k),
            "uniform incl. last epoch": sorted(set(np.round(np.linspace(0, T_val - 2, k)).astype(int).tolist())),
            "uniform over diverse's pool": sorted(set(np.round(np.linspace(int(0.1 * T_val), T_val - 2, k)).astype(int).tolist())),
            "even in epochs 10-24 + last": sorted(set(np.round(np.linspace(WINDOW[0], WINDOW[-1], k - 1)).astype(int).tolist())) + [anchor],
        }
        greedy = []
        for _ in range(k):  # greedy forward selection that directly minimises validation AURC
            greedy.append(min((c for c in range(T_val - 1) if c not in greedy), key=lambda c: val_aurc(greedy + [c])))
        strategies["greedy on validation AURC"] = sorted(greedy)

        print(f"\nk={k}  {'strategy':34s} {'test AURC':>10s} {'val AURC':>9s}  validation epochs")
        diverse_test = None
        for name, idx in strategies.items():
            t = test_aurc(idx)
            diverse_test = t if name == "diverse (notebook)" else diverse_test
            print(f"      {name:34s} {t:10.4f} {val_aurc(idx):9.4f}  {idx}")

        random_all = np.array([test_aurc(random_notebook(T_val, k, s)) for s in range(N_DRAWS)])
        rng = np.random.RandomState(1)
        random_pool = np.array([
            test_aurc(sorted([anchor] + rng.choice(np.arange(int(0.1 * T_val), T_val - 2), k - 1, replace=False).tolist()))
            for _ in range(N_DRAWS)
        ])
        rng = np.random.RandomState(2)
        window_anchor = np.array([test_aurc(sorted(rng.choice(WINDOW, k - 1, replace=False).tolist() + [anchor])) for _ in range(N_DRAWS)])
        window_only = np.array([test_aurc(sorted(rng.choice(WINDOW, k, replace=False).tolist())) for _ in range(N_DRAWS)])
        for name, dist in [
            ("random, whole run", random_all),
            ("random from diverse's pool + last", random_pool),
            ("random in epochs 10-24 + last", window_anchor),
            ("random in epochs 10-24", window_only),
        ]:
            print(f"      {name:34s} {dist.mean():10.4f} ± {dist.std():.4f} over {N_DRAWS} draws; "
                  f"diverse beats {np.mean(diverse_test < dist):.0%} of them")

    # ---- 2. design choices and training phase ----------------------------------------------------
    print("\n=== 2. Warmup cut judged on VALIDATION (lower is better) ===")
    for k in K_VALUES:
        print(f"k={k}: warmup 0.0 -> val AURC {val_aurc(select_diverse(a_val, k, 0.0)):.4f}; "
              f"warmup 0.1 -> {val_aurc(select_diverse(a_val, k, 0.1)):.4f}")

    print("\nValidation points whose disagreement flag flips between consecutive epochs (mean per epoch):")
    flips = (a_val[:, 1:] != a_val[:, :-1]).sum(0)
    for lo, hi in [(0, 10), (10, 25), (25, 50), (50, 75), (75, T_val - 1)]:
        print(f"  epochs {lo:2d}-{hi:2d}: {flips[lo:hi].mean():7.1f}")

    print("\nDiverse without the last epoch, and effect of the weighting exponent (test AURC):")
    for k in K_VALUES:
        div = select_diverse(a_val, k)
        weights = "  ".join(f"exp {w}: diverse {test_aurc(div, w):.4f} / uniform {test_aurc(uniform_notebook(T_val, k), w):.4f}"
                            for w in [0, 1, 3])
        print(f"  k={k}: diverse minus epoch {anchor} = {test_aurc([i for i in div if i != anchor]):.4f} | {weights}")

    # ---- 3. score resolution -----------------------------------------------------------------
    print("\n=== 3. Score resolution: ties at score 0 ===")
    errors = final_te != true_te
    print(f"overall test error = {errors.mean():.3f}")
    for name, idx in {
        "last 3 epochs": list(range(T_val - 4, T_val - 1)),
        "uniform (notebook), k=3": uniform_notebook(T_val, 3),
        "diverse, k=3": select_diverse(a_val, 3),
        "epochs 10, 17, 24": [10, 17, 24],
        "uniform (notebook), k=10": uniform_notebook(T_val, 10),
        "diverse, k=10": select_diverse(a_val, 10),
        f"all {T_te}": None,
    }.items():
        s = sptd_score(preds_te, range(T_te)) if idx is None else sptd_score(preds_te, map_indices(idx, T_val, T_te))
        zero = s == 0
        print(f"  {name:26s} test AURC={aurc(true_te, final_te, s):.4f}  distinct scores={len(np.unique(s)):5d}  "
              f"score 0 for {zero.mean():6.1%} of test points (= lowest selectable coverage), "
              f"error among them={errors[zero].mean():.3f}")

    # ---- 4. final metrics (task 1.6) ---------------------------------------------------------
    print("\n=== 4. Final metrics: selective accuracy (%) at fixed coverage, and exact AURC ===")
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    methods = {}
    if softmax_path.exists():
        methods["SR, stable form"] = (sr_pred, others.sum(1))
        methods["SR, 1 - max p (original code)"] = (sr_pred, 1 - softmax_te.max(1))
    methods[f"SPTD, all {T_te} checkpoints"] = (final_te, sptd_score(preds_te, range(T_te)))
    methods["SPTD last 3 epochs, k=3"] = (
        final_te, sptd_score(preds_te, map_indices(list(range(T_val - 4, T_val - 1)), T_val, T_te)))
    methods["SPTD epochs 10, 17, 24 (post hoc), k=3"] = (
        final_te, sptd_score(preds_te, map_indices([10, 17, 24], T_val, T_te)))
    window = (6, 65)  # chosen on validation in notebook section 8d
    for k in (3, 10):
        for name, idx in [
            ("uniform", uniform_notebook(T_val, k)),
            ("diverse 0.10 (not validated)", select_diverse(a_val, k)),
            (f"evenly spaced {window[0]}-{window[1]} (validation)",
             sorted(set(np.round(np.linspace(*window, k)).astype(int).tolist()))),
        ]:
            methods[f"SPTD {name}, k={k}"] = (final_te, sptd_score(preds_te, map_indices(idx, T_val, T_te)))
    header = " ".join(f"{int(c * 100):>6d}%" for c in coverages)
    print(f"  {'method':44s} {header}  exact AURC")
    for name, (pred, s) in methods.items():
        accuracy = selective_accuracy(true_te, pred, s, coverages)
        print(f"  {name:44s} " + " ".join(f"{100 * a:7.2f}" for a in accuracy) + f"  {exact_aurc(true_te, pred, s):10.4f}")

    # ---- 5. weighting exponent (task 1.7) ----------------------------------------------------
    print("\n=== 5. Exact AURC by weighting exponent k_w (the paper uses 2 for CIFAR-10; the code defaults to 3) ===")
    print(f"  {'SPTD selection':44s}" + "".join(f"   k_w={w}" for w in (1, 2, 3)))
    for name, (pred, _) in methods.items():
        if not name.startswith("SPTD"):
            continue
        idx = None
        if "all" in name:
            idx = range(T_te)
        elif "last 3" in name:
            idx = map_indices(list(range(T_val - 4, T_val - 1)), T_val, T_te)
        elif "10, 17, 24" in name:
            idx = map_indices([10, 17, 24], T_val, T_te)
        else:
            k = int(name.rsplit("k=", 1)[1])
            if "uniform" in name:
                chosen = uniform_notebook(T_val, k)
            elif "diverse" in name:
                chosen = select_diverse(a_val, k)
            else:
                chosen = sorted(set(np.round(np.linspace(*window, k)).astype(int).tolist()))
            idx = map_indices(chosen, T_val, T_te)
        values = [exact_aurc(true_te, pred, sptd_score(preds_te, idx, w)) for w in (1, 2, 3)]
        print(f"  {name:44s}" + "".join(f"  {v:7.4f}" for v in values))

    # ---- 6. bootstrap confidence intervals (task 1.8) ----------------------------------------
    if softmax_path.exists():
        print("\n=== 6. Exact AURC differences A - B (negative = A better), 95% paired bootstrap intervals ===")
        win = f"SPTD evenly spaced {window[0]}-{window[1]} (validation)"
        pairs = [
            ("mid-training (10,17,24) vs last 3 epochs, k=3", "SPTD epochs 10, 17, 24 (post hoc), k=3",
             "SPTD last 3 epochs, k=3"),
            ("mid-training (10,17,24) vs uniform, k=3", "SPTD epochs 10, 17, 24 (post hoc), k=3", "SPTD uniform, k=3"),
            ("diverse vs uniform, k=3", "SPTD diverse 0.10 (not validated), k=3", "SPTD uniform, k=3"),
            ("diverse vs uniform, k=10", "SPTD diverse 0.10 (not validated), k=10", "SPTD uniform, k=10"),
            (f"diverse vs window {window[0]}-{window[1]}, k=3", "SPTD diverse 0.10 (not validated), k=3", f"{win}, k=3"),
            (f"diverse vs window {window[0]}-{window[1]}, k=10", "SPTD diverse 0.10 (not validated), k=10", f"{win}, k=10"),
            ("SR (stable) vs diverse, k=10", "SR, stable form", "SPTD diverse 0.10 (not validated), k=10"),
            (f"SR (stable) vs SPTD all {T_te}", "SR, stable form", f"SPTD, all {T_te} checkpoints"),
            ("SR (stable) vs SR (original code)", "SR, stable form", "SR, 1 - max p (original code)"),
        ]
        for label, a, b in pairs:
            diff, low, high, share = paired_bootstrap(true_te, *methods[a], *methods[b])
            print(f"  {label:48s} {diff:+.4f}  [{low:+.4f}, {high:+.4f}]  A better in {share:4.0%} of resamples")


if __name__ == "__main__":
    main()
