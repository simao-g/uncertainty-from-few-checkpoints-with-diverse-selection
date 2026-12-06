"""Write each run's recorded predictions to one compressed NumPy file: the data of the submission.

    python experiments/analysis/export_data.py      # finished runs in sptd_code/results -> submission/data
    python experiments/analysis/export_data.py --results DIR --out DIR

The analysis reads data/<dataset>_seed<seed>.npz exactly as it reads the run's folder: load_run in
sptd_analysis/data.py reads both, and find_runs lists both. Each file holds the validation and test
predictions of every checkpoint, the labels, the final model's softmax outputs on test (for Softmax
Response) and the run's settings (its config.json). Class indices are stored as uint8, since every dataset
here has fewer than 256 classes, and cast back on loading, so nothing is lost. Left out, because no analysis
reads them: softmax_val.pt, the model checkpoints and the logs.

Every file is checked after it is written: loading it gives the same settings, and the same arrays bit for
bit, as loading the run's folder.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sptd_analysis.data import find_runs, load_run, run_differences, save_npz  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def files_read(run):
    """The files of a run folder that load_run reads."""
    names = [f"preds_val_epoch{run.epochs}_run0.pt", f"preds_te_epoch{run.epochs}_run0.pt", "true_val.pt",
             "true_te.pt", "softmax_te.pt", "config.json"]
    return [run.path / n for n in names if (run.path / n).exists()]


# Left out of the submission (decided on 2026-12-06): Stanford Cars' runs didn't train (3.6-5.0% test accuracy).
LEFT_OUT = {"cars"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=str(REPO / "sptd_code" / "results"))
    parser.add_argument("--out", default=str(REPO / "submission" / "data"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folders = [p for p in find_runs(args.results) if p.is_dir()]
    if not folders:
        raise SystemExit(f"No finished run folders in {args.results}")

    start, written, size_in, size_out = time.time(), set(), 0, 0
    print(f"{'file':<24} {'val':>6} {'test':>6} {'T':>5} {'classes':>7}  {'read MB':>8} {'file MB':>8}")
    for folder in folders:
        run = load_run(folder)
        if run.dataset in LEFT_OUT:
            print(f"{folder.name}: left out (LEFT_OUT)")
            continue
        target = out / f"{run.dataset}_seed{run.seed}.npz"
        if target in written:
            raise SystemExit(f"Two run folders are {run.name}; keep one in {args.results}")
        save_npz(run, target)
        diffs = run_differences(run, load_run(target))
        if diffs:
            target.unlink()
            raise SystemExit(f"{target.name} differs from {folder.name} in: {', '.join(diffs)}")
        written.add(target)
        mb_in = sum(f.stat().st_size for f in files_read(run)) / 1e6
        mb_out = target.stat().st_size / 1e6
        size_in, size_out = size_in + mb_in, size_out + mb_out
        classes = run.softmax_te.shape[1] if run.softmax_te is not None else "-"
        print(f"{target.name:<24} {len(run.true_val):>6} {len(run.true_te):>6} {run.T_te:>5} {classes:>7}  "
              f"{mb_in:>8.1f} {mb_out:>8.1f}")
    print(f"\n{len(written)} runs, each checked identical to its folder after loading. "
          f"{size_in:,.0f} MB read, {size_out:,.0f} MB written ({size_in / size_out:.1f} times smaller), "
          f"in {time.time() - start:.0f} s, to {out}")


if __name__ == "__main__":
    main()
