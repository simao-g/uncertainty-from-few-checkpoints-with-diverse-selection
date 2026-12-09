"""Copy the code into the submission folder (Phase 8, task 8.4), and check the folder for private details and for
references to files outside it.

submission/ holds, besides what this script copies:
    README.md, requirements.txt               written by hand
    G4_presentation.pdf                       the slides
    report.ipynb, technical_notes.md          built by build_notebook.py; the notebook is then executed
    data/                                     written by export_data.py (task 8.3)
This script (re)writes:
    src/        the analysis code the notebook runs: the scripts of the chain, the sptd_analysis package,
                report_notebook.py, the tests, and sanity_checks.py (needs our first run, not included)
    training/   the code that produced data/, in the repository's layout so its scripts run as they did:
                sptd_code/ (the released SPTD code with our changes), experiments/slurm/ (cluster and download
                scripts) and experiments/analysis/export_data.py (run folders -> data/), with a README.md (TRAINING_README)
The cluster's address and its shared-disk path are replaced by placeholders in the copies. Then every text file
in submission/, and the settings stored in each data file, are checked for the private details listed in PRIVATE,
and the text files for references to the project's working documents, plan tasks and commits, which the readers
can't see (OUTSIDE, from build_notebook.py); any hit stops with an error.

Usage, from the repository root:
    python experiments/analysis/make_submission.py [--zip /path/to/name.zip]
"""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

from build_notebook import OUTSIDE

REPO = Path(__file__).resolve().parents[2]
SUB = REPO / "submission"
ANALYSIS = REPO / "experiments" / "analysis"
SRC_FILES = ["run_pipeline.py", "deep_analysis.py", "check_expectations.py", "phase5_posthoc.py", "budget_sweep.py",
             "budget_posthoc.py", "report_tables.py", "deep_figures.py", "report_notebook.py",
             "test_sptd_analysis.py", "sanity_checks.py"]
TRAINING = {  # repository path -> what to copy (None = the whole folder, without caches and data)
    "sptd_code": ["main.py", "README.md", "requirements.txt", "models", "sc_methods", "utils"],
    "experiments/slurm": None,
    "experiments/analysis": ["export_data.py"],
}
LEFT_OUT = {"treino2.sh"}  # an old personal job script, not used for the runs
PLACEHOLDERS = [(re.compile(r"10\.227\.246\.75"), "<cluster address>"), (re.compile(r"/data/01\b"), "/path/to/shared/disk")]
PRIVATE = [r"10\.227\.246\.75", r"/data/01\b", r"up\d{9}@", r"simao", r"@gmail", r"/home/[a-z]"]  # up...@: a login or e-mail
TEXT = {".py", ".sh", ".md", ".txt", ".ipynb", ".json", ".cfg", ".toml", ".yml", ".yaml"}
TRAINING_README = """# The code that produced `data/`

The notebook doesn't run this code: training the 18 runs took dozens of GPU-hours. The folders keep the layout the
scripts ran in, so their relative paths work as they did.

- `sptd_code/`: the authors' released SPTD code with our changes, which `technical_notes.md` (section 1) lists; the
  comments cite its Problems 1-6. `main.py` trains one run, and `requirements.txt` is its environment.
- `experiments/slurm/`: the scripts that set up the environment on the university's SLURM cluster, download the
  datasets and submit the runs. Its `README.md` explains each step. The cluster's address and shared disk are
  replaced by placeholders (`<cluster address>`, `/path/to/shared/disk`).
- `experiments/analysis/export_data.py`: converts each finished run's folder into its file in `data/`. From this
  folder: `PYTHONPATH=../src python experiments/analysis/export_data.py --results sptd_code/results --out ../data`.

The scripts also cover a second dataset of task 5.3, which the report leaves out because its runs didn't train
(`technical_notes.md`, section 6).
"""


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"))
    else:
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", help="also write the zip file, with submission/ as its top folder (outputs/ left out)")
    args = parser.parse_args()
    for name in ("src", "training"):
        shutil.rmtree(SUB / name, ignore_errors=True)
    for f in SRC_FILES:
        copy(ANALYSIS / f, SUB / "src" / f)
    copy(ANALYSIS / "sptd_analysis", SUB / "src" / "sptd_analysis")
    for folder, items in TRAINING.items():
        for item in items or [p.name for p in (REPO / folder).iterdir() if p.name not in LEFT_OUT]:
            copy(REPO / folder / item, SUB / "training" / folder / item)
    (SUB / "training" / "README.md").write_text(TRAINING_README)
    for path in (SUB / "training").rglob("*"):
        if path.is_file() and path.suffix in TEXT | {""}:
            text = path.read_text()
            for pattern, repl in PLACEHOLDERS:
                text = pattern.sub(repl, text)
            path.write_text(text)
    hits = []
    for path in SUB.rglob("*"):
        if path.is_file() and path.suffix in TEXT and "outputs" not in path.relative_to(SUB).parts:
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                hits += [f"{path.relative_to(SUB)}:{n}: {p}" for p in PRIVATE if re.search(p, line, re.IGNORECASE)]
    for path in sorted((SUB / "data").glob("*.npz")):  # each run's settings, stored as text inside the file
        with np.load(path, allow_pickle=False) as z:
            meta = str(z["meta"])
        hits += [f"{path.relative_to(SUB)} (settings): {p}" for p in PRIVATE if re.search(p, meta, re.IGNORECASE)]
    if hits:
        raise SystemExit("Private details found:\n" + "\n".join(hits))
    outside = []
    for path in SUB.rglob("*"):
        if path.is_file() and path.suffix in TEXT and "outputs" not in path.relative_to(SUB).parts:
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                outside += [f"{path.relative_to(SUB)}:{n}: {m.group(0)!r}" for m in OUTSIDE.finditer(line)]
    if outside:
        raise SystemExit("References to files outside submission/ (or to plan tasks and commits):\n" + "\n".join(outside))
    files = [p for p in SUB.rglob("*") if p.is_file() and "outputs" not in p.relative_to(SUB).parts]
    print(f"submission/: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB (outputs/ not counted); "
          "no private details and no outside references found")
    if args.zip:
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(files):
                z.write(p, Path("submission") / p.relative_to(SUB))
        print(f"Wrote {args.zip}: {Path(args.zip).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
