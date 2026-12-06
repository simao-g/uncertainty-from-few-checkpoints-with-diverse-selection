"""Build the notebook that is the report (Phase 8): submission/report.ipynb, from docs/report/report.md.

The notebook's text is the report's, section by section. Each table of results and each figure becomes a code
cell, under its caption, that computes it from the recorded predictions (report_notebook.py, deep_figures.py),
after a first cell that runs the whole analysis. Tables that hold no results (the rules, the expectations, the
reproducibility audit, the sources) stay as text. The expectation documents are appended as Appendix D, as they
were committed before each round of results (read from git, so the repository is needed to build, not to run).

The notebook is written without outputs; execute it to fill them:
    python experiments/analysis/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 submission/report.ipynb

Edit docs/report/report.md, not the notebook, then rebuild and execute again.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Tables of results: computed in the cell under the caption, which replaces the report's markdown table.
TABLES = {1: "rn.table_1(OUT, DATA)", 3: "rn.table_3(DATA)", 6: "rn.table_6(OUT)", 7: "rn.table_7(OUT)",
          8: "rn.table_8(OUT)", 9: "rn.table_9(OUT)", 10: "rn.table_10(OUT)", 11: "rn.table_11(OUT)",
          12: "rn.table_12(OUT)", 13: "rn.table_13(OUT)", 14: "rn.table_14(OUT)", 15: "rn.table_15(OUT)",
          16: "rn.table_16(OUT, DATA)", 17: "rn.table_17(OUT)", 18: "rn.table_18(OUT, DATA)", 21: "rn.table_21(OUT)"}
FIGURES = ("budget_curve", "start_curve", "separation", "one_epoch_staircase", "picks", "rule_quantity")
# Computed results without a table number, marked <!-- cell: name --> in the report.
MARKED = {
    "one_class_start": "# Post hoc check 1 of cars_food_posthoc.py: the share of validation predictions in the most frequent class\n"
                       "cf.one_class_start(print, rn.runs(DATA))",
    "anchors_food": "# Food-101: each diverse selection with and without the three anchors (ratio to all checkpoints, mean over seeds)\n"
                    "rn.anchors_food(OUT)",
    "cars_checks": "# Post hoc checks 2 and 3 of cars_food_posthoc.py: Stanford Cars' final models, and the training loss\n"
                   "runs = rn.runs(DATA)\ncf.cars_final_models(print, runs)\n"
                   "cf.uninformed_loss(print, [(\"Stanford Cars\", 196), (\"Food-101\", 101), (\"CIFAR-100\", 100)])",
    "outputs": "# Every file the analysis wrote\nrn.outputs(OUT)",
}
# The expectations as committed: (label, title, commit, file, section to keep or None for the whole file)
EXPECTATIONS = [
    ("D.1", "Phase 4: CIFAR-10, CIFAR-100 and SVHN (H1–H5 and each rule)", "2723cd5", "docs/report/expectations.md", None),
    ("D.2", "Phase 5: FashionMNIST and GTSRB (P1–P5)", "f628949", "docs/report/expectations_phase5.md", None),
    ("D.3", "Phase 5: predictions M1–M6, from the analysis of Phase 4", "f1eff22", "docs/report/deep_analysis.md",
     "## 8. Predictions for the Phase 5 runs"),
    ("D.4", "Phase 7: the budget sweep (B1–B7)", "55fe113", "docs/report/expectations_budget.md", None),
    ("D.5", "Task 5.3: Food-101 and Stanford Cars (N1–N8)", "5c8db01", "docs/report/expectations_cars_food.md", None),
]

INTRO = """**How to read and run this notebook.** This notebook is the report. Its text is followed, under each table and figure caption, by the cell that computes that table or figure. Everything is computed from `data/`: the predictions that the 21 training runs recorded on the validation and test sets at every checkpoint, one file per run. The first code cell below runs the whole analysis on them (nine scripts, in `src/`) and writes their tables, text reports and figures to `outputs/`. The table cells then build each table from those outputs (`src/report_notebook.py`), and the figure cells draw each figure (`src/deep_figures.py`).

The notebook is saved with the outputs of one complete run. To run it again: *Kernel → Restart & Run All*, from the folder that holds this notebook, `src/` and `data/` (see `README.md` for the environment). The analysis takes about 20 minutes with 15 processes, and longer with fewer cores. Training the models is not part of it: the code that produced `data/` is in `training/`."""

SETUP = """import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()          # the folder that holds this notebook, src/ and data/
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"       # the 21 runs' recorded predictions, one .npz file per run
OUT = ROOT / "outputs"     # what the analysis writes: tables (.csv), text reports (.txt) and figures

import cars_food_posthoc as cf
import deep_figures
import report_notebook as rn

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", None)
print(f"{len(list(DATA.glob('*.npz')))} runs in {DATA.name}/")"""

RUN = """# Run the nine analysis scripts on data/, in order (report, Appendix B). Each prints a long report, saved in outputs/.
rn.run_chain(DATA, OUT)"""


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def report_cells(text):
    """The report's text as markdown cells, with a code cell for each computed table, figure and marked result."""
    lines = text.splitlines()
    title, subtitle = lines[0], lines[2]
    i = 3
    while i < len(lines) and not lines[i].startswith("## "):  # the note for the group, before the abstract
        i += 1
    cells, buf, pending = [markdown(f"{title}\n\n{subtitle}\n\n{INTRO}"), code(SETUP), code(RUN)], [], None
    used = {"tables": set(), "figures": set(), "marked": set()}

    def flush():
        if "".join(buf).strip():
            cells.append(markdown("\n".join(buf)))
        buf.clear()

    while i < len(lines):
        line = lines[i]
        figure = re.match(r"!\[.*\]\(.*/figures/(\w+)\.png\)\s*$", line)
        marked = re.match(r"<!-- cell: (\w+) -->\s*$", line)
        caption = re.match(r"\*\*Table (\d+)\.\*\*", line)
        if line.startswith(("## ", "### ")):
            flush()
            buf.append(line)
        elif figure:
            flush()
            cells.append(code(f"deep_figures.{figure.group(1)}(OUT);"))
            used["figures"].add(figure.group(1))
        elif marked:
            flush()
            cells.append(code(MARKED[marked.group(1)]))
            used["marked"].add(marked.group(1))
        elif line.startswith("|") and pending is not None:
            flush()
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            cells.append(code(TABLES[pending]))
            used["tables"].add(pending)
            pending = None
            continue
        else:
            if caption and int(caption.group(1)) in TABLES:
                pending = int(caption.group(1))
            buf.append(line)
        i += 1
    flush()
    missing = (set(TABLES) - used["tables"], set(FIGURES) - used["figures"], set(MARKED) - used["marked"])
    assert not any(missing), f"not found in the report: {missing}"
    return cells


def expectation_cells():
    cells = [markdown("""## Appendix D. The expectations, as committed

Each round of results was preceded by a document of expectations, committed to the project's repository before the results were analysed (section 6). Here they are as committed, unedited: the text of the file at the commit named, with its headings moved down a level. They refer to files and sections of the project repository, not all of which are in this submission, and to the report's sections as numbered at the time. Their verdicts are summarised in Tables 4 and 5.""")]
    for label, title, commit, path, section in EXPECTATIONS:
        text = git("show", f"{commit}:{path}")
        when = git("show", "-s", "--format=%ad", "--date=format:%Y-%m-%d at %H:%M UTC", commit).strip()
        if section:
            start = text.index(section)
            end = text.find("\n## ", start + 1)
            text = text[start:] if end < 0 else text[start:end]
        body, fence = [], False
        for line in text.splitlines():
            fence ^= line.startswith("```")
            if not fence and line.startswith("# "):
                continue  # the document's title: replaced by the heading below
            if not fence and line.startswith("#"):
                line = "##" + line
            body.append(line)
        cells.append(markdown(f"### {label} {title}\n\n*File `{path}` at commit `{commit}`, {when}.*\n\n" + "\n".join(body)))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default=str(REPO / "docs" / "report" / "report.md"))
    parser.add_argument("--out", default=str(REPO / "submission" / "report.ipynb"))
    args = parser.parse_args()
    cells = report_cells(Path(args.report).read_text()) + expectation_cells()
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    for n, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{n:03d}"
    Path(args.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    n_code = sum(c["cell_type"] == "code" for c in cells)
    print(f"Wrote {args.out}: {len(cells)} cells, {n_code} of them code (not executed yet)")


if __name__ == "__main__":
    main()
