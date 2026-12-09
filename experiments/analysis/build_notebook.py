"""Build the two documents of the submission (Phase 8): submission/report.ipynb, the notebook that is the report, from
docs/report/report.md, and submission/technical_notes.md, from docs/report/technical_notes.md.

The notebook's text is the report's, section by section. Each table of results and each figure becomes a code
cell, under its caption, that computes it from the recorded predictions (report_notebook.py, deep_figures.py),
after a first cell that runs the whole analysis. Tables that hold no results (the rules, the expectations) stay as
text. The technical notes are copied as written, followed by the expectation documents as they were committed
before each round of results (read from git, so the repository is needed to build, not to run), with the edits
listed in EDITS.
Neither document may refer to anything outside the submission folder: the build checks for it.

The notebook is written without outputs; execute it to fill them:
    python experiments/analysis/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 submission/report.ipynb

Edit docs/report/report.md and docs/report/technical_notes.md, not the files in submission/, then rebuild and
execute again.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Tables of results: computed in the cell under the caption, which replaces the report's markdown table.
TABLES = {1: "rn.three_checkpoints(OUT, DATA)", 3: "rn.datasets_and_runs(DATA)", 6: "rn.budget_table(OUT)",
          7: "rn.sptd_vs_sr(OUT)", 8: "rn.rule_counts(OUT)", 9: "rn.controls(OUT)", 10: "rn.start_floors(OUT)",
          11: "rn.floor_times_cost(OUT)", 12: "rn.score_zero(OUT)", 13: "rn.checkpoint_1(OUT, DATA)",
          14: "rn.rule_distances(OUT)", 15: "rn.cifar100_vs_food(OUT, DATA)"}
FIGURES = ("budget_curve", "start_curve", "separation", "one_epoch_staircase", "picks", "rule_quantity")
# Computed results without a table number, marked <!-- cell: name --> in the report.
MARKED = {
    "one_class_start": "# Post hoc: the share of validation predictions in the most frequent class, and test accuracy, by epoch\n"
                       "shares, accuracy = rn.one_class_start(DATA)\ndisplay(shares)\naccuracy",
    "anchors_food": "# Food-101: each diverse selection with and without the three anchors (ratio to all checkpoints, mean over seeds)\n"
                    "rn.anchors_food(OUT)",
}
# The expectations as committed: (label, title, commit, file, section to keep or None for the whole file)
EXPECTATIONS = [
    ("D.1", "Phase 4: CIFAR-10, CIFAR-100 and SVHN (H1–H5 and each rule)", "2723cd5", "docs/report/expectations.md", None),
    ("D.2", "Phase 5: FashionMNIST and GTSRB (P1–P5)", "f628949", "docs/report/expectations_phase5.md", None),
    ("D.3", "Phase 5: predictions M1–M6, from the analysis of Phase 4", "f1eff22", "docs/report/deep_analysis.md",
     "## 8. Predictions for the Phase 5 runs"),
    ("D.4", "Phase 7: the budget sweep (B1–B7)", "55fe113", "docs/report/expectations_budget.md", None),
    ("D.5", "Task 5.3: Food-101 (N1–N8)", "5c8db01", "docs/report/expectations_cars_food.md", None),
]
# The documents as committed, with the edits of the version in the submission (the committed files are unchanged):
# the notes on when each was written and committed are left out, and so are the references to what the submission
# doesn't hold (the plan's task numbers, the documents with the verdicts, working files, the Phase 1 notebook) and, in
# D.4 and D.5, the parts on Stanford Cars, the other dataset of task 5.3: its runs didn't train, and the report leaves
# it out (section 8 of the technical notes says so). "drop" removes the paragraph that starts with each text,
# "drop_last_column" the last column of the table with that header, and "replace" makes each replacement, in that
# order; each must apply exactly once.
EDITS = {"D.1": {
    "drop": ["**Status:** draft, written on 2026-12-02"],
    "drop_last_column": "| Expectations | Pipeline output | Task |",
    "replace": [
        ("**What we had seen when writing this:**", "**What we had seen:**"),
        ("(Problem 5 in `docs/reproducibility_notes.md`)", "(Problem 5)"),
        (" (exact AURC, `docs/report/metrics.md`)", ""),
        (" (from Phase 1's ties analysis, section 8c of the notebook)", ""),
        ("the AURC-vs-start curve (task 4.4) will", "the AURC-vs-start curve will"),
        ("after the same start (task 4.7), because", "after the same start, because"),
        ("the setting chosen on validation (task 4.6) has", "the setting chosen on validation has"),
    ],
}, "D.2": {
    "replace": [
        ("**Status:** written on 2026-12-02, while", "**Status:** written while"),
        (" Nobody had seen any of their results. This document is committed before the analysis is run on them, and is "
         "not edited afterwards. The verdicts go in a later document, as `results_vs_expectations.md` did for Phase 4.",
         ""),
        ("(CIFAR-10, CIFAR-100, SVHN; `docs/report/results_vs_expectations.md`)", "(CIFAR-10, CIFAR-100, SVHN)"),
    ],
}, "D.3": {
    "replace": [
        ("Written on 2026-12-03, before", "Written before"),
        (" That reading came from task 4.10.", ""),
        (" is already near its maximum (section 2.6).", " is already near its maximum."),
    ],
}, "D.4": {
    "drop": ["*Written on 2026-12-04, before any subset"],
    "replace": [
        (" Stanford Cars and Food-101 get the same sweep later, with expectations of their own.", ""),
        (" (`notebooks/diverse_checkpoint_selection.ipynb`, section 8i).", "."),
        ("written after this document is committed (task 7.2).", "written after this document is committed."),
        ("- Verdicts: `docs/report/results_vs_expectations_budget.md` (task 7.3).\n", ""),
    ],
}, "D.5": {
    "drop": ["*Written on 2026-12-04, before the six runs"],
    "drop_last_column": "| | The five datasets (Phases 4–5) | Food-101 | Stanford Cars |",
    "replace": [
        (" Stanford Cars and Food-101 are the paper's two image datasets that we haven't run yet.", ""),
        (", except on Stanford Cars (section 1).", "."),
        ("**Runs.** Stanford Cars and Food-101, seeds", "**Runs.**  Food-101, seeds"),  # two spaces, as submitted
        ("200 epochs on Food-101 and 400 on Stanford Cars with", "200 epochs on Food-101 with"),
        ("- Stanford Cars' validation set is a random 10% of its training set, as on the other datasets. In the released "
         "code the split had no effect, so validation was the whole training set (`docs/reproducibility_notes.md`, "
         "Problem 7).\n- Stanford Cars' files are no longer on its original server. They come from the Internet Archive's "
         "copy, checked against the checksums torchvision uses for the originals, so they are the same files.\n", "\n"),
        ("- Stanford Cars: k = 3, 5, 10, 15, 20, 30, 50 and 100. Its runs have only 200 checkpoints, so 200 and 400 don't "
         "exist.\n", ""),
        (" On Stanford Cars that is 10% of the run, against 2–3% elsewhere. There, 30 and 50 are 15% and 25% of the run: "
         "we report them, but don't count them as a few.", ""),
        # the steps, without the commit
        ("1. Commit this document.\n2. Train the six runs, and copy their predictions back only after step 1",
         "1. Train the six runs, and copy their predictions back only once this document is written"),
        ("\n3. Add the two datasets to the analysis scripts", "\n2. Add the two datasets to the analysis scripts"),
        ("\n4. Run the scripts and write the verdicts.", "\n3. Run the scripts and write the verdicts."),
        (", Stanford Cars 77.6% after 400)", ")"),
        (", Stanford Cars at 25–65% (low).", "."),
        ("(confidence: high on Stanford Cars, medium on Food-101)", "(confidence: medium on Food-101)"),
        ("; Stanford Cars gets 5,800 SGD steps in all.", "."),
        ("(the starting question; confidence: medium on Food-101, low on Stanford Cars)",
         "(the starting question; confidence: medium on Food-101)"),
        ("- Confidence is lower on Stanford Cars because it is the furthest from anything we have run: 37 training images "
         "per class, and 200 checkpoints in all.\n", ""),
        ("**N4. Diversity pays at small budgets** (confidence: medium on Food-101, low on Stanford Cars)",
         "**N4. Diversity pays at small budgets** (confidence: medium on Food-101)"),
        ("- Lower on Stanford Cars: every checkpoint there will disagree with the final model on many points, so diversity "
         "may have little to choose between.\n", ""),
        (" On Stanford Cars, after the second drop (epoch 50 or later) (low).", ""),
        ("- **Stanford Cars:** no. Both start after epoch 50, as accuracy and agreement keep rising until the last drops, "
         "and both land more than 25% above the best start at k = 3.\n", ""),
        ("(confidence: medium on Food-101; no prediction on Stanford Cars)", "(confidence: medium on Food-101)"),
        ("- On Stanford Cars, no prediction: none of the five datasets is like it.\n", ""),
        ("(CIFAR-100, Food-101, Stanford Cars)", "(CIFAR-100, Food-101)"),
        ("hold up on Stanford Cars too (N6),** the rules generalize better than the mechanism of section 8.6 predicts. "
         "If they fail on Food-101,", "fail on Food-101 (N6),**"),
        (", 2 for Stanford Cars.", "."),
        (", Stanford Cars' budgets (up to 100)", ""),
        ("- Verdicts: `docs/report/results_vs_expectations_cars_food.md`. Then the report's tables and sections, with "
         "Problem 7 added to Appendix A (task 5.3).", ""),  # the line is left empty, as in the submitted notes
    ],
}}
# What neither document may contain: references to files and history that the submission doesn't hold.
OUTSIDE = re.compile(r"docs/|notebooks/|next_steps|results_vs_expectations|reproducibility_notes|literature_search|"
                     r"metrics\.md|setup\.md|limitation\.md|repositor|\b[Tt]asks? \d+\.\d+(?<!5\.3)|\b(?:"
                     + "|".join(commit for _, _, commit, _, _ in EXPECTATIONS) + r")\b")

INTRO = """**How to read and run this notebook.** This notebook is the report. Its text is followed, under each table and figure caption, by the cell that computes that table or figure. Everything is computed from `data/`: the predictions that the 18 training runs recorded on the validation and test sets at every checkpoint, one file per run. The first code cell below runs the whole analysis on them (eight scripts, in `src/`) and writes their tables, text reports and figures to `outputs/`. The table cells then build each table from those outputs (`src/report_notebook.py`), and the figure cells draw each figure (`src/deep_figures.py`). The technical details, and the expectation documents as we wrote them, are in `technical_notes.md`, next to this notebook.

The notebook is saved with the outputs of one complete run. To run it again: *Kernel → Restart & Run All*, from the folder that holds this notebook, `src/` and `data/` (see `README.md` for the environment). The analysis takes about 15–20 minutes with 15 processes, and longer with fewer cores. Training the models is not part of it."""

SETUP = """import sys
from pathlib import Path
import importlib
importlib.invalidate_caches()
import pandas as pd

ROOT = Path.cwd()          # the folder that holds this notebook, src/ and data/
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"       # the 18 runs' recorded predictions, one .npz file per run
OUT = ROOT / "outputs"     # what the analysis writes: tables (.csv), text reports (.txt) and figures

import deep_figures
import report_notebook as rn

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", None)
print(f"{len(list(DATA.glob('*.npz')))} runs in {DATA.name}/")"""

RUN = """# Run the eight analysis scripts on data/, in order (technical_notes.md, section 6). Each prints a long report, saved in outputs/.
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


def apply_edits(text, edit):
    """The committed text with the edits of EDITS; checks that each applies once, and that the dataset left out is no
    longer named."""
    for start in edit.get("drop", []):
        found = [m.start() for m in re.finditer("^" + re.escape(start), text, re.M)]
        assert len(found) == 1, f"paragraph to drop not found once: {start[:60]!r}"
        end = text.find("\n\n", found[0])
        assert end > 0, f"paragraph to drop has no end: {start[:60]!r}"
        text = text[:found[0]] + text[end + 2:]
    for old, new in edit.get("replace", []):
        assert text.count(old) == 1, f"text to replace not found once: {old[:60]!r}"
        text = text.replace(old, new)
    lines = text.split("\n")
    header = edit.get("drop_last_column")
    assert header is None or lines.count(header) == 1, "table to cut not found"
    i = lines.index(header) if header else len(lines)
    while i < len(lines) and lines[i].startswith("|"):
        lines[i] = lines[i].rstrip()[:-1].rsplit("|", 1)[0] + "|"
        i += 1
    shown = "\n".join(line for line in lines if not line.startswith("# "))  # the title isn't shown
    assert not re.search(r"Stanford|\bCars\b", shown), "a part on the dataset left out is left"
    return "\n".join(lines)


def expectation_documents():
    """The expectation documents as committed, with the edits of EDITS, as sections of the technical notes."""
    parts = []
    for label, title, commit, path, section in EXPECTATIONS:
        text = git("show", f"{commit}:{path}")
        if section:
            start = text.index(section)
            end = text.find("\n## ", start + 1)
            text = text[start:] if end < 0 else text[start:end]
        text = apply_edits(text, EDITS[label])
        body, fence = [], False
        for line in text.splitlines():
            fence ^= line.startswith("```")
            if not fence and line.startswith("# "):
                continue  # the document's title: replaced by the heading below
            if not fence and line.startswith("#"):
                line = "##" + line
            body.append(line)
        # only leading blank lines are stripped: a line that an edit leaves empty stays (the last one of D.5)
        parts.append(f"### {label} {title}\n\n" + "\n".join(body).lstrip("\n"))
    return "\n\n".join(parts)


def check_inside(name, text):
    """Stop if a document refers to something outside the submission folder."""
    hits = sorted({m.group(0) for m in OUTSIDE.finditer(text)})
    assert not hits, f"{name} refers to things outside the submission: {hits}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default=str(REPO / "docs" / "report" / "report.md"))
    parser.add_argument("--notes", default=str(REPO / "docs" / "report" / "technical_notes.md"))
    parser.add_argument("--out", default=str(REPO / "submission"), help="folder for report.ipynb and technical_notes.md")
    args = parser.parse_args()
    out = Path(args.out)
    cells = report_cells(Path(args.report).read_text())
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    for n, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{n:03d}"
    check_inside("report.ipynb", "\n".join("".join(c["source"]) for c in cells))
    notes = Path(args.notes).read_text().rstrip("\n") + "\n\n" + expectation_documents() + "\n"
    check_inside("technical_notes.md", notes)
    (out / "report.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n")  # as Jupyter saves it
    (out / "technical_notes.md").write_text(notes)
    n_code = sum(c["cell_type"] == "code" for c in cells)
    print(f"Wrote {out / 'report.ipynb'}: {len(cells)} cells, {n_code} of them code (not executed yet)")
    print(f"Wrote {out / 'technical_notes.md'}: {len(notes.split()):,} words")


if __name__ == "__main__":
    main()
