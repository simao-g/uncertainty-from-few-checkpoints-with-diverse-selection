# Can a few diverse checkpoints replace all of them? Checkpoint selection for SPTD

Group project for Advanced Topics in Machine Learning (MSc in Artificial Intelligence): choosing a paper, finding a limitation, and trying to correct it.

## What we did

- **The paper.** *Selective Prediction via Training Dynamics* (SPTD; Rabanser et al., TMLR 2025, [arXiv:2205.13532](https://arxiv.org/abs/2205.13532)) lets a classifier abstain on the inputs it is unsure of. It scores an input by how often, and how late, the checkpoints saved during training disagree with the final model.
- **The limitation.** Scoring one input takes a forward pass through every stored checkpoint: 600-1100 in our runs. The paper keeps fewer by spacing them evenly. It doesn't say which ones to keep, nor where the "initial burn-in phase" it mentions ends.
- **The question.** How close can a few checkpoints chosen for diversity (20 or fewer, 50 at most) get SPTD to its result with all of them? And what does that selection need to work, starting with where in training it should start?
- **What we did.** We trained 18 runs (ResNet-18 on six image datasets, 3 seeds each). We wrote our expectations down before each of four rounds of results, compared the results with them, and analysed why they held or failed.
- **The answer, in these runs: mostly no.** Only on CIFAR-100 do a few diverse checkpoints get within 10% of all of them: 15 of 800. On Food-101, evenly spaced checkpoints do better than diverse ones. On four other datasets, no selection of 50 or fewer gets that close. Softmax Response, with one forward pass, does as well or better on five of the six datasets. The report explains why, from where the useful checkpoints are in training.

## Where to start

Open `report.ipynb`. It is the report, saved with the outputs of one complete run, so it reads without running anything. Its text comes first, then, under each table and figure caption, the cell that computes it. Section 6 gives our expectations with the dates they were committed, and Tables 4 and 5 their verdicts.

Then, if you want the details, `technical_notes.md`: what the report leaves out, from the problems we fixed in the released code to the checks behind each result and the expectation documents as committed.

## What is in this folder

| Path | What it is |
|---|---|
| `report.ipynb` | The report, as a notebook. Its first code cell runs the whole analysis on `data/`; the others build each table and figure from what it writes. |
| `technical_notes.md` | The technical details: the problems we found in the released code and our fixes, the data and method details, the checks behind sections 7 and 8 of the report, the side findings in full, which script computes each number, how the literature was searched, and the expectation documents as committed (with marked cuts). |
| `data/` | What the 18 training runs recorded, one `<dataset>_seed<seed>.npz` file per run (85 MB in all). For every checkpoint (every 50 mini-batches), the class it predicts for each validation and test image; the true labels; the final model's softmax on test, for Softmax Response; and the run's settings (`config.json`). |
| `src/` | The analysis. The eight scripts the notebook runs (section 6 of `technical_notes.md` says what each computes); the `sptd_analysis` package they share (loading the runs, AURC, SPTD's score, the selections and the rules); `report_notebook.py`, which builds the report's tables; `test_sptd_analysis.py`; and `sanity_checks.py`, which computes the few numbers that come from our first run (not included, see below). |
| `training/` | The code that produced `data/`, which the notebook doesn't run (next section, and `training/README.md`). |
| `requirements.txt` | The pinned versions the notebook was run with. |

## How to run the notebook

From this folder, with Python 3 (tested with 3.14.7, on Linux):

```
python -m venv venv
source venv/bin/activate              # on Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook report.ipynb         # then Kernel > Restart & Run All
```

Or without opening it:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 report.ipynb
```

- **What it writes:** `outputs/`, about 8 MB. It holds every table (`.csv`), the scripts' text reports (`.txt`), which give more detail than the report, and the figures.
- **The tests:** `python src/test_sptd_analysis.py` (plain asserts, a few seconds).

## How the predictions were produced

The notebook starts from `data/`. Training is not part of it: the 18 runs took dozens of GPU-hours on the university's SLURM cluster, and the datasets take about 6 GB. To reproduce `data/` from scratch:

- `training/sptd_code/` is the authors' released SPTD code with our changes: the fixes of section 1 of `technical_notes.md`, and validation predictions recorded at every checkpoint, without augmentation. `main.py` trains one run, and its `requirements.txt` lists the training environment.
- `training/experiments/slurm/` has the scripts that set up that environment on the cluster, download the datasets (`setup.sh`, with `gtsrb_from_zenodo.py` for GTSRB, whose official source was down), and submit the runs (`submit.sh`). Its `README.md` explains each step. The cluster's address and shared disk are replaced by placeholders.
- `training/experiments/analysis/export_data.py` converts each run's folder of predictions (`.pt` files, about 3 GB for the 18 runs) into its `.npz` file in `data/`, and checks every array bit for bit. Run it from `training/`, with `src/` on the path: `PYTHONPATH=../src python experiments/analysis/export_data.py --results sptd_code/results --out ../data`.

## What isn't here

- The datasets, and the models themselves: we kept each checkpoint's predictions, not its weights.
- Our first run (report, section 3), which motivated the project. Its predictions give a few numbers in sections 2.2, 2.3, 3 and 10 that the notebook doesn't recompute; `src/sanity_checks.py` computes them from that run's folder.
