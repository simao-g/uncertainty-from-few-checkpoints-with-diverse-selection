# SPTD: Limitation and Fix

Group project for *Advanced Topics in Machine Learning* (MSc in Artificial Intelligence). We reproduce *Selective Prediction via Training Dynamics* (Rabanser et al., TMLR 2025, [arXiv:2205.13532](https://arxiv.org/abs/2205.13532)), identify a limitation, and try to correct it.

**Start here:** the report, [`submission/report.ipynb`](submission/report.ipynb): a notebook saved with its outputs, which computes every table and figure from the runs' recorded predictions. Its text comes from [`docs/report/report.md`](docs/report/report.md), and its companion, `submission/technical_notes.md` (the technical details and the expectation documents), from [`docs/report/technical_notes.md`](docs/report/technical_notes.md): edit those, not the files in `submission/`, then rebuild (below). [`docs/next_steps.md`](docs/next_steps.md) has the task list.

## Repository layout

```
.
├── sptd_code/      1. Original code from the paper's authors
├── notebooks/      2. Our notebooks: the results, and the Phase 1 prototype
├── experiments/    3. Our new code: analysis scripts, cluster jobs, new methods
├── docs/           Notes, plan, setup guide, and the report's text
└── submission/     What goes to Moodle: the report as a notebook, its README, and (generated) data, code and outputs
```

| Folder | Contents |
|---|---|
| `sptd_code/` | The authors' code: `main.py`, `models/`, `sc_methods/`, `utils/`, plus their `README.md` and `sptd_synth.ipynb`. We only made the fixes needed to run it correctly and added a few outputs, all documented in `docs/reproducibility_notes.md`: the epsilon in the entropy `log`, validation sets without augmentation (`utils/datasets_utils.py`), results-folder names that include the training settings (task 2.1), validation predictions at the same checkpoints as test (task 2.2), saving the true labels, the final model's softmax outputs and each run's `config.json`, and two version pins in `requirements.txt`. Running it creates `datasets/`, `results/` and `wandb/` here; these are not in git. |
| `notebooks/` | `results.ipynb`: every result table and figure, read from the analysis output in `experiments/analysis/output/`; it computes nothing itself. `diverse_checkpoint_selection.ipynb`: the Phase 1 prototype on the old seed-42 run, kept unchanged because the Phase 1 documents cite its sections. It reads predictions from `sptd_code/results/` and saves its figure next to itself. |
| `experiments/analysis/` | `sptd_analysis/`, the analysis package: loading any run folder, exact AURC and the other metrics, checkpoint selection, and the rules R0–R6 that detect the initial stage. `run_pipeline.py` runs it on every run and averages over seeds; `check_expectations.py`, `deep_analysis.py`, `phase5_posthoc.py`, `budget_sweep.py`, `budget_posthoc.py`, `cars_food_posthoc.py`, `report_tables.py` and `deep_figures.py` give the numbers, tables and figures of `docs/report/`; `export_data.py` writes each run's predictions to one compact `.npz` file for the submission, which every script can read instead of the run folders (`--results submission/data`); `test_sptd_analysis.py` tests it; `sanity_checks.py` holds the Phase 1 checks on the old seed-42 run. It needs only NumPy and pandas, plus matplotlib for the figures. |
| `experiments/slurm/` | Scripts for the cluster runs (setup, timing job, training job, `submit.sh`); see its `README.md`. `treino2.sh` is the job of the original seed-42 run. |
| `submission/` | The Moodle submission (Phase 8): `report.ipynb` and `technical_notes.md` (built from `docs/report/`), its `README.md`, `requirements.txt` and `slides.txt` are in git. `data/` (the predictions of the 18 runs the report covers, 85 MB: Stanford Cars is left out), `src/` and `training/` (copies of the code) are generated and git-ignored, as is `outputs/`, which the notebook writes when it runs. |
| `docs/` | `reproducibility_notes.md` (bugs found and fixed, in Portuguese), `next_steps.md` (findings and plan), `setup_windows.md` (Windows/conda setup), and `report/` (the report, `report.md`, its technical notes, `technical_notes.md`, and the expectation, results and analysis documents behind them). |

## How to run

Install dependencies with `pip install -r sptd_code/requirements.txt`. On Windows, follow `docs/setup_windows.md`.

**Training** (original code). Run from inside `sptd_code/`, because `main.py` uses paths relative to that folder:

```bash
cd sptd_code
WANDB_MODE=offline python main.py --sc-method nntd --epochs 100 --dataset cifar10 \
  --gpu-id 0 --seed 42 --lr 0.01 --weight-decay 0.0001
```

On the cluster: follow [`experiments/slurm/README.md`](experiments/slurm/README.md).

**Results notebook:** `notebooks/results.ipynb`, the earlier one, reads the tables in `experiments/analysis/output/` and computes nothing. `submission/report.ipynb` replaces it (below).

**Analysis**, from the repository root:

```bash
python experiments/analysis/run_pipeline.py        # every finished run in sptd_code/results/ -> experiments/analysis/output/
python experiments/analysis/deep_analysis.py       # diagnostics -> output/deep/; reports deep_analysis.txt (Phase 4), deep_analysis_phase5.txt and deep_analysis_cars_food.txt (task 5.3)
python experiments/analysis/check_expectations.py  # verdict numbers -> output/check_expectations.txt (Phase 4), check_expectations_phase5.txt and check_expectations_cars_food.txt
python experiments/analysis/phase5_posthoc.py      # post hoc checks for the Phase 5 verdicts -> output/phase5_posthoc.txt
python experiments/analysis/budget_sweep.py        # Phase 7: SPTD with k = 3 to 400 checkpoints -> output/budget_sweep.txt, figures/budget_curve.png
python experiments/analysis/budget_posthoc.py      # post hoc checks for the Phase 7 verdicts -> output/budget_posthoc.txt
python experiments/analysis/cars_food_posthoc.py   # post hoc checks for the task 5.3 verdicts -> output/cars_food_posthoc.txt
python experiments/analysis/report_tables.py       # the report's cross-dataset tables -> output/report_tables.txt
python experiments/analysis/deep_figures.py        # the report's figures -> output/figures/
python experiments/analysis/export_data.py         # each run's predictions -> submission/data/<dataset>_seed<seed>.npz, checked against its folder (Stanford Cars left out)
python experiments/analysis/test_sptd_analysis.py  # tests, a few seconds
python experiments/analysis/sanity_checks.py       # Phase 1 checks on the old seed-42 run
```

**The submission** (Phase 8), from the repository root. `submission/data/` comes from the runs' folders, which only the cluster and the person who copied them back have: to run the notebook elsewhere, get the zip, or its `data/` folder.

```bash
python experiments/analysis/build_notebook.py      # docs/report/ -> submission/report.ipynb (without outputs) and technical_notes.md
python experiments/analysis/make_submission.py     # copies the code into submission/src/ and training/; stops on private details or outside references
cd submission && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 report.ipynb && cd ..   # about 20 minutes
python experiments/analysis/make_submission.py --zip submission.zip   # the file for Moodle (outputs/ left out)
```

`report_notebook.py` holds the code behind the notebook's tables, and the notebook's environment is `submission/requirements.txt`.

## Conventions

- Keep changes to `sptd_code/` minimal (bug fixes, or extra outputs such as saving softmax scores), and record each one in `docs/reproducibility_notes.md` and section 1 of `docs/report/technical_notes.md`.
- Nothing in `submission/` may refer to files outside it, since its readers see only that folder: comments in the code it copies cite `technical_notes.md` or the report, never `docs/`, the plan's tasks (task 5.3 aside, which the notes define) or commits. `build_notebook.py` and `make_submission.py` stop on any such reference.
- New scripts and methods go in `experiments/`, notebooks in `notebooks/`, and notes in `docs/`.
- Run outputs stay in `sptd_code/results/`, which is not in git. Commit only small figures and tables.
