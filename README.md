# Can a few diverse checkpoints replace all of them?

**Checkpoint selection for SPTD, and where it should start.** A group project for *Advanced Topics in Machine Learning* (MSc in Artificial Intelligence) by Eduarda Neves, Simão Gomes and Soraia Costa.

**[Report](submission/report.ipynb)** · **[Technical notes](submission/technical_notes.md)** · **[Slides](submission/G4_presentation.pdf)** · **[The paper](https://arxiv.org/abs/2205.13532)**

## The question

*Selective Prediction via Training Dynamics* (SPTD; Rabanser et al., TMLR 2025) lets a classifier abstain on the inputs it is unsure of. It scores an input by how often, and how late, the checkpoints saved during training disagree with the final model. So scoring one input takes a forward pass through every stored checkpoint: 600–1,100 in our runs. The paper keeps fewer by spacing them evenly, but doesn't say which ones to keep, nor where the "initial burn-in phase" it mentions ends.

We ask how close a few checkpoints chosen for diversity (20 or fewer, 50 at most) get SPTD to its result with all of them, and what that selection needs to work, starting with where in training it should start. We trained 18 ResNet-18 runs on six image datasets (CIFAR-10, CIFAR-100, SVHN, FashionMNIST, GTSRB and Food-101, 3 seeds each), and wrote down our expectations before each of four rounds of results.

## What we found

In these runs, the answer is mostly no.

- **Only on CIFAR-100** do a few diverse checkpoints come within 10% of the test AURC of all of them: 15 of 800, in every seed.
- **On CIFAR-10, SVHN, FashionMNIST and GTSRB,** the best of four selections with 50 checkpoints stays 13–26% above all checkpoints.
- **On Food-101,** which we expected to behave like CIFAR-100, evenly spaced checkpoints beat diverse ones from 10 checkpoints on.
- **Softmax Response,** with one forward pass, does as well as or better than every selection of 50 or fewer on five of the six datasets.
- **Two costs explain the shortfall.** Where selection starts sets a floor: without the first 10% of training, even all the remaining checkpoints are 15–23% worse on SVHN and FashionMNIST, and 6.3–6.8 times worse on GTSRB. And keeping only 20 checkpoints after the start costs a factor of 1.3–1.7 on three of the datasets, whatever the start.
- **Rules that detect the start from the training dynamics** measure when the validation predictions settle, which is too late on CIFAR-100 and right on GTSRB.

![Test AURC of SPTD with k checkpoints over that with all of them, against k, on the six datasets](experiments/analysis/output/figures/budget_curve.png)

*Figure 1 of the report. Test AURC of SPTD with k checkpoints over that with all checkpoints in the same run, against k (log scales; mean of 3 seeds, bands from minimum to maximum). In colour, diverse selection after two of our start rules: R0 10% (solid), after the first 10% of training, and R4 ≥ 70% (dashed), once a checkpoint predicts 70% of the validation points as the final model does. In grey, evenly spaced checkpoints after the first 10% (solid) or over the whole run (dashed). Dotted line: Softmax Response. Grey band: within 10% of all checkpoints.*

## The report

[`submission/report.ipynb`](submission/report.ipynb) is the report: a notebook saved with the outputs of one complete run, so it reads without running anything. Under each table and figure caption, a cell computes it from [`submission/data/`](submission/data), the predictions the 18 runs recorded at every checkpoint (85 MB). [`submission/technical_notes.md`](submission/technical_notes.md) has what the report leaves out: the problems we fixed in the authors' code, more on the data and method, the checks behind each result, how we searched the literature, and our expectation documents as we wrote them, before the results.

`submission/` is the folder we handed in, and it stands on its own: its [`README.md`](submission/README.md) is written for someone who has only that folder.

To run the report again, with Python 3 (tested with 3.14.7, on Linux). The analysis takes about 15–20 minutes with 15 processes, and longer with fewer cores. It writes its tables, text reports and figures to `submission/outputs/`.

```bash
cd submission
python -m venv venv
source venv/bin/activate              # on Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 report.ipynb
```

## Repository layout

```
.
├── submission/     The folder we handed in: the report, its technical notes and slides, and the data and code it runs on
├── sptd_code/      The authors' SPTD code, with the fixes we needed to run it correctly
├── experiments/    Our code: the analysis package and scripts, and the cluster jobs
├── docs/           The report's sources, the documents behind them, and the project's plan
└── notebooks/      Earlier notebooks: the first prototype, and a viewer of the results
```

| Folder | Contents |
|---|---|
| `submission/` | `report.ipynb`, the report, and `technical_notes.md`, both built from `docs/report/`; their `README.md` and `requirements.txt`; the slides, `G4_presentation.pdf`; `data/`, the 18 runs' predictions; and `src/` and `training/`, copies of the analysis and training code made by `make_submission.py`. |
| `sptd_code/` | The authors' code: `main.py`, `models/`, `sc_methods/`, `utils/`, plus their `README.md` and `sptd_synth.ipynb`. We only made the fixes needed to run it correctly and added a few outputs, all listed in `docs/reproducibility_notes.md` and section 1 of the technical notes: the epsilon in the entropy `log`, validation sets without augmentation (`utils/datasets_utils.py`), results-folder names that include the training settings, validation predictions at the same checkpoints as test, saving the true labels, the final model's softmax outputs and each run's `config.json`, and two version pins in `requirements.txt`. Running it creates `datasets/`, `results/` and `wandb/` here, which are not in git. |
| `experiments/analysis/` | `sptd_analysis/`, the analysis package: loading the runs, exact AURC and the other metrics, checkpoint selection, and the rules R0–R6 that detect where selection should start. The scripts listed below compute every number, table and figure of the report with it, and `output/` holds what they wrote: tables, text reports and figures. It needs only NumPy and pandas, plus matplotlib for the figures. |
| `experiments/slurm/` | The scripts for the cluster runs: setting up the environment and downloading the datasets, a timing job, the training job and `submit.sh`. Its [`README.md`](experiments/slurm/README.md) explains each step. `treino2.sh` is the job of our first run. |
| `docs/` | `report/`: the report's text (`report.md`) and technical notes (`technical_notes.md`), and the expectation, results and analysis documents behind them. Files named `cars_food` are from the last round, planned with Food-101 and Stanford Cars: the Stanford Cars runs didn't train, so the report leaves that dataset out. Also `next_steps.md`, the project's plan and findings; `reproducibility_notes.md`, the problems we found in the authors' code and how we fixed them (in Portuguese); and `setup_windows.md`, a Windows and conda setup. |
| `notebooks/` | `diverse_checkpoint_selection.ipynb`, the first prototype on our first CIFAR-10 run, kept unchanged because early documents cite its sections; and `results.ipynb`, an earlier viewer of the tables in `experiments/analysis/output/`, which the report replaces. |

## Reproducing the results from scratch

The report starts from the recorded predictions because training the 18 runs took dozens of GPU-hours on a SLURM cluster, and the datasets take about 6 GB.

**Training** uses the authors' code. Install its dependencies with `pip install -r sptd_code/requirements.txt` (on Windows, follow [`docs/setup_windows.md`](docs/setup_windows.md)), and run from inside `sptd_code/`, since `main.py` uses paths relative to that folder:

```bash
cd sptd_code
WANDB_MODE=offline python main.py --sc-method nntd --epochs 100 --dataset cifar10 \
  --gpu-id 0 --seed 42 --lr 0.01 --weight-decay 0.0001
```

On a SLURM cluster, follow [`experiments/slurm/README.md`](experiments/slurm/README.md).

**The analysis** runs from the repository root. The scripts that read the runs take them from `sptd_code/results/`, or from the predictions in git with `--results submission/data`.

```bash
python experiments/analysis/run_pipeline.py        # every finished run -> experiments/analysis/output/
python experiments/analysis/deep_analysis.py       # diagnostics -> output/deep/ and the deep_analysis*.txt reports
python experiments/analysis/check_expectations.py  # the numbers behind each verdict -> output/check_expectations*.txt
python experiments/analysis/phase5_posthoc.py      # post hoc checks for the FashionMNIST and GTSRB verdicts -> output/phase5_posthoc.txt
python experiments/analysis/budget_sweep.py        # SPTD with k = 3 to 400 checkpoints -> output/budget_sweep.txt, figures/budget_curve.png
python experiments/analysis/budget_posthoc.py      # post hoc checks for the budget sweep's verdicts -> output/budget_posthoc.txt
python experiments/analysis/cars_food_posthoc.py   # post hoc checks for the last round's verdicts -> output/cars_food_posthoc.txt
python experiments/analysis/report_tables.py       # the report's cross-dataset tables -> output/report_tables.txt
python experiments/analysis/deep_figures.py        # the report's figures -> output/figures/
python experiments/analysis/export_data.py         # each run's predictions -> submission/data/<dataset>_seed<seed>.npz, checked against its folder
python experiments/analysis/test_sptd_analysis.py  # the tests, a few seconds
python experiments/analysis/sanity_checks.py       # the checks on our first run
```

**The submission** is built from the repository. Edit `docs/report/report.md` and `docs/report/technical_notes.md`, not the files in `submission/`, then:

```bash
python experiments/analysis/build_notebook.py      # docs/report/ -> submission/report.ipynb (without outputs) and technical_notes.md
python experiments/analysis/make_submission.py     # copies the code into submission/src/ and training/; stops on private details or outside references
cd submission && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 report.ipynb && cd ..   # about 20 minutes
python experiments/analysis/make_submission.py --zip submission.zip   # the zip, with submission/ as its top folder (outputs/ left out)
```

To check the sources without touching `submission/`, build into another folder with `--out`. `report_notebook.py` holds the code behind the notebook's tables, and the notebook's environment is `submission/requirements.txt`.

## Conventions

- Keep changes to `sptd_code/` minimal (bug fixes, or extra outputs such as saving softmax scores), and record each one in `docs/reproducibility_notes.md` and section 1 of `docs/report/technical_notes.md`.
- Nothing in `submission/` may refer to files outside it, since its readers see only that folder: comments in the code it copies cite `technical_notes.md` or the report, never `docs/`, the plan's tasks (task 5.3 aside, which the notes define) or commits. `build_notebook.py` and `make_submission.py` stop on any such reference.
- New scripts and methods go in `experiments/`, notebooks in `notebooks/`, and notes in `docs/`.
- Run outputs stay in `sptd_code/results/`, which is not in git. Commit only small figures and tables.

## Credits

SPTD and the code in `sptd_code/` are the work of the paper's authors: Rabanser, S., et al. (2025). Selective prediction via training dynamics. *Transactions on Machine Learning Research*. [arXiv:2205.13532](https://arxiv.org/abs/2205.13532). The rest of this repository is by Group 4: Eduarda Neves, Simão Gomes and Soraia Costa.
