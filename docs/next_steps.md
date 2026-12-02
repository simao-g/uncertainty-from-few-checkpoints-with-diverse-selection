# Next Steps: Diverse Checkpoint Selection with a Detected Initial Stage

*Last updated: after the presentation (November 2026)*

**Assignment:** pick a paper, find a limitation, and try to correct it (MSc AI, Advanced Topics in ML).
**Paper:** Rabanser et al., *Selective Prediction via Training Dynamics* (SPTD), TMLR 2025 ([arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)).

## TL;DR

- **Teachers' feedback:** "Don't focus on doing a lot of things, just do one thing in a correct and fully explored way." Run experiments on other datasets, not just one. Test different ways to define the "initial stage" that diverse selection skips, for example by checking whether the last 2–3 checkpoints still change a lot, instead of skipping a fixed percentage of training.
- **The one thing:** diverse checkpoint selection for SPTD, with the initial stage **detected from the training dynamics** instead of set by hand, evaluated on CIFAR-10, CIFAR-100 and SVHN with 3 seeds each.
- **Research question:** how should the initial stage be detected so that diverse selection works without a hand-tuned warmup fraction? And once it is, does diversity add anything beyond picking the right part of training?
- **Phase 1 is done** (one CIFAR-10 run) and gives the motivation and the tools (section 1).
- **Next:** infrastructure (Phase 2, no training), then the cluster runs (Phase 3), then the experiments (Phase 4).

## 1. What Phase 1 found (CIFAR-10, seed 42)

Details and numbers are in `notebooks/diverse_checkpoint_selection.ipynb`, sections 6b and 8b–8i, and in `experiments/analysis/sanity_checks.py`.

| Finding | Evidence | Why it matters now |
|---|---|---|
| Diverse selection beats uniform selection | AURC difference −0.015 at 3 checkpoints, 95% interval excludes 0 (8h) | The method works |
| Its picks all come from early-to-mid training (epochs 10–24), after the 10% warmup cut | 8b | The warmup definition decides where it looks |
| With no warmup it picks near-random checkpoints (epochs 0–4) and does much worse | 6b | Some initial stage must be skipped |
| The 10% cut was chosen with the test set in view; validation picked 40%, which did worse than random | 8d | **A fixed fraction is fragile: the reason for this plan** |
| Random or evenly spaced picks from a window chosen on validation do as well as diverse | 8b, 8h (intervals include 0) | Diversity vs training phase must be tested under each rule |
| Validation images were augmented in the original code; now fixed | Problem 5 in `reproducibility_notes.md` | All tuning needs the new runs |
| Tools: exact AURC, the paper's selective accuracy, ties analysis, controls, paired bootstrap | 8c, 8f, 8h; `docs/report/metrics.md` | Reused for every dataset |

Side findings that stay out of the main story (one paragraph in the discussion or the appendix):

- With 10 or fewer checkpoints, SPTD loses to Softmax Response (SR) (8e). SR stays in the tables as a reference row.
- The original code computes SR as 1 − max p in float32, which ties 57% of our test points. The paper's Table 1 shows the matching plateau: CIFAR-10 SR accuracy is flat at 98.5–98.7% from 70% coverage down to 10%.
- The weighting exponent barely matters (8g).
- Combining SPTD with SR helps only with about 100 or more checkpoints (8i, exploratory).

## 2. What the paper covers

From the arXiv v4 HTML version; check against the PDF before citing.

- **Cost:** Table 2 lists SPTD's storage and inference cost as O(T) in the number of checkpoints T.
- **Number of checkpoints:** Sec. 4.1, "Checkpoint Selection Strategy" (Fig. 6): 25–50 checkpoints work well. The paper doesn't say *which* checkpoints to keep; the released code only supports keeping every n-th one.
- **Initial stage:** Sec. 3.3.2 mentions an "initial burn-in phase" in training dynamics but doesn't define it. That's the gap this plan fills for checkpoint selection.
- **Setup:** CIFAR-10 uses T = 1600 checkpoints (200 epochs) and weighting exponent k = 2 (Table 3). We use 100 epochs (T = 800) and k = 3. Results don't depend on k (8g).

## 3. Rules for detecting the initial stage

Each rule decides the first checkpoint that diverse selection may pick. All rules use validation predictions only; none looks at the test set.

| Rule | The initial stage ends at the first checkpoint where… | Settings to explore |
|---|---|---|
| R0. Fixed fraction (current) | a fixed share of training has passed | 0, 5, 10, 20, 30% |
| R1. Recent change (the teachers' suggestion) | the share of validation points whose predicted class changes between consecutive checkpoints, averaged over the last m checkpoints, falls below a threshold | m = 2, 3; threshold 5–20% |
| R2. Relative change | that change rate falls below a fraction of its value at the start of training, so it adapts to each dataset | fraction = 0.25, 0.5 |
| R3. Knee | the change-rate curve stops falling quickly (elbow detection, for example Kneedle) | none |
| R4. Agreement with the final model | the share of validation points already predicted as the final model does exceeds a threshold | 70–90% |
| R5. Validation accuracy (uses labels) | validation accuracy reaches a fraction of its final value | 90–98% |
| R6. Learning-rate schedule (reference only) | the first learning-rate drop | none; needs knowledge of the schedule |

R1–R4 need no labels, like the diverse method itself. R5 is a labelled comparison and R6 an oracle-like reference.

## 4. Task list

### Phase 1: one-run analysis (done)

Tasks 1.1–1.8 (see the git history): limitation draft, controls, ties analysis, validation-only design choices, Softmax Response baseline, final metrics, weighting exponent, bootstrap intervals. Report drafts: `docs/report/limitation.md`, `metrics.md`, `setup.md`.

### Phase 2: infrastructure (no training)

- [x] **2.1** Fix the results-folder collision in `determine_derived_params` (`main.py:76–120`): the folder name now includes the training settings and a results version (`RESULTS_VERSION`), so a run with other settings or older code never reloads an old one (Problem 4). Each run also saves its settings in `config.json`.
- [x] **2.2** Record validation predictions every 50 batches, like test, so validation and test checkpoints line up exactly (`main.py:202–211`). Results version v3. Tested on CPU: a unit test with identical validation and test data gives identical predictions at every checkpoint, and a 3-epoch run on the synthetic `2d_gauss` dataset gives the same number of checkpoints on both. Expected to make runs about 20% longer; the timing job in 2.3 measures it.
- [x] **2.3** Cluster scripts in `experiments/slurm/`, with the settings of the seed-42 run; instructions in its `README.md`. `setup.sh` creates the environment and downloads the datasets. `submit.sh` submits the timing jobs, all 9 runs, or chosen runs. `train.sh` and `timing.sh` are the jobs. `config.sh` holds the one path to set. Tested locally with stand-ins for SLURM, the clock and Python: what gets submitted, the exact `main.py` command (checked against its parser), and the timing estimates. Environment fixes: `sentry-sdk<2` and `setuptools<70` (Problem 6), and the CUDA 11.8 build of PyTorch 2.0.0 for the H100s.
- [x] **2.4** Move the notebook's analysis into a module in `experiments/` that runs on any results folder and aggregates results across seeds and datasets. Done as the package `experiments/analysis/sptd_analysis/`, run by `experiments/analysis/run_pipeline.py`. It reads each run's settings from `config.json`, handles both the old run (one validation checkpoint per epoch) and the new aligned runs, and writes CSVs:
  - where each rule ends the initial stage;
  - validation and test exact AURC for diverse selection after each rule, random and evenly spaced picks after the same start (task 4.4), the setting chosen on validation (task 4.3), and the baselines (uniform, random, last k epochs, all checkpoints, SR);
  - the training-dynamics curves for the figure in task 4.6;
  - means and sd over seeds.

  `sanity_checks.py` now imports the shared functions from the package; its output is unchanged. The notebook still has its own code: it gets rewritten to read the pipeline's CSVs once the new runs are back (Phase 4).
- [x] **2.5** Rules R0–R6 (section 3) in `sptd_analysis/rules.py`, with the settings listed there. Change rates are measured over one epoch, so thresholds mean the same for any checkpoint frequency. R2 compares with the peak of the change rate (3-epoch mean); R3 runs Kneedle on that curve from its peak on. A rule that never triggers is reported as such, not replaced.
- [x] **2.6** Tested:
  - `test_sptd_analysis.py`: a synthetic run whose rule starts are worked out by hand, a brute-force check of the Hamming distances and the exact AURC, and loading through `config.json`;
  - the seed-42 run: the pipeline reproduces the Phase 1 numbers (for example SR 0.0175, all 800 checkpoints 0.0170, diverse at R0 10% 0.0487 for k = 3 and 0.0309 for k = 10). It takes about 12 s per run.

  Its validation predictions are augmented, so this checks the code, not the results.

### Phase 3: training runs (cluster)

- [ ] **3.1** CIFAR-10, seeds 42, 43 and 44. Seed 42 is re-run, because its validation predictions were augmented.
- [ ] **3.2** CIFAR-100, seeds 42, 43 and 44.
- [ ] **3.3** SVHN, seeds 42, 43 and 44.

All runs use 100 epochs and the seed-42 settings: SGD with learning rate 0.01, momentum 0.9 and weight decay 1e-4, the learning rate halved every 25 epochs, and validation without augmentation. `--log-checkpoints` isn't needed.

**Cluster constraints** (from the cluster README):
- **Jobs:** students use partition `normal` with QoS `gpu_batch`, batch jobs only. The README says 16 hours per job, but the QoS actually enforces **12 hours** (`sacctmgr`, checked November 2026). Per user: at most **2 GPUs in use at once** (so 2 one-GPU runs in parallel) and at most **10 jobs submitted** at once. There's no GPU-hour quota. The partition has 10 GPUs (2 + 4 L40S, 4 H100).
- **Run times:** unknown on the cluster's GPUs. The 5–6 h estimate for CIFAR came from a laptop, and SVHN has 1.6 times as many training images. The timing jobs (`experiments/slurm/submit.sh timing`) measure the time per epoch on an L40S and an H100 before anything else is submitted. A run that hits the 12-hour limit continues where it stopped when it is submitted again.
- **GPUs:** the CUDA 11.7 build of PyTorch in `requirements.txt` doesn't run on the H100s, so the cluster uses the CUDA 11.8 build of the same version (Problem 6 in `docs/reproducibility_notes.md`).
- **Plan:** submit all 9 runs at once (within the 10-job limit); they run 2 at a time, so about 30 hours of wall-clock time in total.
- **Testing scripts:** partition `fast` (CPU only, 30 min) is for checking that a script starts, not for training.
- **Disk:** home is limited to 10 GB, so the environment, datasets and results (about 8 GB) go in `/data/01/<username>/sptd` (`experiments/slurm/config.sh`). All students share `/data/01`, so each user has their own folder.
- **Resources:** a job gets 1 CPU and 1 GB of memory unless it asks for more, which would crash a training run; ours ask for 8 CPUs and 32 GB.

### Phase 4: experiments

- [ ] **4.1** Where each rule ends the initial stage, per dataset and seed. Do the rules agree with each other? Do they line up with the learning-rate drops?
- [ ] **4.2** Diverse selection under each rule with 3, 5 and 10 checkpoints. Compare against uniform, random (mean ± sd over many draws), the last B epochs and R0 at 10%, with SR as a reference row.
- [ ] **4.3** Sensitivity: how results change with each rule's settings. Choose the settings on validation only, then evaluate on test once.
- [ ] **4.4** Diversity vs training phase: under each rule, random and evenly spaced picks from the same set of candidate checkpoints.
- [ ] **4.5** Report mean ± sd across seeds per dataset, with paired bootstrap intervals for the key comparisons.
- [ ] **4.6** Figure: the change rate over training for each dataset, marking where each rule ends the initial stage, the learning-rate drops, and the checkpoints diverse selection picks.

### Phase 5: other kinds of data (optional)

The teachers suggested going beyond images. The code's only non-image loader is a breast-cancer table with about 700 samples (about 70 test points), too small for selective classification. MIMIC and eICU are listed but have no loader and need credentialed access. So this needs a new data loader and a small model:

- [ ] **5.1** Tabular data: a larger UCI dataset (for example Adult or Covertype) with a small MLP.
- [ ] **5.2** Text: a news or sentiment classification dataset (for example AG News) with a small text model.
- [ ] **5.3** Run the Phase 4 pipeline unchanged on them, with at least 2 seeds.

Only start this once Phases 2–4 are done on the image datasets.

### Phase 6: report

- [ ] **6.1** Method section: diverse selection and the rules for detecting the initial stage.
- [ ] **6.2** Update `docs/report/limitation.md` and `setup.md` for the new focus and the new runs.
- [ ] **6.3** Results per dataset, ablations, limitations of our study, and the reproducibility appendix.

## 5. Report outline

1. Paper and reproduction summary (full notes in the appendix)
2. Limitation: SPTD doesn't say which checkpoints to keep, and a diversity-based choice depends on an undefined "initial stage"
3. Evaluation metrics (draft: `docs/report/metrics.md`)
4. Method: diverse selection with a detected initial stage (rules R0–R6)
5. Experiments: CIFAR-10, CIFAR-100, SVHN, 3 seeds each
6. Ablations: diversity vs training phase, rule settings, weighting exponent
7. What didn't work, and side findings (SR's float32 ties, SPTD vs SR under a budget)
8. Limitations of our study
9. Appendix: reproducibility audit (`docs/reproducibility_notes.md`)

## 6. Open decisions

- **Validation granularity (task 2.2):** decided, yes.
- **Seeds:** decided, 3 per dataset (9 runs, about 60–70 GPU-hours, about 30 hours of wall-clock time with 2 runs in parallel). There's no GPU-hour quota. The one risk is SVHN against the 12-hour job limit, which the 2-epoch timing run checks (section 4, Phase 3).

## References

- Rabanser et al. *Selective Prediction via Training Dynamics.* TMLR 2025. [arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)
- Geifman & El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
- Gonzalez. *Clustering to Minimize the Maximum Intercluster Distance.* Theoretical Computer Science, 1985 (farthest-first / k-center).
- Satopää et al. *Finding a "Kneedle" in a Haystack: Detecting Knee Points in System Behavior.* ICDCS Workshops, 2011 (knee detection, rule R3).
- Toneva et al. *An Empirical Study of Example Forgetting during Deep Neural Network Learning.* ICLR 2019.
- Jiang et al. (2020): the paper's source for "difficult examples are learned later". Take the exact reference from its bibliography.
