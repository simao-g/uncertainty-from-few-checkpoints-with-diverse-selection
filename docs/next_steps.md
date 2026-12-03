# Next Steps: Diverse Checkpoint Selection with a Detected Initial Stage

*Last updated: after the last class before delivery (December 2026)*

**Assignment:** pick a paper, find a limitation, and try to correct it (MSc AI, Advanced Topics in ML).
**Paper:** Rabanser et al., *Selective Prediction via Training Dynamics* (SPTD), TMLR 2025 ([arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)).

## TL;DR

- **Teachers' feedback:** "Don't focus on doing a lot of things, just do one thing in a correct and fully explored way." Run experiments on other datasets, not just one. Test different ways to define the "initial stage" that diverse selection skips, for example by checking whether the last 2–3 checkpoints still change a lot, instead of skipping a fixed percentage of training.
- **The one thing:** diverse checkpoint selection for SPTD, with the initial stage **detected from the training dynamics** instead of set by hand, evaluated on CIFAR-10, CIFAR-100 and SVHN with 3 seeds each.
- **Research question:** how should the initial stage be detected so that diverse selection works without a hand-tuned warmup fraction? And once it is, does diversity add anything beyond picking the right part of training?
- **Teacher's feedback in the last class:**
  - stay with image datasets; more than 3 would be good, but adding them is the last priority;
  - the main work, in order: (1) write down expectations for each rule R0–R6, (2) compare the results with them, (3) analyse in depth what worked and why, and what didn't and why;
  - conclusions must be drawn from the data (what we observed in these runs), not presented as properties of the method itself.
- **Done:** Phase 1 (one CIFAR-10 run: the motivation and the tools, section 1) and Phase 2 (infrastructure and the analysis pipeline).
- **Next:**
  1. Phase 3: finish the cluster runs.
  2. Phase 4: expectations first, committed before anyone looks at the new results; then the experiments, the comparison with the expectations, and the deep analysis.
  3. Phase 5: extra image datasets, only if time allows.
  4. Phase 6: the report.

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
  - validation and test exact AURC for diverse selection after each rule, random and evenly spaced picks after the same start (task 4.7), the setting chosen on validation (task 4.6), and the baselines (uniform, random, last k epochs, all checkpoints, SR);
  - the training-dynamics curves for the figure in task 4.9;
  - means and sd over seeds.

  `sanity_checks.py` now imports the shared functions from the package; its output is unchanged. The notebook still has its own code: it gets rewritten to read the pipeline's CSVs once the new runs are back (task 4.12).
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

### Phase 4: expectations, experiments and analysis (the main work)

**Order matters.** Tasks 4.1–4.2 are written and committed to git *before* the pipeline runs on the new results, and nobody looks at the new numbers until then. The commit date shows the expectations weren't fitted to the results. Caveat to state in the report: some expectations are informed by the old seed-42 run, which we have seen (with augmented validation).

**Expectations (before any new results):**

- [x] **4.1** Write `docs/report/expectations.md`. For each rule R0–R6 and each dataset, predictions that can be checked as right or wrong:
  - **where it starts:** the epoch, or "never triggers", and how it compares across datasets and with the first learning-rate drop (epoch 25);
  - **how well it does:** test AURC compared with R0 at 10%, and with random and evenly spaced picks after the same start;
  - **how it could fail:** for example, never triggering, or starting too early or too late;
  - **why:** the reasoning, and the Phase 1 evidence behind it.

  Plus expectations about the whole study, for example whether diversity beats random picks after a good start, and which rule should work best overall.
- [x] **4.2** Review the expectations together, then commit them. Only then copy the results back and run the pipeline. Committed in 2723cd5 (2026-12-02 12:49 UTC), before any new results were looked at.

**Experiments:**

- [x] **4.3** Where each rule ends the initial stage, per dataset and seed. Do the rules agree with each other? Do they line up with the learning-rate drops? Done: `rule_starts.csv`; verdicts in `results_vs_expectations.md`; why they start where they do, and how they cluster right after the drops, in `deep_analysis.md` section 2.
- [x] **4.4** **AURC as a function of the start (central analysis).** Run diverse selection starting at every epoch from 0 to about 60, per dataset and k, and plot test AURC against the starting epoch. Each rule becomes a point on this curve, so whether it worked can be read off directly: did it land in the low part of the curve for that dataset? In the pipeline: `start_curve.csv` and `start_curve_summary.csv`. Done: figure `output/figures/start_curve.png`; read in `results_vs_expectations.md` (H1, H2) and explained in `deep_analysis.md` section 1.
- [x] **4.5** Diverse selection under each rule with 3, 5 and 10 checkpoints. Compare against:
  - uniform;
  - random (mean ± sd over many draws);
  - the last k epochs;
  - R0 at 10%;
  - SR, as a reference row.

  Done: `results.csv` and `summary.csv`; verdicts in `results_vs_expectations.md`.
- [x] **4.6** Sensitivity: how results change with each rule's settings. Choose the settings on validation only, then evaluate on test once. Done: method `diverse, setting chosen on validation`; S2 in `results_vs_expectations.md`; how well validation ranks the starts in `deep_analysis.md` section 5.
- [x] **4.7** Diversity vs training phase: under each rule, random and evenly spaced picks from the same set of candidate checkpoints. Also add the control from hypothesis H3 in `expectations.md`: the second-to-last checkpoint plus k − 1 random picks within the first 25 epochs after the start (in the pipeline as method `random in 25 epochs after start`). Done, plus two controls that stop at the next drop (`output/deep/controls.csv`); `deep_analysis.md` section 3.
- [x] **4.8** Report mean ± sd across seeds per dataset, with paired bootstrap intervals for the key comparisons. Done: mean ± sd in `summary.csv`; paired bootstrap intervals for each rule against R0 10% and for SPTD with all checkpoints against SR in `output/deep/`; `deep_analysis.md` sections 4 and 6.
- [x] **4.9** Figure: the change rate over training for each dataset, marking where each rule ends the initial stage, the learning-rate drops, and the checkpoints diverse selection picks. Done as two figures, drawn by `deep_figures.py`: `output/figures/rule_quantity.png` (R1's change rate, its starts and the drops) and `picks.png` (where seven rules start and what diverse selection picks).

**Comparison and analysis:**

- [x] **4.10** Expectations vs results (`docs/report/results_vs_expectations.md`; numbers from `experiments/analysis/check_expectations.py`): a table with one row per expectation from 4.1. Columns: what we expected, what happened, and a verdict (confirmed, partly, refuted). Corrected on 2026-12-03: the CIFAR-100 control counts now leave out R1 m=2 < 5%, which starts in one seed only (20 of 21 rules instead of 21 of 22).
- [x] **4.11** Deep analysis, the main part of the report. For each rule: what worked and why, what didn't and why. Every "why" must point to evidence from the runs:
  - the change-rate curves;
  - where the rule's start lands on the AURC-vs-start curve (4.4);
  - which checkpoints were picked;
  - consistency across seeds;
  - diverse vs random and evenly spaced picks after the same start;
  - score ties.

  Explanations we suspect but didn't test are labelled as such.

  Done: `docs/report/deep_analysis.md`. Numbers from `experiments/analysis/deep_analysis.py` (saved in `output/deep_analysis.txt`), figures from `deep_figures.py`. Its section 8 adds predictions for the Phase 5 runs, written before their results.
- [ ] **4.12** Rewrite the notebook to read the pipeline's CSVs and only show results (left over from task 2.4).

**How conclusions are worded** (teacher's feedback): they are statements about what we observed, not general properties of diverse selection or of SPTD.
- Each conclusion names its scope: these datasets, ResNet-18, 100 epochs, a learning rate halved every 25 epochs, 3 seeds.
- Observed facts are kept apart from suspected explanations.
- The report says explicitly what the results don't show, for example anything about other schedules, architectures or training lengths.

### Phase 5: more image datasets (last priority)

The teacher asked to stay with images; more than 3 datasets would be good, but only once Phase 4 is done. The code already has loaders for MNIST, FashionMNIST, GTSRB, Stanford Cars, Food-101 and ImageNet.

- [x] **5.1** FashionMNIST and GTSRB: small and cheap to train, and different from CIFAR (grayscale clothing; 43 traffic-sign classes). Done:
  - **Cluster scripts:** `setup.sh` downloads both datasets, `submit.sh extra` submits the 6 runs, and each run is checked for its dataset before submission.
  - **FashionMNIST:** a 1-epoch CPU run with the cluster's settings works. It records 9 checkpoints per epoch on validation and test (so T = 900), and reaches 87% test accuracy after 1 epoch.
  - **GTSRB:** torchvision's only source (`sid.erda.dk`) refused connections from the laptop and the cluster on 2026-12-02. So `experiments/slurm/gtsrb_from_zenodo.py` builds it from the Zenodo copy (record 13741936, MD5 checked): the same images repackaged as PNGs, converted losslessly to torchvision's layout. `setup.sh` uses it as a fallback.
    - **Checks against the project's loader:** 39,209 training and 12,630 test images, 43 classes, 210–2,250 training images per class; the first test image is class 16, as in the official label file; the mean colour matches the loader's normalisation constants.
    - **For the report:** it is a third-party copy. It can't be checked byte-for-byte against the original zips, whose server is down.
  - **No augmentation:** unlike CIFAR and SVHN, the code trains both datasets without data augmentation, so the setups differ. To mention in the report.
- [ ] **5.2** 3 seeds each on the cluster, then the Phase 4 pipeline unchanged.
  - [x] Runs submitted on 2026-12-02.
  - [x] Expectations written before any results: `docs/report/expectations_phase5.md`. Commit it before running the analysis on the new runs.
  - [x] `check_expectations.py` knows the new datasets' checkpoints per epoch: 9 for FashionMNIST (T = 900) and 6 for GTSRB (T = 600). Its Phase 4 output is unchanged.
  - [ ] Copy the runs back, run `run_pipeline.py`, `check_expectations.py` and `deep_analysis.py`, then write the verdicts (as in 4.10), including predictions M1–M6 of `deep_analysis.md` section 8.
  - **GTSRB's validation set leaks:** the code splits individual images at random, but GTSRB's training images come in tracks of about 30 frames of the same sign. Every validation image has near-duplicates in training, while the test set comes from separate tracks. We keep it, since changing it would mean retraining, and report it. The expectations document says what it should change.
- [ ] **5.3** Optional, only with time to spare: Stanford Cars or Food-101. Their images are larger, so runs take much longer.

MNIST is left out: the model makes so few errors that selective prediction has little to show.

### Phase 6: report

- [ ] **6.1** Method section: diverse selection and the rules for detecting the initial stage.
- [ ] **6.2** Update `docs/report/limitation.md` and `setup.md` for the new focus and the new runs.
- [ ] **6.3** Expectations, results per dataset, expectations vs results, the deep analysis, limitations of our study, and the reproducibility appendix.

## 5. Report outline

1. Paper and reproduction summary (full notes in the appendix)
2. Limitation: SPTD doesn't say which checkpoints to keep, and a diversity-based choice depends on an undefined "initial stage"
3. Evaluation metrics (draft: `docs/report/metrics.md`)
4. Method: diverse selection with a detected initial stage (rules R0–R6)
5. Expectations for each rule, written before the results (task 4.1)
6. Experiments: CIFAR-10, CIFAR-100, SVHN (plus FashionMNIST and GTSRB if done), 3 seeds each; AURC against the starting epoch as the central figure
7. Expectations vs results (task 4.10)
8. Deep analysis: what worked and why, what didn't and why, with evidence from the runs (task 4.11); ablations (diversity vs training phase, rule settings)
9. Scope of the conclusions and limitations of our study: what the results don't show
10. Side findings (SR's float32 ties, SPTD vs SR under a budget)
11. Appendix: reproducibility audit (`docs/reproducibility_notes.md`)

## 6. Open decisions

- **Validation granularity (task 2.2):** decided, yes.
- **Extra datasets:** decided, FashionMNIST and GTSRB, last priority (Phase 5).
- **Expectations before results:** decided; committed before the pipeline runs on the new results (task 4.2).
- **AURC vs starting epoch as the central analysis:** decided (task 4.4).
- **Seeds:** decided, 3 per dataset (9 runs, about 60–70 GPU-hours, about 30 hours of wall-clock time with 2 runs in parallel). There's no GPU-hour quota. The one risk is SVHN against the 12-hour job limit, which the 2-epoch timing run checks (section 4, Phase 3).

## References

- Rabanser et al. *Selective Prediction via Training Dynamics.* TMLR 2025. [arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)
- Geifman & El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
- Gonzalez. *Clustering to Minimize the Maximum Intercluster Distance.* Theoretical Computer Science, 1985 (farthest-first / k-center).
- Satopää et al. *Finding a "Kneedle" in a Haystack: Detecting Knee Points in System Behavior.* ICDCS Workshops, 2011 (knee detection, rule R3).
- Toneva et al. *An Empirical Study of Example Forgetting during Deep Neural Network Learning.* ICLR 2019.
- Jiang et al. (2020): the paper's source for "difficult examples are learned later". Take the exact reference from its bibliography.
