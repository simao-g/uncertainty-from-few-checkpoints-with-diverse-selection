# Next Steps: Diverse Checkpoint Selection with a Detected Initial Stage

*Last updated: 2026-12-09. Phases 1–7 and task 5.3 are done. The report covers the 18 runs on six datasets: on Food-101 a few diverse checkpoints don't get close and evenly spaced ones do better. Stanford Cars, whose runs didn't train, was removed from the report and the submission on 2026-12-06 (task 8.6); its analysis stays in `docs/report/results_vs_expectations_cars_food.md`. Phase 8 is done: `submission/` is built and checked from the zip in a fresh environment, with the report as a notebook saved with its outputs ([`submission/report.ipynb`](../submission/report.ipynb), text from [`docs/report/report.md`](report/report.md)). Handed to the group on 2026-12-06 for its review of the notebook and of the literature review (task 6.4), and for the slides. Submitted on 2026-12-09: the last edits were made in `submission/` itself, then ported back, so `docs/report/` builds it exactly again (task 8.8). The project is concluded.*

**Assignment:** pick a paper, find a limitation, and try to correct it (MSc AI, Advanced Topics in ML).
**Paper:** Rabanser et al., *Selective Prediction via Training Dynamics* (SPTD), TMLR 2025 ([arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)).

## TL;DR

- **Teachers' feedback:** "Don't focus on doing a lot of things, just do one thing in a correct and fully explored way." Run experiments on other datasets, not just one. Test different ways to define the "initial stage" that diverse selection skips, for example by checking whether the last 2–3 checkpoints still change a lot, instead of skipping a fixed percentage of training.
- **The one thing:** SPTD scores each input with every checkpoint saved during training (T = 600–1,100 here). Can a few checkpoints chosen for diversity rank as well as all of them? That is the starting question. Diverse selection must skip an initial stage, so Phases 4 and 5 studied how to **detect it from the training dynamics** instead of setting it by hand, on CIFAR-10, CIFAR-100 and SVHN (Phase 4), then FashionMNIST and GTSRB (Phase 5), 3 seeds each. Phase 7 measures how many checkpoints it takes.
- **Research question** (refocused on 2026-12-04): how close can very few checkpoints chosen for diversity (20 or fewer, 50 at most, of T = 600–1,100) get to SPTD with all of them, and how many does it take? The start rules are a means to that: they answer what diverse selection needs to work, and whether diversity adds anything beyond picking the right part of training.
- **Teacher's feedback in the last class:**
  - stay with image datasets; more than 3 would be good, but adding them is the last priority;
  - the main work, in order: (1) write down expectations for each rule R0–R6, (2) compare the results with them, (3) analyse in depth what worked and why, and what didn't and why;
  - conclusions must be drawn from the data (what we observed in these runs), not presented as properties of the method itself.
- **Done:**
  - Phase 1: one CIFAR-10 run, which gave the motivation and the tools (section 1);
  - Phase 2: the infrastructure and the analysis pipeline;
  - Phase 3: the 9 training runs;
  - Phase 4: expectations committed first, then the comparison with the results and the deep analysis. Main findings in the next section; every table and figure in `notebooks/results.ipynb`.
  - Phase 5: FashionMNIST and GTSRB, checked against predictions committed before their results. They changed the story: see "What Phase 5 found".
  - Phase 6: the report, drafted in `docs/report/report.md` from the documents of Phases 4 and 5; every table cell checked against the analysis output. After Phase 7, re-centered on the starting question, with the budget sweep as its main result (task 6.5).
  - Phase 7: the budget sweep on the 15 runs, checked against expectations committed before its script was written. In these runs, a few diverse checkpoints get SPTD within 10% of all of them only on CIFAR-100: see "What Phase 7 found".
  - Task 5.3: Food-101 and Stanford Cars, checked against expectations N1–N8 committed before the runs. On Food-101, a few diverse checkpoints don't get close, and evenly spaced picks do better from k = 10. Stanford Cars didn't train: see "What task 5.3 found". It stays as runs that didn't train, and both datasets are in the report (2026-12-06).
  - Phase 8: `submission/`, with the report as a notebook that runs the whole analysis from the recorded predictions, saved with its outputs, and checked from the zip in a fresh environment (see Phase 8).
- **Next (the group, from 2026-12-06):**
  - The review (task 6.4): read `submission/report.ipynb`, add the authors, check the literature review against the papers (section 2.4, task 6.6), and the paper's quotes against the PDF. The note for the group at the top of `report.md` lists what to check; it is not in the notebook.
  - Any change to the text goes in `docs/report/report.md`, never in the notebook. Then rebuild, execute and zip, as in the repository's README ("The submission"): about 25 minutes, and it needs `submission/data/`, which is not in git (it comes in the zip).
  - The slides; then the zip on Moodle.

## What Phase 4 found

The 9 runs: CIFAR-10, CIFAR-100 and SVHN, seeds 42–44; ResNet-18, 100 epochs, learning rate halved after epochs 25, 50 and 75. Each finding describes these runs, not the method in general. Verdicts against the expectations are in `docs/report/results_vs_expectations.md`, the explanations in `docs/report/deep_analysis.md`.

| Finding | Where |
|---|---|
| **The useful checkpoints are in the first learning-rate phase, after a short initial stage.** Test AURC is lowest when diverse selection starts at about epochs 2–5 (SVHN), 7–20 (CIFAR-10) or 7–12 (CIFAR-100), and jumps each time the start passes a drop. | H2; `deep_analysis.md` section 1 |
| **Why:** a checkpoint helps SPTD when it disagrees with the final model on the final model's errors but not on its correct predictions (J = TPR − FPR). J reaches 90% of its first-phase maximum after about 1 epoch (SVHN), 2–4 (CIFAR-10) or 7–8 (CIFAR-100), and falls at each drop. Diverse selection's AURC follows the J of its picks (Spearman −0.88 to −1.00). | `deep_analysis.md` section 1 |
| **No detection rule beats R0 at 10% beyond test noise, on any dataset.** Rules that start between that onset and late phase 1 do about as well (ties, or differences within noise). Rules that start at the first checkpoint or after a drop do worse. R0 10% works here because epoch 10 falls in the useful window on all three datasets, which depends on the schedule. | `deep_analysis.md` sections 5 and 6 |
| **The rules measure when the model settles, not where the useful checkpoints are.** Their quantities are nearly flat within a learning-rate phase and step down at the drops, so whether the first phase's level meets a rule's threshold predicts whether the rule starts in that phase (140 of 144 cases). On CIFAR-100, where the final model's errors keep switching between wrong classes, the first phase's level meets the threshold for only 1 of the 16 settings of R1, R2, R4 and R5. The others wait for a drop, and every rule other than R0 is worse than R0 10% in every seed at k = 3 and 5. | `deep_analysis.md` section 2 |
| **Diversity adds something, unlike Phase 1's conclusion.** Diverse selection beats random picks from the same 25 epochs for most rules. About half of that advantage on CIFAR (a third on SVHN) comes from staying before the next drop; the rest from where within the phase the picks go. | H3; `deep_analysis.md` section 3 |
| **Choosing a rule's setting on validation works** once validation is clean: within 10% of the rule's best setting on test in all 45 cases. | S2 |
| **SPTD with all checkpoints against SR:** better beyond test noise only on SVHN; within noise on CIFAR-10 and CIFAR-100. With 10 or fewer checkpoints, SR is better on every dataset. | `deep_analysis.md` section 4 |

## What Phase 5 found

The 6 runs: FashionMNIST and GTSRB, seeds 42–44, same setup as Phase 4 but trained without data augmentation; GTSRB's validation images have near-duplicates in its training set. Verdicts, explanations and limits are in `docs/report/results_vs_expectations_phase5.md`. Of the predictions written before the results, those about *where* the rules start held, and most of those about *how well* they do failed.

| Finding | Where |
|---|---|
| **The useful checkpoints are in the first few epochs.** J is highest in epochs 0–2 and falls within the first learning-rate phase: to 7% by epoch 24 on GTSRB (from 38%), to 23% on FashionMNIST (from 36%). On the Phase 4 datasets it stayed near its peak until the drop. On GTSRB, SPTD with checkpoints from epoch 8 on barely beats a random ranking. | sections 7.1, 1 |
| **Most detection rules beat R0 10% here.** On GTSRB, 17–19 of 22 rules are better beyond noise at each k; on FashionMNIST, 8 at k = 5 and 3 at k = 10. The validation curves settle within 0–3 epochs, so the rules start there, which is also where the useful checkpoints are. Same mechanism as on CIFAR-100 (the rules measure settling: 96 of 96 cases), opposite outcome. | P2, M6; sections 4, 7.2 |
| **Starting at epoch 0 only costs at the first, near-random checkpoints.** R4 ≥ 70% starts one or two checkpoints in and ranks first over both datasets and k; R0 0% is the best fixed fraction on GTSRB. | sections 4, 7.1 |
| **Diversity adds something on all five datasets,** here also for starts at epochs 0–5: diverse selection beats random picks from the same 25 epochs for 21–22 of 23 rules. | P4, Q4; section 7.3 |
| **SR beats SPTD with all checkpoints on GTSRB,** beyond noise in every seed; SPTD wins on FashionMNIST. Over the five datasets, SPTD with all checkpoints is better on two, tied or better by sign only on two, and worse on one. | P5; section 7.5 |
| **Over all five datasets (exploratory, after the results):** R5 ≥ 90% of the final accuracy lands within 15% of the best start on every dataset at every k; R4 ≥ 70% and ≥ 80% hold up best of the rules that use only predictions (within 25% everywhere); R0 10% is within 12% on four datasets at k = 3, but 90–408% above on GTSRB. | section 8 |

What this changes in the Phase 4 findings above:
- **"No rule beats R0 10%"** holds on the Phase 4 datasets only. A fixed fraction is fragile across datasets, as Phase 1 suspected; Phase 4 couldn't show it.
- **"The first drop ends the useful region"** holds where the model is still changing at epoch 25. On GTSRB the useful checkpoints end by epoch 8.

## What Phase 7 found

The budget sweep on the 15 runs: k = 3–50 checkpoints, the goal, and 100–400 only to see where the curves meet all checkpoints. Four selections (diverse after R0 10% and after R4 ≥ 70%; evenly spaced over the run and after the 10% start), against SPTD with all checkpoints and SR. Expectations B1–B7 were committed in 55fe113 before the script was written. Verdicts and the deep analysis are in `docs/report/results_vs_expectations_budget.md`: 17 confirmed, 10 partly, 4 refuted.

| Finding | Where |
|---|---|
| **The answer: only on CIFAR-100.** There, 15 diverse checkpoints of 800 come within 8% of all of them in every seed. On the other four datasets, no selection of 50 or fewer gets within 10%; the best selection of 50 is 13–26% worse than all checkpoints. | B2; the answer section |
| **Diversity is the best of the four ways we tried to spend a small budget.** At every k ≤ 50, the best selection on each dataset is a diverse one. At the same start, diverse selection beats evenly spaced picks in every seed at every k ≤ 50 on the four datasets other than GTSRB (27 of 28 cells beyond noise). | B3, B4 |
| **SR, with one forward pass, is as good or better at k ≤ 50 on four of the five datasets.** Only on SVHN do 50 diverse checkpoints beat it in every seed. | B6 |
| **The start sets a floor that no budget removes (post hoc).** Without the first 10% of training, SPTD with all remaining checkpoints is 15–23% worse on SVHN and FashionMNIST and 6.3–6.8 times worse on GTSRB, and diverse selection after the 10% start never gets within 10% there. We expected the start to matter less as k grows; on SVHN and FashionMNIST it matters more. | B5, B7; section 9.1 |
| **On GTSRB, checkpoints with almost no weight carry the ranking (post hoc).** Its first 10 epochs order the 97% of test points that no later checkpoint flags. Adding checkpoint 1 (weight 5 · 10⁻⁹) to 50 diverse picks after R4 ≥ 70% brings GTSRB within 3% of all 600 checkpoints in every seed: an observation on three runs, not a tested method. | B7; section 9.5 |
| **At large k, evenly spaced picks catch up** on CIFAR-10 and SVHN, from k = 100. After the 10% start, diverse picks stay in epochs 10–24 up to k = 100, and the later epochs hold the rest of the ranking (post hoc). | B3; section 9.3 |

What this changes in the findings above:
- **R0 10%, the study's reference start,** sets a floor at any budget on SVHN, FashionMNIST and GTSRB. Phases 4–5 compared starts at k ≤ 10 only, where the floor was hidden behind the cost of keeping few checkpoints.
- **The initial stage** is worth skipping at small budgets on the CIFARs, but at full budget the first checkpoints hold information that no later checkpoint has, on SVHN, FashionMNIST and GTSRB.

## What task 5.3 found

The six runs: Food-101 and Stanford Cars, seeds 42–44, 100 epochs, with torchvision's ResNet-18 for 224×224 images and the code's stronger augmentation. Expectations N1–N8 were committed in 5c8db01 before the runs were trained, and the analysis code in df0f7f8 before the predictions were copied back. Verdicts and the post hoc analysis are in `docs/report/results_vs_expectations_cars_food.md`: on Food-101, 10 confirmed and 7 refuted; on Stanford Cars, 1 confirmed, 4 refuted and 11 not testable.

| Finding | Where |
|---|---|
| **The answer on Food-101: no.** No selection of 20 or fewer gets within 10% of all checkpoints, and diverse after R0 10% doesn't by k = 400 (1.11). With 50 or fewer, only evenly spaced picks get there: after the 10% start from k = 30, over the run from k = 50. We expected yes. | N3; the answer section |
| **Diversity costs from k = 10.** Evenly spaced picks beat diverse after R0 10% beyond noise at every k from 10 to 400; diverse selection is better only at k = 3 and 5. Food-101 is the first dataset where the best selection at k = 10–50 isn't a diverse one. | N4 |
| **SR is as good or better.** With one forward pass it is within 6% of SPTD with all checkpoints, and every selection of 20 or fewer is worse beyond noise. | N8 |
| **The start hardly matters on Food-101.** Starting anywhere we measured up to epoch 47 costs SPTD with all checkpoints at most 2.1%, and diverse selection's start curve is flat. R4 ≥ 70% and R5 ≥ 90% land within 7% of the best start (N6, as expected); the later, label-free start helps (N5, refuted); the anchors cost nothing but had little to recover (N7 c, refuted). | N5–N7 |
| **Why, post hoc: Food-101's first phase is still its one-class start.** After 51 SGD steps, the runs of four of the seven datasets put 97–100% of their validation images in one class. CIFAR-100 leaves that state by epoch 5, Food-101 only by epoch 20–25. Diverse selection picks Food-101's first phase (67–80% of its picks at k = 10–20), whose checkpoints flag many correct points: all checkpoints of epochs 10–24 give 1.29, those of epochs 25–99 give 1.01 (CIFAR-100: 1.00 and 1.07). Flagging the errors, which explained CIFAR-100, isn't enough. | section 9 |
| **Stanford Cars didn't train:** 3.6–5.0%, where the paper reports 77.6% after 400 epochs. It never left the one-class start: at epoch 100, 92% of the validation images are still in one class, predicted with confidence (mean top probability 0.76–0.79). A likely cause, not tested: the code's entropy term, which makes a one-class prediction cheaper than an even spread for a model that can't tell the classes apart. Its AURC is 0.99, so no expectation about AURC can be tested on it. | the Stanford Cars section |

What this changes in the findings above:
- **"The answer: only on CIFAR-100"** (Phase 7) now holds on the six datasets whose runs trained. Section 5 of the expectations said what a failed N3 on Food-101 would mean: CIFAR-100's result doesn't carry over.
- **Report section 8's explanation,** that the diverse picks flag nearly every error, is incomplete. On Food-101 they flag more errors than on CIFAR-100, and more than evenly spaced picks, but they also flag many correct points.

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

**Changed by Phase 4** (9 runs, clean validation):
- The fifth row didn't hold: diversity adds something beyond the training phase (previous section).
- Choosing on validation works once validation is clean (fourth row; S2). And in these runs no detection rule beat the fixed 10% start: epoch 10 falls in the useful window on all three datasets, which depends on the schedule.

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

| Rule | The initial stage ends at the first checkpoint where… | Settings |
|---|---|---|
| R0. Fixed fraction (the prototype's choice) | a fixed share of training has passed | 0, 5, 10, 20, 30% |
| R1. Recent change (the teachers' suggestion) | the one-epoch change rate (the share of validation points whose predicted class differs from one epoch earlier), averaged over the last m epochs, falls below a threshold | m = 2, 3; threshold 5, 10, 15, 20% |
| R2. Relative change | that change rate (3-epoch mean) falls below a fraction of its peak, so it adapts to each dataset | 25%, 50% of the peak |
| R3. Knee | the change-rate curve stops falling quickly: Kneedle on it, from its peak on | none |
| R4. Agreement with the final model | the share of validation points already predicted as the final model does reaches a threshold | 70, 80, 90% |
| R5. Validation accuracy (uses labels) | validation accuracy reaches a fraction of its final value | 90, 95, 98% of the final value |
| R6. Learning-rate schedule (reference only) | the first learning-rate drop | none; needs knowledge of the schedule |

R1–R4 need no labels, like the diverse method itself. R5 is a labelled comparison and R6 an oracle-like reference. The 23 settings are implemented in `experiments/analysis/sptd_analysis/rules.py` (task 2.5).

## 4. Task list

### Phase 1: one-run analysis (done)

Tasks 1.1–1.8 (see the git history): limitation draft, controls, ties analysis, validation-only design choices, Softmax Response baseline, final metrics, weighting exponent, bootstrap intervals. Report drafts: `docs/report/limitation.md`, `metrics.md`, `setup.md`.

### Phase 2: infrastructure (no training; done)

- [x] **2.1** Fix the results-folder collision in `determine_derived_params` (`main.py:76–120`): the folder name now includes the training settings and a results version (`RESULTS_VERSION`), so a run with other settings or older code never reloads an old one (Problem 4). Each run also saves its settings in `config.json`.
- [x] **2.2** Record validation predictions every 50 batches, like test, so validation and test checkpoints line up exactly (`main.py:202–211`). Results version v3. Tested on CPU: a unit test with identical validation and test data gives identical predictions at every checkpoint, and a 3-epoch run on the synthetic `2d_gauss` dataset gives the same number of checkpoints on both. Expected to make runs about 20% longer; the timing job in 2.3 measures it.
- [x] **2.3** Cluster scripts in `experiments/slurm/`, with the settings of the seed-42 run; instructions in its `README.md`. `setup.sh` creates the environment and downloads the datasets. `submit.sh` submits the timing jobs, all 9 runs, or chosen runs. `train.sh` and `timing.sh` are the jobs. `config.sh` holds the one path to set. Tested locally with stand-ins for SLURM, the clock and Python: what gets submitted, the exact `main.py` command (checked against its parser), and the timing estimates. Environment fixes: `sentry-sdk<2` and `setuptools<70` (Problem 6), and the CUDA 11.8 build of PyTorch 2.0.0 for the H100s.
- [x] **2.4** Move the notebook's analysis into a module in `experiments/` that runs on any results folder and aggregates results across seeds and datasets. Done as the package `experiments/analysis/sptd_analysis/`, run by `experiments/analysis/run_pipeline.py`. It reads each run's settings from `config.json`, handles both the old run (one validation checkpoint per epoch) and the new aligned runs, and writes CSVs:
  - where each rule ends the initial stage;
  - validation and test exact AURC for diverse selection after each rule, random and evenly spaced picks after the same start (task 4.7), the setting chosen on validation (task 4.6), and the baselines (uniform, random, last k epochs, all checkpoints, SR);
  - the training-dynamics curves for the figure in task 4.9;
  - means and sd over seeds.

  `sanity_checks.py` now imports the shared functions from the package; its output is unchanged. The notebook still has its own code: it gets rewritten to read the pipeline's CSVs once the new runs are back (task 4.12, done).
- [x] **2.5** Rules R0–R6 (section 3) in `sptd_analysis/rules.py`, with the settings listed there. Change rates are measured over one epoch, so thresholds mean the same for any checkpoint frequency. R2 compares with the peak of the change rate (3-epoch mean); R3 runs Kneedle on that curve from its peak on. A rule that never triggers is reported as such, not replaced.
- [x] **2.6** Tested:
  - `test_sptd_analysis.py`: a synthetic run whose rule starts are worked out by hand, a brute-force check of the Hamming distances and the exact AURC, and loading through `config.json`;
  - the seed-42 run: the pipeline reproduces the Phase 1 numbers (for example SR 0.0175, all 800 checkpoints 0.0170, diverse at R0 10% 0.0487 for k = 3 and 0.0309 for k = 10). It takes about 12 s per run.

  Its validation predictions are augmented, so this checks the code, not the results.

### Phase 3: training runs (cluster; done)

- [x] **3.1** CIFAR-10, seeds 42, 43 and 44. Seed 42 is re-run, because its validation predictions were augmented.
- [x] **3.2** CIFAR-100, seeds 42, 43 and 44.
- [x] **3.3** SVHN, seeds 42, 43 and 44.

Done: all 9 runs finished on the cluster and were copied back on 2026-12-02 at 15:45 UTC, after the expectations were committed (task 4.2). They are in `sptd_code/results/`, which is not in git.

All runs use 100 epochs and the seed-42 settings: SGD with learning rate 0.01, momentum 0.9 and weight decay 1e-4, the learning rate halved every 25 epochs, and validation without augmentation. `--log-checkpoints` isn't needed.

**Cluster constraints** (from the cluster README; they also apply to the Phase 5 runs):
- **Jobs:** students use partition `normal` with QoS `gpu_batch`, batch jobs only. The README says 16 hours per job, but the QoS actually enforces **12 hours** (`sacctmgr`, checked November 2026). Per user: at most **2 GPUs in use at once** (so 2 one-GPU runs in parallel) and at most **10 jobs submitted** at once. There's no GPU-hour quota. The partition has 10 GPUs (2 + 4 L40S, 4 H100).
- **Run times:** unknown on the cluster's GPUs. The 5–6 h estimate for CIFAR came from a laptop, and SVHN has 1.6 times as many training images. The timing jobs (`experiments/slurm/submit.sh timing`) measure the time per epoch on an L40S and an H100 before anything else is submitted. A run that hits the 12-hour limit continues where it stopped when it is submitted again.
- **GPUs:** the CUDA 11.7 build of PyTorch in `requirements.txt` doesn't run on the H100s, so the cluster uses the CUDA 11.8 build of the same version (Problem 6 in `docs/reproducibility_notes.md`).
- **Plan:** submit all 9 runs at once (within the 10-job limit); they run 2 at a time, so about 30 hours of wall-clock time in total.
- **Testing scripts:** partition `fast` (CPU only, 30 min) is for checking that a script starts, not for training.
- **Disk:** home is limited to 10 GB, so the environment, datasets and results (about 8 GB) go in `/data/01/<username>/sptd` (`experiments/slurm/config.sh`). All students share `/data/01`, so each user has their own folder.
- **Resources:** a job gets 1 CPU and 1 GB of memory unless it asks for more, which would crash a training run; ours ask for 8 CPUs and 32 GB.

### Phase 4: expectations, experiments and analysis (the main work; done)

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
- [x] **4.12** Rewrite the notebook to read the pipeline's CSVs and only show results (left over from task 2.4). Done as a new notebook, `notebooks/results.ipynb`: one section per question, with the tables read from `experiments/analysis/output/` and the report's figures drawn inline by `deep_figures.py` (its figure functions now return the figure). It works for any set of datasets in the tables, so after the Phase 5 runs it only needs a re-run (checked on a synthetic 5-dataset copy of the tables). The Phase 1 notebook stays as a record, with a note at the top: the Phase 1 documents cite its sections.

**How conclusions are worded** (teacher's feedback): they are statements about what we observed, not general properties of diverse selection or of SPTD.
- Each conclusion names its scope: these datasets, ResNet-18, 100 epochs, a learning rate halved every 25 epochs, 3 seeds.
- Observed facts are kept apart from suspected explanations.
- The report says explicitly what the results don't show, for example anything about other schedules, architectures or training lengths.

### Phase 5: more image datasets (last priority; done)

The teacher asked to stay with images; more than 3 datasets would be good, but only once Phase 4 is done. The code already has loaders for MNIST, FashionMNIST, GTSRB, Stanford Cars, Food-101 and ImageNet.

- [x] **5.1** FashionMNIST and GTSRB: small and cheap to train, and different from CIFAR (grayscale clothing; 43 traffic-sign classes). Done:
  - **Cluster scripts:** `setup.sh` downloads both datasets, `submit.sh extra` submits the 6 runs, and each run is checked for its dataset before submission.
  - **FashionMNIST:** a 1-epoch CPU run with the cluster's settings works. It records 9 checkpoints per epoch on validation and test (so T = 900), and reaches 87% test accuracy after 1 epoch.
  - **GTSRB:** torchvision's only source (`sid.erda.dk`) refused connections from the laptop and the cluster on 2026-12-02. So `experiments/slurm/gtsrb_from_zenodo.py` builds it from the Zenodo copy (record 13741936, MD5 checked): the same images repackaged as PNGs, converted losslessly to torchvision's layout. `setup.sh` uses it as a fallback.
    - **Checks against the project's loader:** 39,209 training and 12,630 test images, 43 classes, 210–2,250 training images per class; the first test image is class 16, as in the official label file; the mean colour matches the loader's normalisation constants.
    - **For the report:** it is a third-party copy. It can't be checked byte-for-byte against the original zips, whose server is down.
  - **No augmentation:** unlike CIFAR and SVHN, the code trains both datasets without data augmentation, so the setups differ. To mention in the report.
- [x] **5.2** 3 seeds each on the cluster, then the Phase 4 pipeline unchanged. Done: verdicts in `docs/report/results_vs_expectations_phase5.md` (findings above).
  - [x] Runs submitted on 2026-12-02.
  - [x] Expectations written before any results: `docs/report/expectations_phase5.md`, committed in f628949 (2026-12-03 00:27 UTC). The deep analysis adds predictions M1–M6 (`deep_analysis.md` section 8), committed in f1eff22 (2026-12-03 21:19 UTC). Both were committed before any Phase 5 result was copied back.
  - [x] `check_expectations.py` knows the new datasets' checkpoints per epoch: 9 for FashionMNIST (T = 900) and 6 for GTSRB (T = 600). Its Phase 4 output is unchanged.
  - [x] Copy the runs back (`experiments/slurm/README.md`, section 5): done on 2026-12-03 at 21:57 UTC, after both commits of expectations. All 6 runs finished.
  - [x] Run the analysis. `deep_analysis.py` and `check_expectations.py` now write one report per phase: `deep_analysis_phase5.txt` and `check_expectations_phase5.txt` (with checks for P1–P5, M1–M6 and the per-dataset tables). Adding the runs changed no Phase 4 number: both Phase 4 reports are byte-identical, and every Phase 4 row of the tables is identical except four values in `deep/onset.csv` that differ by under 1e-16 (floating-point rounding).
  - [x] Figures and notebook: `deep_figures.py` draws all five datasets (two titles reworded to stay true for GTSRB); `notebooks/results.ipynb` re-run, with Phase 5 pointers and a section 9 comparing the rules over all five datasets.
  - [x] Verdicts (as in 4.10), with predictions M1–M6 and an explanation of each miss: `docs/report/results_vs_expectations_phase5.md`. Three explanations were checked after seeing the results; they are marked *post hoc* there, and `phase5_posthoc.py` prints them.
  - **GTSRB's validation set leaks:** the code splits individual images at random, but GTSRB's training images come in tracks of about 30 frames of the same sign. Every validation image has near-duplicates in training, while the test set comes from separate tracks. We keep it, since changing it would mean retraining, and report it. The expectations document says what it should change.
- [x] **5.3** Stanford Cars and Food-101 (Food-101 analysed; Stanford Cars' runs didn't train, so it was left out, task 8.6). Their images are larger (224×224 crops), so runs take much longer.
  - [x] **Cluster side** (`experiments/slurm/README.md`, section "Stanford Cars and Food-101"):
    - `setup.sh` downloads both datasets: Food-101 from its official source, with torchvision's checksum, and Stanford Cars with `cars_from_wayback.py`;
    - `submit.sh timing-large` times both, and `submit.sh large` submits the six runs. `timing.sh` now times the datasets it is given;
    - each Food-101 run is a chain of `SPTD_FOOD_JOBS` jobs (`config.sh`), set from the timing;
    - a job whose run has already finished does nothing, and the resume checkpoint is now saved atomically, so a job stopped at the time limit can't leave it half-written.
  - [x] **Stanford Cars' files:** its server is gone (404), and torchvision 0.15 still tries it. `cars_from_wayback.py` downloads the four original files from the Internet Archive and checks each against torchvision's MD5, so they are the originals, byte for byte. Tested on the laptop: the four MD5s match, and the script builds the dataset (8,144 training and 8,041 test images, 196 classes, all annotated).
  - [x] **Stanford Cars' split had no effect** (`docs/reproducibility_notes.md`, Problem 7): the released class validated on the whole training set. Fixed in `utils/datasets_utils.py`. Checked on the real data with the cluster's torchvision: the released class gives 8,144 training and 8,144 validation images, the same ones in the same order. The fixed one gives 7,329 and 815, disjoint, with the same split for the same seed.
  - [x] **A 1-epoch CPU run on Stanford Cars** with the cluster's settings works: 2 checkpoints per epoch, 815 validation and 8,041 test predictions, 196 classes. Its outputs were deleted without being analysed.
  - [x] **The anchored selection** ("keep the first checkpoints whatever the start", report section 8.4), defined before any new result: `anchors` and `select_anchored` in `sptd_analysis/selection.py`, with a test. `budget_posthoc.py` adds three post hoc checks on the 15 runs: the anchors at the sweep's budgets (check 5), the test errors flagged after each start (check 6), and the start curve with and without the anchors (check 7). Four versions of the idea were tried before choosing this one; all four are listed in the script.
  - [x] **Expectations N1–N8 drafted and reviewed by the group:** `docs/report/expectations_cars_food.md`. 100 epochs for both datasets (section 6, open decisions).
  - [x] **Commit the expectations,** before any result is copied back, as in 5.2. Committed in 5c8db01 (2026-12-05, 02:25 UTC) with everything above, before any of the six runs was trained.
  - [x] **On the cluster:** copy the code and run `setup.sh` (done: both datasets downloaded and checked), then `submit.sh timing-large` (done: see Time below); set `SPTD_FOOD_JOBS` from the timing (2, the default); then `submit.sh large` (done on 2026-12-05: the 9 jobs were submitted after checking that the cluster's training code matches the commit). All six runs finished on 2026-12-05. Stanford Cars at 03:55, 04:47 and 05:38 UTC. Each Food-101 run finished in its first job (11:38, 14:12 and 19:56 UTC), so its second job found it finished and did nothing; the resume code was never needed.
  - [x] **Copy the predictions back** after the commit (README, section 5): done on 2026-12-05 at 22:49 UTC, after the analysis code was committed and pushed (df0f7f8, 22:46 UTC).
  - [x] **Add the datasets to the analysis scripts,** done on 2026-12-05, before any result:
    - checkpoints per epoch (Food-101 11, Stanford Cars 2), names, and colours (the palette's slots 6 and 7);
    - Stanford Cars' budgets: a run gets the budgets below its T, so k = 3–100;
    - in the budget sweep (task 7.5): the two anchored selections, the floor of R4 ≥ 70% as a reference, the N7 comparisons (section 10 of `budget_sweep.txt`) and the N8 summary (after section 7); in `budget_posthoc.py`, the N7 (c) verdict under check 7;
    - the two datasets get their own files, `check_expectations_cars_food.txt` (N1, N5, N6) and `deep_analysis_cars_food.txt`, so the Phase 4–5 files don't change.
    - **Tested** on six synthetic runs with the two datasets' shapes (checkpoints, classes), next to the 15 real runs. Every script runs. Every output for the 15 runs is unchanged: the Phase 4–5 reports byte for byte, every old row of the budget tables, and every old line of `budget_sweep.txt` and `budget_posthoc.txt` but the two that count the runs. The sweep's anchored rows equal check 5 of `budget_posthoc.py`, and its R4 ≥ 70% floor equals check 1. The synthetic runs and their outputs were deleted.
  - [x] **Run the scripts** after the copy-back: done on 2026-12-05, 22:52–23:10 UTC. `export_data.py` wrote the 21 runs to `submission/data/` (3,027 MB read, 104 MB written, each file checked against its folder). Then the chain, from the run folders: `run_pipeline.py` (427 s), `deep_analysis.py` (311 s), `check_expectations.py`, `phase5_posthoc.py`, `budget_sweep.py` (205 s), `budget_posthoc.py`, `report_tables.py`, `deep_figures.py`.
    - **One fix after the results:** `check_expectations.py` stopped with an error on rules that fire at the last checkpoint, which leaves diverse selection nothing to pick: Food-101's R4 ≥ 90% in every seed, Stanford Cars seed 43's R2 < 50% of peak. Two lines now skip them in H3's statistics on where diverse selection picks; no verdict uses H3.
    - **Nothing changed for the 15 earlier runs:** the five Phase 4–5 reports are byte-identical, every earlier row of the tables is unchanged, and `budget_sweep.txt` and `budget_posthoc.txt` only gained lines, apart from the sweep's two header lines.
    - **Post hoc, after the results:** `cars_food_posthoc.py` (new) prints the checks behind the verdict document's section 9 and Stanford Cars section: the one-class start on all seven datasets, Stanford Cars' final models, and the training loss with the code's entropy term.
  - [x] **Verdicts:** `docs/report/results_vs_expectations_cars_food.md`. Food-101: 10 confirmed, 7 refuted. Stanford Cars: 1 confirmed, 4 refuted, and 11 not testable, a verdict added after the results because its runs didn't train. Findings in "What task 5.3 found".
  - [x] **Stanford Cars: decided** (the user, 2026-12-06): no more cluster runs, so it stays as runs that didn't train, with N2–N8 not testable, and the entropy term is reported as the likely cause, not tested. The options were: its runs didn't train (3.6–5.0%), probably because of the code's entropy term (verdict document, Stanford Cars section). The options: keep them as runs that didn't train, with N2–N8 not testable; or first run seed 42 once without the term (`--beta-entropy 0`, about an hour on the cluster), as a post hoc check of the cause, with its expectation written down before it runs. Rerunning for 400 epochs, the paper's length, would add epochs at learning rates of 0.000625 and below. Pretrained weights would change the training regime of 3 runs out of 21, and the code.
  - [x] **Report:** done on 2026-12-06, in every section: the answer, Tables 1, 3, 4 and 6–17 and the six figures (Stanford Cars left out of the figures), two new post hoc sections (8.9, Food-101: why a few diverse checkpoints fall short, with Table 18; 8.10, Stanford Cars), the limits, the next steps, Appendices A–C (Table 21 gains Food-101), and the two references. Every number checked against the outputs by `report_notebook.py`. Planned as: add both datasets, and Problem 7 to Appendix A. Cite them in Table 3, like the other five: Stanford Cars (Krause et al., 2013, ICCV Workshops) and Food-101 (Bossard et al., 2014, ECCV). What changes is listed in section 10 of the verdict document: the answer, the tables and figures, section 8's explanation, the limits, and Appendix A (Stanford Cars' one-class state and its accuracy gap with the paper).
  - **Time:** Food-101 records 11 checkpoints per epoch (T = 1,100), each a forward pass over its 32,825 test and validation images. The timing job tells how many 12-hour jobs each run needs. Measured on 2026-12-05 (jobs 5589 and 5590): a Food-101 run takes about 8.2 hours on an L40S (294 s per epoch) and 13.3 on an H100 (478 s). A job can land on either type, so each Food-101 run gets 2 jobs (`SPTD_FOOD_JOBS`, the default). A Stanford Cars run takes 0.5–0.8 hours (18–28 s per epoch). The H100 was the slower one, probably because the CPU, decoding the JPEGs, sets the pace, not the GPU: on each node both datasets went through about the same number of images per second, about 900 on the H100's and 1,400 on the L40S's. In all, 26–42 GPU-hours for the six runs: about 16 hours of wall clock if the Food-101 jobs get L40S GPUs, about 27 if they get H100s (the third Food-101 run's two jobs can't overlap), plus any wait in the queue.
  - **Stanford Cars** has 7,329 training images after the split: 2 checkpoints per epoch (T = 200) and a validation set of 815 images, so the rules will be noisier.

MNIST is left out: the model makes so few errors that selective prediction has little to show.

### Phase 6: report

Drafted in [`docs/report/report.md`](report/report.md). Every numeric table cell was checked against the output files by a script, and every claim in the text against the working documents.

- [x] **6.1** Method section: diverse selection and the rules for detecting the initial stage (report section 4).
- [x] **6.2** Update `docs/report/limitation.md` and `setup.md` for the new focus and the new runs. Done as report sections 3 and 5; `limitation.md`, `setup.md` and `metrics.md` stay as earlier drafts, with a pointer to the report at the top.
- [x] **6.3** Expectations, results per dataset, expectations vs results, the deep analysis, limitations of our study, and the reproducibility appendix. Material: `docs/report/expectations.md`, `expectations_phase5.md`, `results_vs_expectations.md`, `deep_analysis.md` and `results_vs_expectations_phase5.md`; the figures in `experiments/analysis/output/figures/`; every table in `notebooks/results.ipynb`. Done as report sections 6–9, with the reproducibility audit and the sources of every number as Appendices A and B.
- [x] **6.4** Group review (handed over on 2026-12-06; the two datasets of 5.3 are in; ended with the delivery on 2026-12-09, task 8.8): authors, the course's format and length limits, and the paper's quotes, section and table numbers checked against the PDF (they come from the arXiv v4 HTML). After 5.3, add the two datasets.
- [x] **6.6** A short, systematic literature review, which the brief asks for ("a short but systematic literature review on the topic"). Done on 2026-12-05 as report section 2.4; the references went from 10 to 51.
  - **Four questions:** how selective classifiers score confidence and what each costs at test time (L1); which methods use one run's checkpoints, and how they choose them (L2); whether a subset of an ensemble can match the whole (L3); what is known about the early phase of training (L4).
  - **The search:** seven phrase queries in OpenAlex, the 25 most-cited results of each; every paper Semantic Scholar lists as citing SPTD; every work SPTD reviews or compares with; five works known beforehand. 242 records, 226 distinct, 43 included (21 for L1, 10 for L2, 8 for L3, 4 for L4). Queries, criteria and the decision on every record: `docs/report/literature_search.md`.
  - **What it changes:** asking how few checkpoints a training-dynamics score needs is not new. VoG's ranking is stable from the last three checkpoints (Agarwal et al., 2022), and the forgetting order after 25 of 200 epochs correlates well with the final one (Toneva et al., 2019). What we found no precedent for is choosing a run's checkpoints by the diversity of their predictions, and a rule, computed from predictions, for where the early phase ends. The review says so, scoped to what the search found.
  - **For the group (6.4):** the search and the screening were done through the OpenAlex and Semantic Scholar APIs, and most papers were read from their abstracts only (VoG, forgetting events and data maps from their full text). Check what section 2.4 says of each paper against the paper itself, and the screening decisions in `literature_search.md`.
  - Also done: the five dataset and architecture references, listed but never cited, are now cited in Table 3.
- [x] **6.5** Re-center the report on the starting question, after Phase 7. Done on 2026-12-04; the first draft is in commit 38471de.
  - **The research question** (section 1): how close can a few diverse checkpoints (20 or fewer, 50 at most) get to SPTD with all T, and how many does it take? Its second part is what diverse selection needs to work: the start rules, and whether diversity adds anything beyond the training phase.
  - **The main result** (section 7.1): Figure 1 is `budget_curve.png`, and Table 6 gives the ratio to all checkpoints at k = 3–400 with k\*. Section 7.2 compares the budgets with SR. Section 4.2 describes the sweep, and Table 4 gives the verdicts on B1–B7, next to those of Phases 4–5 (Table 5).
  - **What selection still costs,** in sections 1 and 9.2: every checkpoint's validation predictions, recorded during training. The saving is at test time: k + 1 forward passes per input and k + 1 stored models instead of T.
  - **The explanation:** the floor each start sets and the cost of keeping k (section 8.1), and the first checkpoints' role (section 8.4). Where diversity stops adding at large k is in section 8.3. Sections 9.1 and 11 give the answer.
  - **The start rules** stay, as sections 7.3–7.5 and 8.5–8.8. The per-rule table moved to Appendix C.
  - **Checks:** every data row of the first draft is kept unchanged. A script checked every cell of the new tables (6, 11, 12, 15 and 16) against `budget_sweep.csv`, `budget_floor.csv` and `budget_posthoc.txt`, and every cross-reference was checked.

### Phase 7: how many diverse checkpoints does SPTD need? (budget sweep)

The starting question, which Phases 4 and 5 answered only up to k = 10. At k = 10, diverse selection after R0 10% still had 1.12–2.04 times the test AURC of all checkpoints on four datasets and 7.67 times on GTSRB, and was worse than SR on all five. The sweep runs on CPU in minutes, on the 15 runs already trained.

- [x] **7.1** Expectations B1–B7 in `docs/report/expectations_budget.md`, written on 2026-12-04 before any subset of more than 10 checkpoints was scored. Budgets k = 3–50, the goal, plus 100–400 to see where the curves meet all checkpoints; diverse selection after R0 10% and after R4 ≥ 70%, evenly spaced picks over the run and after the 10% start; references: all checkpoints, all checkpoints after the 10% start, and SR. Committed in 55fe113 (2026-12-04, 11:45 UTC), before the script was written.
- [x] **7.2** `experiments/analysis/budget_sweep.py`, run on the 15 runs (under 2 minutes on 15 processes). It reuses `select_diverse`, `uniform_in` and the exact AURC from `sptd_analysis`, and writes `output/budget_sweep.csv`, `budget_bootstrap.csv`, `budget_sweep.txt` and `figures/budget_curve.png` (test AURC over that of all checkpoints against k, with SR).
  - **Checks:** it reproduces the 210 matching rows of `results.csv` (same picks; AURC equal to within 1e-12), checks that farthest-first is nested in k, and checks that its shared bootstrap resamples give exactly `paired_bootstrap`'s result. It stops if any check fails.
  - **New in `sptd_analysis/metrics.py`:** `bootstrap_aurcs` and `paired_interval`, so each method is scored once on the shared resamples, with a test in `test_sptd_analysis.py`.
- [x] **7.3** Verdicts, as in 4.10: `docs/report/results_vs_expectations_budget.md`, sections 1–8. 17 confirmed, 10 partly, 4 refuted.
- [x] **7.4** Deep analysis, as in 4.11: same document, section 9. The checks chosen after seeing the results are marked post hoc: the floor each start sets, spans of training, and GTSRB with checkpoint 1 added. `budget_posthoc.py` prints them (`output/budget_posthoc.txt`, `budget_floor.csv`).
- [x] **7.5** The same sweep on Stanford Cars and Food-101 (task 5.3), with the two anchored selections of `expectations_cars_food.md` (section 2) and Stanford Cars' budgets up to 100 (its runs have 200 checkpoints). Done on 2026-12-05; verdicts in `docs/report/results_vs_expectations_cars_food.md`.

### Phase 8: final submission

Last, once task 5.3 is analysed and the report's conclusions are written (6.4 done). **The brief (2026-12-05):** a compressed file on Moodle containing "the source of a ready-to-execute notebook with all the code necessary to run to obtain the presented results, including any complementary files needed to execute your notebook (e.g. data files, data objects)". The brief also asks for presentation slides, which the user makes. **Decided with the user on 2026-12-05:** no size limit on Moodle; the teachers will read the notebook rather than run it, so it is delivered **already executed, with every cell's output saved**, and still runs end to end; the expectations go **inside the notebook**, not as separate files.

**What the zip holds** (`submission/`, zipped as is):

| Item | What | Why |
|---|---|---|
| `README.md` | For a reader new to the assignment: the paper, the limitation, the question and the answer in a few lines; what every file is; where to start; how to run the notebook; how the predictions were produced | asked by the user |
| the notebook | Delivered executed, every output saved. Computes every table and figure from the recorded predictions, and carries the expectations: each set (Phases 4, 5, 7 and task 5.3) where it belongs, with the date and commit that show it was written before the results, then the results and each verdict next to its expectation. Must also pass "Restart & Run All" in a fresh environment | the brief's main item |
| `requirements.txt` | Pinned versions for the notebook (no PyTorch needed if the data are NumPy files) | "ready-to-execute" |
| `src/` | `sptd_analysis` and the analysis functions the notebook calls, plus their tests | "all the code necessary" |
| `data/` | The 18 runs' recorded predictions in compact form, one `<dataset>_seed<seed>.npz` per run: per-checkpoint validation and test predictions as uint8 (every dataset has fewer than 256 classes, so this is lossless), labels, the final softmax for SR, and each run's `config.json`. The 18 runs take 85 MB, against about 3 GB for the `.pt` files the analysis reads (21 runs: 104 MB and 3,027 MB, before Stanford Cars was left out, task 8.6) | "data files, data objects" |
| `training/` | The code that produced the predictions: the modified SPTD code, the cluster scripts, the dataset download scripts, and the script that converts a run's `.pt` files into `data/`. Not run by the notebook: training the 21 runs took dozens of GPU-hours on the cluster | the results start from training |
| no separate report | Decided on 2026-12-05: **the notebook is the report.** Its markdown cells carry the whole story, taken from `docs/report/report.md` (question, background and literature review, method, expectations, results, analysis, conclusions), next to the code and outputs they describe | the user's decision |

**What stays out:** the datasets (about 8 GB; the download scripts fetch them), the raw `.pt` results, model checkpoints, W&B and SLURM logs, the working documents (`next_steps.md`, the `results_vs_expectations*` and `deep_analysis` documents, `reproducibility_notes.md`, the earlier drafts in `docs/report/`), the Phase 1 notebook, `notebooks/results.ipynb` (the new notebook replaces it), the analysis scripts' text outputs, `.git`, and `treino2.sh`/`setup_windows.md`. The four expectation documents stay out as files: their content goes into the notebook.

- [x] **8.1** The rest of the brief (2026-12-05): slides (the user's), no size limit, notebook read with its outputs rather than run. The notebook is the report: no separate report. File naming, chosen on 2026-12-06: `submission/report.ipynb` (to rename it: `build_notebook.py --out`, and the two READMEs).
- [x] **8.2** The notebook, which is the report: done on 2026-12-06, as `submission/report.ipynb`. Planned as: `docs/report/report.md` becomes its text, section by section, with each table and figure computed in the cell below the text that discusses it; it runs the analysis itself from `data/`, includes the expectations with their commits, and is saved with its outputs after one clean run.
  - **Built** by `experiments/analysis/build_notebook.py` from `report.md`: the text in markdown cells, section by section, without the note for the group. Under each caption, a code cell computes the table (Tables 1, 3, 6–18 and 21) or draws the figure (Figures 1–6). Three computed results without a table number are marked `<!-- cell: name -->` in `report.md` (sections 8.9 and 8.10), and Appendix B ends with the list of output files. Tables that hold no results stay as text: 2 (the rules), 4 and 5 (the expectations), 19 (the code audit), 20 (the sources) and the literature review's.
  - **Runs everything:** the first code cell runs the eight scripts on `data/`, writing to `outputs/` (`report_notebook.run_chain`). `report_notebook.py` then builds each table from their outputs, laid out as in the report (checked: every number of the report's tables comes out), and `deep_figures.py` draws each figure.
  - **The expectations** are Appendix D: the five sets (Phase 4; Phase 5, P1–P5 and M1–M6; Phase 7; task 5.3), each the file as committed, read from git, under its commit and date.
  - **Not recomputed:** the few numbers from our first run (sections 2.2, 3 and 10), whose predictions are not in the submission; Appendix B says so.
  - **Figures:** Stanford Cars was left out of all six (its runs didn't train; since task 8.6 it isn't in `data/`), and Food-101's R4 ≥ 90% (start at the last checkpoint) is off Figure 2's axis.
- [x] **8.3** `data/`: the conversion script, and a check that the analysis gives the same numbers from `data/` as from the `.pt` files. Done on 2026-12-05 for the 15 runs, and again for all 21 after task 5.3's copy-back: the chain from `submission/data/` gives the same 36 outputs, byte for byte, as from the run folders, and so does `cars_food_posthoc.py`.
  - **The script:** `python experiments/analysis/export_data.py` writes `submission/data/<dataset>_seed<seed>.npz` (git-ignored: it is regenerated from the results). Each file is reloaded and compared with its run folder, every array bit for bit; any difference deletes it and stops. 2,067 MB read, 35 MB written, in 7 s.
  - **The loader:** `load_run` and `find_runs` in `sptd_analysis/data.py` read the `.npz` files as they read run folders, so every script takes `--results submission/data` unchanged. `test_npz_round_trip` covers it (10 of 10 tests pass).
  - **The check:** the whole chain (`run_pipeline`, `deep_analysis`, `check_expectations`, `budget_sweep`, `budget_posthoc`, `phase5_posthoc`, `report_tables`, `deep_figures`) ran once from the `.pt` folders and once from the `.npz` files. All 34 outputs, every CSV, text file and figure, are identical byte for byte. About 11 minutes per chain.
- [x] **8.4** `src/`, `training/` and `requirements.txt`; then `README.md`. Done on 2026-12-06.
  - **`experiments/analysis/make_submission.py`** copies the code: into `src/`, the eight scripts, `sptd_analysis`, `report_notebook.py`, the tests and `sanity_checks.py`; into `training/`, in the repository's layout so their relative paths still work, `sptd_code/` (code only: no results, caches or `sptd_synth.ipynb`), `experiments/slurm/` without `treino2.sh`, and `export_data.py`. The copies get placeholders for the cluster's address and shared-disk path. It then checks every text file, and the settings stored in each data file, for private details (the address, the disk path, student numbers, names, emails, home folders), and stops on any. `--zip` writes the zip, with `submission/` as its top folder and without `outputs/`.
  - **Private details in `data/`, found and fixed:** each file kept its run's `config.json`, whose three paths named the cluster disk and the student number. `save_npz` now cuts each path setting to its last folder (`public_config` in `sptd_analysis/data.py`, with a test), and the 21 files were exported again: every array identical, bit for bit, to the previous export.
  - **`requirements.txt`:** numpy 2.5.3, pandas 3.0.6, matplotlib 3.11.2, and notebook, ipykernel and nbconvert to run it (Python 3.14.7).
  - **`README.md`:** the paper, the limitation, the question and the answer; where to start; what each folder holds; how to run the notebook and how long it takes; how the predictions were produced; what isn't there.
  - `src/`, `training/` and `outputs/` are generated, so they are git-ignored like `data/`; the README, `requirements.txt` and the executed notebook are in git.
- [x] **8.5** Check it from a reader's side, in a fresh environment from the unzipped file: the notebook runs end to end; every link and path in the README works; every file it lists is there and every file there is listed; the numbers match the report; nothing private is left (cluster logins, user names, emails, `/data/01/...` paths). Done on 2026-12-06, from `submission.zip` unzipped into an empty folder, with a new environment made from `requirements.txt` as the README says.
  - **The first run failed:** pandas needs `scipy` for Spearman correlations, and it wasn't in `requirements.txt` (no script imports it). Added, pinned to the version that produced the results (1.18.1).
  - **The second ran end to end:** 16 minutes with 15 processes (run_pipeline 411 s, deep_analysis 307 s, budget_sweep 210 s, the rest under 15 s each), no errors and no warnings, all six figures. The executed notebook is `submission/report.ipynb`.
  - **The numbers:** a script checked every number of the report's 16 computed tables against the notebook's output: all there. The only differences are how they are printed ("10" in the report, "10.0" in the notebook; "$T-2$" against "T − 2"). Table 21 in the notebook doesn't give the start epoch (94) of the one CIFAR-100 seed where R1 m = 2, < 5% fires.
  - **The README's other commands,** from the unzipped folder: the tests pass (10 of 10), and the export command, with the run folders linked in, rewrites the 21 data files, each checked identical to its folder.
  - **Nothing private:** `make_submission.py` checks every text file, the executed notebook, and the settings in the data files (where the cluster paths were found and removed, see 8.4).
  - **The zip:** `python experiments/analysis/make_submission.py --zip submission.zip` (104 MB then, 86 MB since task 8.6; git-ignored). It goes to the group with the repository, since `data/` is not in git.
- [x] **8.6** Stanford Cars removed from the report and the submission (the user, 2026-12-06: "If Stanford Cars didn't train correctly, remove every mention of it from the submission folder, it's only making the report bigger"; Appendix D included, with each cut marked).
  - **Report** (`report.md`): section 8.10, Appendix A's Problem 7 and the observation after it, Table 3's row, the Stanford Cars half of each N verdict in Table 4, the Krause reference, and every count that included it: 18 runs on six datasets, T = 600–1,100, six problems in Appendix A. Two side fixes: the abstract's "On the other five" became ambiguous and now says "On the first five datasets"; section 8.4's 93% of checkpoint-0 picks is scoped to the first five datasets (none on Food-101; over all runs it was 76%, now 78%).
  - **Appendix D:** D.4 (one sentence) and D.5 are shown with their Stanford Cars parts cut, each marked […], under a note that says so (`CUTS` in `build_notebook.py`, which checks that every cut applies once and that no part naming it is left). The committed files are unchanged.
  - **Code:** `export_data.py` leaves Stanford Cars out (`LEFT_OUT`), so `data/` has 18 files (85 MB). `cars_food_posthoc.py` leaves the chain (now eight scripts) and `src/`; section 8.9's one-class check is now `report_notebook.one_class_start`, with the same numbers. `check_expectations.py` and `report_notebook.table_3` skip datasets without runs (both failed without Stanford Cars). `make_submission.py` flags "up" and nine digits only as a login or e-mail, since the group's subtitle gives a student number.
  - **Kept:** file names with `cars` (`expectations_cars_food.md`, `results_vs_expectations_cars_food.md`, and the outputs `check_expectations_cars_food.txt` and `deep_analysis_cars_food.txt`); D.5's "six runs" and "seven datasets", as committed; and the code's support for Stanford Cars in `src/` (dataset constants and comments in seven scripts) and `training/` (the authors' loaders, `cars_from_wayback.py`, the Problem 7 fix).
  - **Checked:** the eight scripts on the 18 runs give every CSV of `experiments/analysis/output/` row for row, without Stanford Cars' rows, and no number in their text reports that isn't in the 21-run ones, except the aggregates over all datasets (run counts, mean ranks, checkpoint-0 shares, a plateau count), which the report doesn't quote. The notebook, from the zip in a fresh environment: 914 s with 15 processes, no errors; 22 of its computed cells, the six figures included, give the same output as before, Table 3 loses only its Stanford Cars row, and the one-class check gives the numbers section 8.9 quotes. The tests pass (10 of 10).
- [x] **8.7** A leaner notebook, and nothing that refers outside `submission/` (the user, 2026-12-06: "I think the notebook is a bit too dense, it hurts the project more than it helps. Also, do not make references to thing outsid of the submission folder, since the teachers won't even be able to see it. The files in the folder should be able to tell the whole story, but they do not need to show every single little thing that was made." Then: "keep the notebook report that tells the whole story with the graphics, results, expectations and analysis. But the more technically specific parts like reproducibility notes and super specific stuff should be moved to a different .md file").
  - **The notebook** (`report.md`, fourth draft): the same sections and story, all figures, and the expectation tables with their verdicts; the details moved to the notes. Its text went from about 31,000 words to 15,000, Appendices A-D included in the first count. Tables renumbered 1-15 (old 9-12 are now 8-11, old 15-18 are 12-15); old Tables 8, 13, 14, 19, 20 and 21 became Tables T2, T4, T5, T1, T6 and T3 of the notes. Section 6 dates the expectations instead of citing commits.
  - **`technical_notes.md`** (source `docs/report/technical_notes.md`; about 7,500 words, plus 11,700 for the expectation documents): the code audit (Problems 1-6, Table T1, the other changes), data and training, method details, the detailed checks behind sections 7 and 8 (Tables T2-T5, each naming the `report_notebook` function that recomputes it), the side findings in full, the sources of every number (Table T6), the literature search, and in section 8 the five expectation documents as committed (D.1-D.5), read from git, with the Stanford Cars parts and the references to other files cut and marked [...].
  - **Nothing refers outside the folder:** `build_notebook.py` refuses references to `docs/`, the plan's tasks (task 5.3 aside, which the notes define) and commits in both documents (`OUTSIDE`), and `make_submission.py` runs the same check on every text file of `submission/`, the executed notebook's outputs included. The code it copies now cites `technical_notes.md` (D.1-D.5, Problems 1-6) or the report; its usage lines no longer assume the repository; the text reports' headers name no repository file (and `budget_sweep.txt` no longer names Stanford Cars when it has no runs); the slurm README no longer cites the plan or the GitHub repository, explains the Stanford Cars split fix in place and no longer lists `treino2.sh`; `training/README.md` (in `make_submission.py`), `submission/README.md` and `slides.txt` follow the new numbering.
  - **`report_notebook.py`:** the table functions are named after what they compute (`table_6` -> `budget_table`, ...), since the numbers changed.
  - **Checked:** the zip, unzipped into an empty folder, with a new environment from `requirements.txt`: the notebook runs in 922 s (the chain 913 s, 15 processes), no errors; its 21 computed cells give exactly the outputs of the previous notebook under the new numbering, the six figures included. Tables T2-T5 of the notes match what their functions compute, number for number (T3's "one seed only (94)" is R1 m = 2, < 5% on CIFAR-100, which starts in seed 42 only, at epoch 94). The text reports the notebook writes have no outside references and no private details. The tests pass (10 of 10). The repository's text reports in `experiments/analysis/output/` were reprinted from the saved tables (`--report-only` where the script has it): only their header lines changed.
- [x] **8.8** The delivery, and `docs/report/` brought back in line with it. From 2026-12-08, the group's review and the last changes went into `submission/` directly: the students' numbers in the subtitle, a shorter literature review and reference list, no dates, section 6 reduced to the expectations about the start rules and a few diverse checkpoints (Tables 4 and 5), a cache reset in the setup cell, and the expectation documents without their dates, status notes, notes on cuts and […] marks. The slides are `G4_presentation.pdf`, and `slides.txt` is gone. Submitted on 2026-12-09. Then the edits were ported back (the user: "you'll make everything match after"): `report.md` and `technical_notes.md` hold the delivered text, and `build_notebook.py` the setup cell and the note on how to run the notebook. The expectation documents are still read from their commits, and every edit of the submitted version is listed in `EDITS`, checked to apply exactly once.
  - **Checked:** built into an empty folder, `technical_notes.md` is byte-identical to the one in `submission/`, and so is `report.ipynb`, apart from what running it adds (outputs, execution counts, the kernel's name and version). `make_submission.py`, run on a copy of `submission/`, changes no file and finds nothing private and no outside reference.

## 5. Report outline

The report is [`docs/report/report.md`](report/report.md), re-centered on the starting question after Phase 7 (task 6.5):
- 1 Introduction; 2 Background (selective classification, SPTD, our reproduction); 3 The limitation;
- 4 Method: diverse selection, the budget sweep, rules R0–R6, controls, diagnostics;
- 5 Setup; 6 Expectations, written before the results (Phase 7, then Phases 4–5);
- 7 Results: how close a few diverse checkpoints get (the main result), against SR, where selection starts at small budgets, the rules, diversity against controls;
- 8 Analysis: the start's floor and the cost of keeping k, what makes a checkpoint useful, what diversity adds, the first checkpoints, what the rules measure, SPTD against SR, which rules hold up; Food-101 (8.9), post hoc;
- 9 Discussion and limits of this study; 10 Side findings; 11 Conclusion and future work.
- No appendices since task 8.7: the reproducibility audit, the detailed checks, every rule's start and result, where every number comes from and the expectation documents as committed are in `docs/report/technical_notes.md` (sections 1, 4, 6 and 8).

## 6. Open decisions

- **Validation granularity (task 2.2):** decided, yes.
- **Extra datasets:** decided, FashionMNIST and GTSRB, last priority (Phase 5).
- **Expectations before results:** decided; committed before the pipeline runs on the new results (task 4.2).
- **AURC vs starting epoch as the central analysis:** decided (task 4.4).
- **Seeds:** decided, 3 per dataset. All 15 runs finished: the 9 of Phase 4 (Phase 3) and the 6 of Phase 5.
- **The Phase 1 notebook:** decided (task 4.12): kept as a record, with only a note added at the top, since the Phase 1 documents cite its sections. The results are in `notebooks/results.ipynb`.
- **Extra datasets after the report:** decided, Stanford Cars and Food-101 (task 5.3).
- **Submission format (Phase 8):** a zip on Moodle with a ready-to-execute notebook and everything it needs to reproduce the results. Decided on 2026-12-05: slides by the user, no size limit, notebook delivered executed, expectations inside the notebook (since task 8.7, in `technical_notes.md`). The notebook is the report, with no separate report. File naming (2026-12-06): `submission/report.ipynb`, zipped with `submission/` as its top folder.
- **The report's form:** decided on 2026-12-06 (task 8.7): a lean notebook that tells the whole story (results, figures, expectations and analysis), and `technical_notes.md` for the technical details and the expectation documents. Nothing in `submission/` refers to files outside it.
- **Stanford Cars:** decided on 2026-12-06: no more cluster runs. Reported at first as runs that didn't train (report section 8.10), then, the same day, removed from the report and the submission (task 8.6).
- **Stanford Cars' epochs:** decided on 2026-12-05: 100, like every other run of the study, as the expectations assume (T = 200). The paper trains for 400.
- **The report's question:** decided on 2026-12-04: the starting question, whether a few diverse checkpoints get SPTD close to all of them, and how many it takes (Phase 7, task 6.5). "A few" means 20 or fewer, 50 at most, not a third or a quarter of the run. The start rules stay, as what diverse selection needs to work.
- **The learning-rate-schedule experiment:** decided on 2026-12-09: not run. The project ended with the delivery, and the experiment stays among the report's next steps (section 11).

## References

- Rabanser et al. *Selective Prediction via Training Dynamics.* TMLR 2025. [arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)
- Geifman & El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
- Gonzalez. *Clustering to Minimize the Maximum Intercluster Distance.* Theoretical Computer Science, 1985 (farthest-first / k-center).
- Satopää et al. *Finding a "Kneedle" in a Haystack: Detecting Knee Points in System Behavior.* ICDCS Workshops, 2011 (knee detection, rule R3).
- Toneva et al. *An Empirical Study of Example Forgetting during Deep Neural Network Learning.* ICLR 2019.
- Jiang et al. (2020): the paper's source for "difficult examples are learned later". Take the exact reference from its bibliography.
