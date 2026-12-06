# Technical notes

*A companion to `report.ipynb`, the report. The report tells the whole story and doesn't need these notes. They hold the details behind it: what we fixed and changed in the released code, more on the data and the method, the tables and checks behind some statements of sections 7 and 8, where each number comes from, and the expectation documents as we wrote them before each round of results.*

1. The released code: problems found, fixes and changes
2. Data, training and runs
3. Method details
4. Details behind sections 7 and 8 of the report
5. Side findings, in detail
6. Where the numbers come from
7. How the literature was searched
8. The expectation documents, as written

The study ran in stages of our project plan, and these notes, like the report, name the rounds of results after them: Phase 1 is our first run (CIFAR-10, seed 42, whose validation images were still augmented; Problem 5 below); Phase 4 the nine runs on CIFAR-10, CIFAR-100 and SVHN; Phase 5 the six runs on FashionMNIST and GTSRB; Phase 7 the budget sweep on those 15 runs; and task 5.3 the three runs on Food-101.

## 1. The released code: problems found, fixes and changes

We started from the code the authors released with the paper. It is in `training/sptd_code/`, with our changes; `main.py` trains one run. It didn't run as published: Table T1 lists the six problems we found, in the order we found them, and what we did about each.

**Table T1.** Problems found in the released code, and what we did.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Training is stable at first (62% accuracy after 3 epochs), then diverges: the loss becomes NaN and accuracy falls to chance | The code's defaults (learning rate 0.1, weight decay $5 \cdot 10^{-4}$) differ from the paper's ($10^{-2}$ and $10^{-4}$, Sec. 4.1) | Pass the paper's values |
| 2 | NaN loss even with the entropy term's weight set to 0 | $\log 0$ when a softmax probability underflows to 0, and $0 \cdot (-\infty)$ = NaN | $\log(p + 10^{-12})$ |
| 3 | A crash when the validation predictions are concatenated | Validation was recorded once per epoch, as 1-D tensors, while test was recorded every 50 mini-batches | First `stack` instead of `cat`; later, validation is recorded at the same checkpoints as test, so both have $T$ checkpoints |
| 4 | A new 100-epoch run "finishes" in seconds, at 10% accuracy | The results folder ignored the training settings, so an earlier, failed run's model was silently reloaded | Folder names include every training setting and a results version; each run saves its `config.json` |
| 5 | Settings chosen on validation don't carry over to test | Validation images were augmented like training images (random crops and flips) | Validation uses the test transform |
| 6 | `import wandb` fails in a fresh environment | Unpinned dependencies (`sentry-sdk` 2.x, new `setuptools`) | Pin `sentry-sdk<2` and `setuptools<70`. On the cluster's H100 GPUs, use the CUDA 11.8 build of the same PyTorch |

### Problem 1. Default hyperparameters that diverge

With the code's defaults (`--lr 0.1`, `--weight-decay 5e-4`), training is stable for a few epochs (62% accuracy after 3), then diverges: the loss becomes NaN and accuracy falls to about 10%, chance on CIFAR-10. The paper trains "using the SGD optimizer with an initial learning rate of 10⁻², momentum 0.9, and weight decay 10⁻⁴" (Sec. 4.1): 10 and 5 times lower than the code's defaults. We pass the paper's values, `--lr 0.01 --weight-decay 0.0001`. The code's default schedule, which halves the learning rate every 25 epochs, already matches the paper.

### Problem 2. NaN from $\log 0$ in the entropy term

Even with the entropy term's weight set to 0 (`--beta-entropy 0`), the loss still became NaN in the first epochs. In `train()`, the entropy is computed as `-torch.sum(output * torch.log(output), dim=1)` on the softmax output. When a probability underflows to exactly 0, $\log 0 = -\infty$ and $0 \cdot (-\infty)$ is NaN, and multiplying a NaN by a weight of 0 leaves it NaN. We add a small constant inside the logarithm, `torch.log(output + 1e-12)`, the usual way to stabilise an entropy; the value changes negligibly.

### Problem 3. Validation predictions that couldn't be concatenated

Training ended with `IndexError: Dimension out of range` at `preds_val = torch.cat(preds_val, dim=1)`. Test predictions were recorded every `--batch-checkpoint-freq` mini-batches, as 2-D blocks, but validation predictions only once per epoch, flattened to 1-D, so there was no second dimension to concatenate along. We first used `torch.stack` instead. Later, we recorded the validation predictions at the same checkpoints as the test predictions, inside the training loop; the original `torch.cat` then works, and column $t$ of the validation and test predictions comes from the same model.

### Problem 4. Results silently reused from earlier runs

A new 100-epoch run, with the right hyperparameters, "finished" in seconds, at 10% test accuracy. `main.py` skips training when the final model's file already exists in the run's results folder, and that folder's name depended only on the dataset, the method, the seed and the privacy setting, not on the training settings. So the model of an earlier run that had diverged, with the same name, was reloaded. The folder name now includes every training setting (epochs, learning rate, weight decay, momentum, batch size, schedule, entropy weight, validation fraction and checkpoint frequency) and a version of the results (`RESULTS_VERSION`, now `v3`), and each run saves its settings in `config.json`. A run with exactly the same settings still reloads the model, on purpose: that is how a model is re-evaluated without training it again.

### Problem 5. Validation images augmented like training images

Settings chosen on validation didn't carry over to test. On our first run, validation chose a start at 40% of training for diverse selection, clearly worse on test than 10%. Late in training, the validation predictions changed 3–4 times more per epoch than the test predictions (9.2% of the points per epoch over epochs 75–99, against 2.8%). The validation set was built with the training transform, random crops and flips, so each epoch saw every validation image differently, and the validation disagreements mixed the training dynamics with augmentation noise. The same pattern held for every dataset. The validation set now uses the test transform; training is unchanged. Our first run's validation predictions can't be fixed without training it again, so everything that uses validation was redone on the new runs.

### Problem 6. An environment that no longer installs

After `pip install -r requirements.txt` in a fresh environment, `import wandb` fails, first with `module 'sentry_sdk' has no attribute 'Hub'`, then with `No module named 'pkg_resources'`. The file pins `wandb==0.14.0` but not its dependencies, so pip installs `sentry-sdk` 2.x, which removed `Hub`, and a recent `setuptools`, which no longer includes `pkg_resources`. We pin `sentry-sdk<2` and `setuptools<70`. On the cluster's H100 GPUs, the pinned `torch==2.0.0+cu117` has no kernels for their compute capability (9.0), so the cluster environment uses the CUDA 11.8 build of the same PyTorch (`training/experiments/slurm/requirements_cluster.txt`), and each job runs a kernel on the GPU before training, to fail early.

### Other changes to the code

- **Results folder and `config.json`** (Problem 4).
- **Validation recorded at every checkpoint.** Validation predictions are recorded at the same checkpoints as test predictions, every `--batch-checkpoint-freq` mini-batches (8 times per epoch on CIFAR-10), instead of once per epoch, so a checkpoint chosen on validation is the same model on test. The options `--nntd-eval-checkpoints-start/step` used to pick different checkpoints on validation (epochs) and on test (mini-batches); now they pick the same ones.
- **More outputs.** The true labels of validation and test, and the final model's softmax outputs, used for Softmax Response.
- **A safer intermediate checkpoint.** The checkpoint from which a stopped run resumes is written to a temporary file and then renamed, so a job killed while writing it, for example at the cluster's 12-hour limit, leaves the previous one intact. Results don't change.

With these fixes, our first CIFAR-10 run, `python main.py --sc-method nntd --epochs 100 --dataset cifar10 --seed 42 --lr 0.01 --weight-decay 0.0001`, reached 89.6% test accuracy, against 92.9% in the paper's Table 1 with 200 epochs.

## 2. Data, training and runs

- **Training.** Every run is a ResNet-18 trained with SGD (learning rate 0.01, momentum 0.9, weight decay $10^{-4}$, batch size 128) for 100 epochs, with the learning rate halved after epochs 25, 50 and 75, and the code's entropy term with weight 0.01 (report, section 2.3). Seeds 42, 43 and 44. The scripts that trained the 18 runs on a SLURM cluster are in `training/experiments/slurm/`, with a README.
- **Checkpoints.** Predictions on the validation and test sets are recorded after the first mini-batch (checkpoint 0) and then every 50 mini-batches: 6–11 checkpoints per epoch, T = 600–1,100 in all (report, Table 3). The last checkpoint, $T-1$, is the final model.
- **Splits.** The validation set is a random 10% of each training set, drawn with the run's seed; the test set is the dataset's own.
- **Augmentation.** Training images only: random crops and flips on CIFAR-10 and CIFAR-100, random crops and rotations on SVHN, none on FashionMNIST and GTSRB. Food-101's (†) is stronger: random resized crop to 224×224, flip, rotation, and, each with probability 0.5, sharpness, greyscale, perspective and posterize. Validation and test images are never augmented (Problem 5).
- **FashionMNIST.** Its images have one channel, so the ResNet-18's first convolution is adapted to one channel (7×7, stride 2).
- **GTSRB.** The official server was down, so the images come from a Zenodo copy of the dataset, converted losslessly (`training/experiments/slurm/gtsrb_from_zenodo.py`). Its counts and labels match the original release as far as we could check. Its validation set leaks: its training images come in tracks of about 30 frames of the same sign, and the code splits images at random, so every validation image has near-duplicates in training, while the test set comes from separate tracks. We kept the split, so validation is 99.5–99.7% accurate, against 95.7–96.3% on test.
- **Food-101.** The released code trains it with torchvision's ResNet-18 for 224×224 images, untrained, and the stronger augmentation above, so where it differs from the other five datasets, we can't tell whether the data or the model is the cause. Its training labels are noisy by design, and its test labels were cleaned, so validation, drawn from the training images, is 4.8–5.7 points less accurate than test. The paper trains it for 200 epochs with the same schedule, so our runs are its first 100 epochs.
- **What `data/` holds.** One file per run, `<dataset>_seed<seed>.npz`: the class each checkpoint predicts for every validation and test image, the true labels, the final model's softmax on test, and the run's settings. `training/experiments/analysis/export_data.py` wrote them from the runs' folders of predictions, and checked every array bit for bit.

## 3. Method details

The code is in `src/sptd_analysis/`, a small package that the analysis scripts share.

- **Exact AURC** (`exact_aurc` in `metrics.py`). Points are sorted by score, and the selective risk is averaged over the coverages $1/n, 2/n, \dots, 1$, with no grid of thresholds. Inside a group of tied scores, each position counts the expected number of errors under a random order of the group, so the result doesn't depend on how ties are broken.
- **Paired bootstrap** (`paired_bootstrap` in `metrics.py`). 1,000 resamples of the test points, with replacement and the same resample for both methods. The interval is the 2.5th to 97.5th percentile of the AURC difference.
- **Softmax Response** (`softmax_response` in `selection.py`). The final model's prediction, and as score the sum of the probabilities of the other classes. That equals $1 - \max_y p$, without the cancellation that ties many points in float32 (section 5).
- **Diverse selection** (`selection.py`). Farthest-first on the validation disagreement flags, with the Hamming distance. It starts from $T-2$, adds the candidate farthest from those already chosen, breaks ties by taking the earliest candidate, and is nested in $k$.
- **The rules** (`rules.py`). A rule returns the first checkpoint where its condition holds, or nothing if it never does; a rule gets a verdict only if it starts in every seed. Change rates are measured over one epoch, between checkpoint $t$ and the checkpoint one epoch earlier, so a threshold means the same however often checkpoints are recorded.
  - R1: the one-epoch change rate, averaged at $t$, one epoch earlier, ..., $m-1$ epochs earlier, is below the threshold.
  - R2: the change rate, averaged over 3 epochs, falls below a fraction of its peak, after the peak.
  - R3: Kneedle (Satopää et al., 2011) on that change rate, from its peak to the end of training: after scaling both axes to [0, 1], the point farthest below the straight line from the first point to the last.
  - R4: the share of validation points predicted as the final model predicts them reaches the threshold.
  - R5: validation accuracy reaches a fraction of its final value.
  - R6: the first checkpoint after the first learning-rate drop, epoch 25.
- **Controls** (report, section 4.4). The random ones are averaged over 100 draws, with fixed seeds.
- **The anchors** (`anchors` and `select_anchored` in `selection.py`). For each level of 25%, 50% and 75%, the first checkpoint from checkpoint 1 on whose validation predictions agree with the final model's on at least that share of points. They come first, then diverse selection's picks after the start, until there are $k$ distinct checkpoints, so they count in the budget.
- **Diagnostics** (`mechanisms.py`). Separation $J$, its onset, SPTD on one epoch and the floor are defined in the report (section 4.5). The *plateau check* behind section 8.5 averages each rule's quantity over the last 5 epochs of each learning-rate phase, and predicts that a rule starts in the first phase exactly when that phase's level meets its threshold.

## 4. Details behind sections 7 and 8 of the report

Each part below adds to the report's section of the same number.

### 7.1 How close a few diverse checkpoints get

- On CIFAR-10, SVHN, FashionMNIST and GTSRB, no selection of 50 or fewer gets within 10% of all checkpoints, in every seed or on average. Only one seed does: GTSRB seed 44, from k = 15.
- Diverse selection after R0 10% is better than evenly spaced picks over the run in 27 of the 28 cases with k ≤ 50 on the four datasets other than GTSRB (23 beyond noise). Evenly spaced picks over the run are better in every seed at k = 100 and 400 on CIFAR-10, and from k = 100 on SVHN.
- On Food-101, from k = 10 on, diverse selection after R0 10% is worse than both evenly spaced selections by 4–13% up to k = 50; at k = 10, 20 and 50, the best of the four selections is an evenly spaced one.
- On GTSRB, diverse selection after R4 ≥ 70% stays at 1.11–1.13 from k = 30 to 400, while evenly spaced picks over the run, which reach the first epochs, fall from 7.92 at k = 10 to 1.15 at 400.

### 7.2 Against SR

- The two ties at k = 50 are at 1.00 (CIFAR-100) and 1.05 (FashionMNIST) times SR's AURC, on average.
- On GTSRB, the closest selection to SR is diverse selection after R4 ≥ 70% at k = 400, with 1.8 times SR's AURC on average.
- On Food-101, every selection is worse than SR beyond noise at every k ≤ 30. Evenly spaced picks tie with SR from k = 100, and diverse selection after R4 ≥ 70% from k = 200.
- On SVHN, diverse selection's advantage over SR is beyond noise from k = 100 after R4 ≥ 70%, and from k = 200 after R0 10%.
- With more than 50 checkpoints, diverse selection also beats SR in every seed on CIFAR-100 (after R0 10%, at k = 200 and 400, within noise) and on FashionMNIST (after R4 ≥ 70%, at k = 200 and 400, beyond noise). On CIFAR-10 and Food-101, no selection does at any budget.

### 7.3 Where selection starts

**Table T2.** The AURC-vs-start curve of the report's Figure 2 at some start epochs (k = 3, test AURC × 1000, mean over seeds). `rn.start_curve(OUT)` in the notebook recomputes it.

| Start epoch | 0 | 1 | 2 | 5 | 10 | 20 | 24 | 25 | 30 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 69.1 | 50.8 | 49.4 | 48.5 | 46.9 | 48.0 | 52.9 | 54.4 | 56.0 | 64.8 | 68.4 |
| CIFAR-100 | 246.6 | 231.5 | 215.3 | 211.3 | 209.9 | 214.8 | 221.8 | 232.9 | 250.7 | 282.2 | 299.0 |
| SVHN | 22.7 | 15.0 | 13.2 | 14.3 | 14.8 | 16.3 | 16.7 | 17.8 | 18.1 | 21.0 | 22.6 |
| FashionMNIST | 48.7 | 43.2 | 40.9 | 43.4 | 44.7 | 48.0 | 52.6 | 59.0 | 66.4 | 74.7 | 75.4 |
| GTSRB | 20.8 | 17.8 | 19.5 | 31.9 | 33.9 | 34.8 | 35.3 | 35.2 | 35.5 | 35.7 | 35.7 |
| Food-101 | 140.1 | 137.9 | 135.1 | 130.1 | 118.1 | 116.3 | 114.7 | 116.5 | 117.9 | 127.8 | 130.8 |

- On FashionMNIST and GTSRB, more checkpoints help an early start much more than a late one. On GTSRB, going from k = 3 to k = 10 lowers the AURC from 20.8 to 6.2 from start 0, but only from 35.5 to 33.4 from start 30. Over starts 0–30, the gap between the best and the worst start shrinks as k grows on the Phase 4 datasets, as we expected (S1), but grows on these two (Q3, refuted).

### 7.4 Where the rules start, and how they do

**Table T3.** Each rule's start epoch (whole epochs, mean over seeds) → diverse selection's test AURC at k = 3 (× 1000), with the verdict against R0 10%: ++ (−−) better (worse) beyond test noise in every seed; \+ (−) better (worse) in every seed by sign only; = otherwise. `rn.rule_starts(OUT)` recomputes it; the verdicts at k = 5 and 10 are in `outputs/report_tables.txt`.

| Rule | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB | Food-101 |
|---|---|---|---|---|---|---|
| R0 0% | 0 → 69.1 −− | 0 → 246.6 −− | 0 → 22.7 −− | 0 → 48.7 − | 0 → 20.8 ++ | 0 → 140.1 −− |
| R0 5% | 5 → 48.5 = | 5 → 211.3 = | 5 → 14.3 = | 5 → 43.4 + | 5 → 31.9 = | 5 → 130.1 −− |
| **R0 10%** | 10 → 46.9 | 10 → 209.9 | 10 → 14.8 | 10 → 44.7 | 10 → 33.9 | 10 → 118.1 |
| R0 20% | 20 → 48.0 = | 20 → 214.8 − | 20 → 16.3 −− | 20 → 48.0 − | 20 → 34.8 − | 20 → 116.3 = |
| R0 30% | 30 → 56.0 −− | 30 → 250.7 −− | 30 → 18.1 −− | 30 → 66.4 −− | 30 → 35.5 −− | 30 → 117.9 = |
| R1 m = 2, < 5% | 52.0 → 67.5 −− | one seed only (94) | 7.3 → 14.8 = | 25.7 → 62.8 −− | 2.0 → 22.0 ++ | 2.0 → 135.1 −− |
| R1 m = 2, < 10% | 26.0 → 57.1 −− | 72.0 → 312.6 −− | 3.0 → 13.9 + | 2.0 → 41.3 + | 2.0 → 21.7 ++ | 2.0 → 135.1 −− |
| R1 m = 2, < 15% | 11.3 → 48.4 = | 51.3 → 294.2 −− | 2.0 → 13.5 + | 2.0 → 41.8 + | 2.0 → 21.7 ++ | 2.0 → 135.1 −− |
| R1 m = 2, < 20% | 6.7 → 46.0 = | 46.3 → 278.8 −− | 2.0 → 14.0 = | 2.0 → 40.9 + | 2.0 → 20.4 ++ | 2.0 → 135.1 −− |
| R1 m = 3, < 5% | 53.0 → 68.5 −− | never | 8.3 → 15.1 = | 26.0 → 63.0 −− | 3.0 → 27.0 ++ | 3.0 → 133.6 −− |
| R1 m = 3, < 10% | 26.0 → 57.1 −− | 73.3 → 312.8 −− | 3.7 → 15.0 = | 3.0 → 43.1 + | 3.0 → 26.8 ++ | 3.0 → 133.6 −− |
| R1 m = 3, < 15% | 12.7 → 48.7 − | 52.0 → 294.9 −− | 3.0 → 14.2 + | 3.0 → 43.2 + | 3.0 → 26.8 ++ | 3.0 → 133.6 −− |
| R1 m = 3, < 20% | 7.0 → 45.9 = | 50.3 → 290.4 −− | 3.0 → 14.2 + | 3.0 → 43.2 + | 3.0 → 26.8 ++ | 3.0 → 133.6 −− |
| R2 < 25% of peak | 14.0 → 47.7 = | 52.0 → 294.9 −− | 3.7 → 15.0 = | 3.0 → 43.1 + | 3.0 → 26.8 ++ | 77.0 → 142.7 −− |
| R2 < 50% of peak | 4.0 → 48.7 = | 25.3 → 241.0 −− | 3.0 → 14.2 + | 3.0 → 43.2 + | 3.0 → 26.8 ++ | 29.7 → 117.3 = |
| R3 knee | 12.7 → 47.7 = | 28.0 → 249.9 −− | 7.7 → 14.6 = | 4.7 → 43.1 + | 4.7 → 31.5 = | 28.3 → 117.9 = |
| R4 ≥ 70% | 2.0 → 48.8 − | 25.0 → 238.6 −− | 0.0 → 14.1 = | 0.0 → 39.6 + | 0.0 → 13.9 ++ | 44.3 → 120.2 = |
| R4 ≥ 80% | 6.0 → 47.1 = | 39.0 → 257.0 −− | 0.0 → 14.5 = | 0.0 → 40.1 + | 0.0 → 14.9 ++ | 71.7 → 135.9 −− |
| R4 ≥ 90% | 23.7 → 52.4 − | 74.7 → 317.2 −− | 1.7 → 14.4 = | 1.0 → 41.4 + | 0.0 → 15.6 ++ | 99.0 → 259.1 −− |
| R5 ≥ 90% of final | 7.7 → 46.7 = | 17.0 → 214.5 − | 1.0 → 14.3 + | 0.0 → 40.5 + | 0.0 → 15.6 ++ | 47.0 → 122.8 −− |
| R5 ≥ 95% of final | 16.7 → 47.2 = | 25.0 → 238.6 −− | 2.0 → 13.9 = | 0.3 → 42.0 + | 0.0 → 15.7 ++ | 52.7 → 129.7 −− |
| R5 ≥ 98% of final | 25.0 → 56.5 −− | 32.0 → 254.0 −− | 5.7 → 14.8 = | 2.7 → 42.1 + | 1.0 → 17.3 ++ | 75.0 → 143.3 −− |
| R6 first drop | 25 → 54.4 −− | 25 → 232.9 −− | 25 → 17.8 −− | 25 → 59.0 −− | 25 → 35.2 − | 25 → 116.5 + |

- On CIFAR-10 and SVHN at k = 3, the rules worse than R0 10% beyond noise are those that start at the first checkpoint or at the first drop or later, plus R0 20% on SVHN.
- On FashionMNIST, the rules better than R0 10% in every seed are better beyond noise only at k = 5 (8 rules) and k = 10 (3).
- On Food-101 at k = 3, the rules worse beyond noise are R1's eight settings, R5 ≥ 90% (epoch 47), and the rules that start after the second drop: R2 < 25%, R4 ≥ 80% and ≥ 90%, R5 ≥ 95% and ≥ 98%. R6 (epoch 25) is better in every seed, within noise.
- Validation ranks the start epochs as test does: Spearman 0.90–0.98 on the Phase 4 datasets, 0.97–0.99 on FashionMNIST and 0.80–0.91 on Food-101. On GTSRB, where validation leaks, the correlation is −0.14 to 0.61.

### 7.5 Diversity, against picks from the same part of training

- On the first five datasets, diverse selection loses to the window control in every seed for 0–4 rules per dataset and k, all starting at epoch 5 or earlier; most are R0 0%. On GTSRB it never loses.
- On Food-101 at k = 3 it loses for 11 rules: the ten that start in epochs 0–5, and R4 ≥ 90%, which starts at the last checkpoint.

### 8.1 The start's floor and the cost of keeping k

- On Food-101, cutting the first 25 epochs costs 1%, and R4 ≥ 70%'s start, at epochs 43–47, at most 2.1%.
- After the 10% start on FashionMNIST, diverse selection reaches its floor already at k = 100 (1.18). On Food-101, it is still 11% above its floor at k = 400.
- At k = 20, the second factor of the report's Table 11 is 1.70 against 1.37 on CIFAR-10, 1.49 against 1.34 on SVHN and 1.42 against 1.34 on FashionMNIST, for R4 ≥ 70% against the 10% start. Farthest-first spends many of its first picks right after the start: on CIFAR-10 at k = 20, R4 ≥ 70%'s median pick is at epoch 3.8, against 13.2 after the 10% start.

### 8.2 What makes a checkpoint useful

**Table T4.** Separation $J$ (%) and test AURC × 1000 of SPTD using one epoch's checkpoints only. Test, mean over the epoch's checkpoints and over seeds. A random ranking would score 105, 375, 41, 81, 40 and 259. `rn.separation(OUT)` recomputes it.

| Epoch | 0 | 1 | 2 | 3 | 5 | 10 | 24 | 26 | 49 | 99 |
|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10: J | 19.4 | 30.8 | 35.0 | 36.7 | 38.5 | 39.3 | 36.9 | 33.4 | 29.8 | 12.2 |
| CIFAR-10: AURC | 56.9 | 46.7 | 42.7 | 40.0 | 38.0 | 37.0 | 35.2 | 45.5 | 43.1 | 79.0 |
| CIFAR-100: J | 2.7 | 12.5 | 20.6 | 27.9 | 33.5 | 39.9 | 39.1 | 35.3 | 27.2 | 8.4 |
| CIFAR-100: AURC | 327.1 | 270.4 | 238.8 | 215.0 | 199.3 | 181.9 | 173.3 | 208.4 | 221.7 | 328.1 |
| SVHN: J | 31.2 | 51.5 | 52.7 | 52.0 | 52.0 | 50.9 | 46.6 | 44.6 | 37.6 | 16.7 |
| SVHN: AURC | 10.7 | 9.9 | 9.6 | 10.0 | 10.0 | 10.6 | 11.3 | 14.3 | 13.8 | 26.5 |
| FashionMNIST: J | 32.9 | 36.0 | 35.9 | 34.4 | 33.7 | 30.8 | 23.2 | 14.1 | 5.3 | 3.0 |
| FashionMNIST: AURC | 27.6 | 30.3 | 29.8 | 29.9 | 28.6 | 29.4 | 34.6 | 57.9 | 71.9 | 75.4 |
| GTSRB: J | 32.9 | 37.7 | 31.2 | 24.3 | 14.3 | 9.5 | 7.0 | 6.7 | 6.3 | 6.3 |
| GTSRB: AURC | 8.5 | 9.7 | 13.3 | 19.0 | 31.1 | 33.8 | 34.7 | 35.1 | 34.6 | 34.5 |
| Food-101: J | 0.1 | 1.0 | 1.5 | 2.8 | 6.8 | 22.1 | 37.7 | 41.2 | 40.9 | 33.2 |
| Food-101: AURC | 251.9 | 245.9 | 238.3 | 226.3 | 196.8 | 142.3 | 103.3 | 108.2 | 96.9 | 122.4 |

- On FashionMNIST, $J$ is 36.0% at epoch 1, 23.2% at 24, and 14.1% after the drop. On GTSRB, from epoch 10 on, the checkpoints disagree with the final model on only 6–10% of its errors. On Food-101, $J$ is 37.7% at epoch 24, 41% at epochs 26–49, and 33% at epoch 99.
- SPTD on one epoch, over the last 15 epochs of the second phase against those of the first: 1.24–1.29 times worse on the Phase 4 datasets, 2.23 times on FashionMNIST, 1.01 on GTSRB, and 0.84 on Food-101.
- In Phase 4, diverse selection's first pick was within 2 epochs of its start in 84–98% of cases.
- The correlation of the start curve with the picks' mean $J$, across starts 0–60: −0.88 to −1.00 in all 27 combinations of dataset, k and seed of Phase 4; −0.97 to −0.99 on FashionMNIST; −0.85 to −0.93 on GTSRB, except in seed 43 (−0.37 to −0.69); −0.15 to −0.72 on Food-101. The GTSRB exception is not a failure of the explanation: over starts 0–10, the correlation is −0.88 to −0.99 in every seed and at every k. Beyond epoch 10, neither quantity moves much: within a seed, the AURC varies by 1.3–3.6 and $J$ by 1.6–5.3 points. Their ranking there is noise, and in seed 43 it drags down the correlation over 0–60.

### 8.3 What diversity adds, and where it stops

- At k = 3, the share of picks in a later learning-rate phase than the start is 0.0% on CIFAR-10, 2.4% on CIFAR-100, 0.0% on SVHN and FashionMNIST, 2.2% on GTSRB and 4.5% on Food-101 for diverse selection, against 29.7%, 25.7%, 18.5%, 12.5%, 14.1% and 23.2% for the window control.
- We split the gap to the window control in three, with the controls of the report's section 4.4: staying before the drop (45–62% of it on CIFAR, 29–38% on SVHN, 26–31% on FashionMNIST, 2–3% on GTSRB, and −17% to 1% on Food-101); even spacing instead of random picks within the phase; and what farthest-first adds beyond even spacing.
- Against evenly spaced picks to the next drop, diverse selection is better in every seed for 7–10 of 23 rules on CIFAR-10, 7–15 of 21 on CIFAR-100 and 7–9 of 23 on SVHN, depending on k; for 17–21 of 23 on FashionMNIST and GTSRB; and on Food-101, for 9 of 23 at k = 3 and 20–21 at k = 5 and 10.

**Table T5.** Test points that no pick flags (score 0), and their error rate, at k = 3, mean over rules. `rn.unflagged(OUT)` recomputes it.

| | Diverse | Evenly spaced to the next drop | Random in 25 epochs |
|---|---|---|---|
| CIFAR-10: unflagged points (their error rate) | 75.1% (4.6%) | 81.3% (4.9%) | 83.7% (5.2%) |
| CIFAR-100 | 66.5% (23.1%) | 68.5% (23.8%) | 71.2% (25.0%) |
| SVHN | 86.1% (1.4%) | 91.1% (1.5%) | 93.6% (1.6%) |
| FashionMNIST | 86.6% (4.4%) | 89.6% (4.8%) | 92.1% (5.1%) |
| GTSRB | 90.7% (2.4%) | 94.1% (2.7%) | 98.2% (3.3%) |
| Food-101 | 33.5% (9.3%) | 36.9% (7.8%) | 44.8% (8.8%) |

- Food-101 is the exception: the points that diverse picks leave unflagged at k = 3 have more errors than those of evenly spaced picks (9.3% against 7.8%).
- Why the unflagged points matter: AURC weighs an error by how early it is accepted. An error at rank $r$ of $n$ adds about $\ln(n/r)/n$. With few checkpoints, ties decide much of the ranking, and exact AURC counts a tied group as ordered at random, so the errors in it cost at every coverage it spans.
- At k = 10, farthest-first after R0 10% puts 90% of its picks in the first learning-rate phase.
- On FashionMNIST and GTSRB at k = 3, diverse picks have $J$ = 30.4% and 25.5%, against 24.1% and 9.6% for the window control. On GTSRB, the window control's picks give a score of 0 to 98.2% of the test points.
- At k = 200, 26–47% of the picks of diverse selection after R0 10% are after epoch 24 on the four datasets other than GTSRB; on CIFAR-10 its ratio drops from 1.17 at k = 100 to 1.04.
- On CIFAR-10, epochs 25–99 alone score 1.21 times all checkpoints, worse than epochs 10–24, but all checkpoints from epoch 10 on give 1.03. On SVHN, all checkpoints from epoch 10 on still give 1.19. On Food-101, epochs 10–24 score 1.29 and epochs 25–99 1.01, and farthest-first still puts 67–80% of its picks in the first phase at k = 10 and 20.

### 8.4 The first checkpoints

- From R0 0%, and from start 0 on the curve, diverse selection picks checkpoint 0 in 93% of cases on the first five datasets, and never on Food-101. On GTSRB, R0 0% keeps checkpoints 0, 1–2 and $T-2$ and scores 20.8, while R4 ≥ 70% keeps checkpoints 2 and 3 (70–91% accurate on validation) and $T-2$ and scores 13.9. On FashionMNIST the two score 48.7 and 39.6. From start 0, diverse selection's AURC at k = 3 is 1.2–1.7 times the best start's.
- On CIFAR-10, FPR is still 28% at epoch 2, when R4 ≥ 70% starts; it is worse than R0 10% beyond noise from k = 10. On SVHN, where $J$ is near its maximum after one epoch, the rules that start half-way through epoch 0 tie with R0 10% at k = 3 and 5, and are worse within noise at k = 10; in the budget sweep, R4 ≥ 70% is better than the 10% start on SVHN in every seed from k = 15 on.
- SPTD's weights grow with the cube of $t$. On GTSRB, all flags of the first 10 epochs together weigh less than one flag at any checkpoint from epoch 24.5 on, so they can only reorder points whose flags from epoch 24.5 on are the same. In epochs 0–3, single checkpoints have $J$ = 24–38%, against 9.5% at epoch 10 and 6–7% from epoch 24 on (Table T4).
- Dropping checkpoint 1 alone costs 3–20% on GTSRB: the floor at checkpoint 2 is 1.03–1.20, depending on the seed.

### 8.5 What the rules measure

- The settings that start in the first learning-rate phase in every seed: all 16 on SVHN and GTSRB, 14 of 16 on FashionMNIST, 10 of 16 on CIFAR-10, 1 of 16 on CIFAR-100, and 8 of 16 on Food-101, the eight of R1, at epochs 2–3. The others wait for a drop: 61% of R1–R5's starts on CIFAR-100 fall within 3 epochs after a drop, against 9% by chance (16% on Food-101).
- On Food-101, the plateau check fails for all 24 cases of R1: R1's quantity is low in the first epochs, then rises to 53% at the end of the first phase. R1 fires at epochs 2–3, before the rise.
- CIFAR-100 against CIFAR-10, on validation at the end of the first phase (epochs 20–24): 36.1% of the points change prediction from one epoch to the next, against 13.3%. 77% of that gap comes from the points the final model gets wrong: CIFAR-100 has four times as many, and each changes more often. Half of all its changes are switches from one wrong class to another, against 19% on CIFAR-10.
- On CIFAR-100, validation accuracy levels off in the first phase at 90–93% of its final value, just past R5 ≥ 90%'s threshold, because accuracy doesn't see switches between wrong classes, and its right-to-wrong and wrong-to-right changes nearly cancel.
- On FashionMNIST, R1 < 5% waits for the drop (epochs 25–26) because R1's quantity levels off at 6.3–6.5% at the end of the first phase. 72–77% of those late changes are on T-shirts, pullovers, coats and shirts, which are 40–41% of the points. Unlike on CIFAR-100, they go mostly between the right class and a wrong one.

### 8.6 One mechanism, opposite outcomes

- On GTSRB at k = 3, against 33.9 for R0 10%: R4 ≥ 70% starts in epoch 0 and scores 13.9; R1 with m = 2 starts at epochs 2.3–2.7 and scores 20.4–22.0; R1 with m = 3 and R2 start at 3.3–3.7 and score 26.8–27.0; R3 starts at 4.3–5.5 and scores 31.5.

### 8.7 SPTD with all checkpoints against SR

- On SVHN, SR's most confident errors, those below the median point's uncertainty, are 6–7% of its errors.
- On GTSRB, at 50% coverage, SR's selective risk is 0.04%, against SPTD's 0.20%. SPTD's weights give epochs 0–4, where GTSRB's useful checkpoints are, under 0.001% of the total weight. But with equal weights, SPTD with all checkpoints gets worse (4.1–5.1 against 3.7–4.4), and with equal weights on epochs 0–4 only, also worse (4.2–5.3).

### 8.8 Which rules hold up

- On Food-101, only R0 0%, R1, R4 ≥ 80% and R5 ≥ 95% land more than 10% above the best start at k = 3.

### 8.9 Food-101

- At epoch 10, 2.5% of CIFAR-100's validation images are in its most frequent class. On Food-101 it is 55% (50–60% per seed) at epoch 10, 28% at 15, 10% at 20 and 5% at 25.
- Within one epoch, 63–71% of CIFAR-100's test points change prediction at epochs 10–20, and 78–87% of Food-101's.
- At k = 20, the lowest point of Food-101's start curve is at epoch 41, at 1.19 times all checkpoints.

### 9.2 Limits

- After epoch 10, GTSRB's 539 candidates have only 10, 90 and 20 distinct validation disagreement vectors (seeds 42, 43 and 44). So farthest-first soon runs out of distinct candidates and takes the rest in order, which affects both diverse selections on GTSRB at large k.
- $J$ summarises single checkpoints, while SPTD combines several, with weights. $J$ explains how the start curve is ordered, but it is not a model of the AURC, and some cases it doesn't explain: diverse selection against evenly spaced picks for some early starts.
- What selection still costs: diverse selection, R4 and R5 need the final model, and R2 and R3 the whole run's change-rate curve. So every checkpoint's validation predictions must be recorded during training, and the candidate checkpoints kept until training ends. The saving is at inference ($k + 1$ forward passes instead of $T$) and in long-term storage.
- The evenly spaced whole-run baseline includes checkpoint 0; we noticed this while writing the first draft of the report. Against random whole-run picks, the conclusion of the report's section 7.5 holds except on GTSRB.

## 5. Side findings, in detail

- **Softmax Response in float32 ties many points.** The released code computes SR's score as $1 - \max_y p$ in float32 (`get_sc_scores` in `main.py`). On our first run, the top probability was exactly 1.0 in float32 for 57.1% of the test points, so they all tie at a score of 0: no threshold can separate them, and no coverage below 57% can be chosen. Summing the other probabilities gives the same quantity without this cancellation, and without ties: an exact AURC of 0.0175 instead of 0.0198. The paper's Table 1 shows a plateau that fits this, with SR's accuracy on CIFAR-10 flat at 98.5–98.7% from 70% coverage down to 10%, while every other method climbs towards 100%. We haven't confirmed how the paper computed SR, so we don't claim that its SR results are biased; only that this computation would produce such a plateau. The code's entropy term (below) makes the model more confident, and may add to these ties; we didn't check.
- **The released code's AURC is an approximation.** It uses 100,000 thresholds spaced evenly between 0 and the highest score, so scores closer together than 1/100,000 of the maximum can fall into the same step and count as tied. For SPTD's scores this doesn't matter (within 0.0002), but for the stable SR score it does: 0.0213 instead of the exact 0.0175. We use the exact AURC throughout.
- **The weighting exponent barely matters.** On our first run, κ = 1, 2 and 3 gave the same AURC to within 0.0003, for every subset we studied.
- **The entropy term.** In `train()`, the loss of every method, SPTD's and SR's included, has an extra term: `--beta-entropy` (0.01 by default) times the sum, over the mini-batch, of the entropy of the predictions. The cross-entropy is a mean and this term a sum over the 128 examples of the mini-batch, so it weighs 1.28 times the mean entropy. Minimising it makes the model more confident. The paper mentions entropy regularisation only for its SAT baseline ("we (i) train SAT with additional entropy regularization", footnote 5) and doesn't list it in its Table 3. We kept the code's default, so that all runs are comparable with our first one; its value is part of each run's settings.

## 6. Where the numbers come from

The notebook runs eight scripts, in `src/`, on the predictions in `data/`, in this order; each writes its tables (`.csv`), a text report (`.txt`) and, for the last, the figures, to `outputs/`:

1. `run_pipeline.py`: every rule's start, diverse selection after it and its controls at k = 3, 5 and 10, the AURC-vs-start curve, and the reference rows (SR, all checkpoints).
2. `deep_analysis.py`: the diagnostics of section 8 (separation $J$, SPTD on one epoch, where the picks fall, the plateau check).
3. `check_expectations.py`: the verdict on every expectation of Phases 4 and 5 and task 5.3 that the pipeline can check, and the distances of the report's Table 14.
4. `phase5_posthoc.py`: the post hoc checks of Phase 5 (sections 8.6 and 8.7).
5. `budget_sweep.py`: the budget sweep, k = 3 to 400, with its bootstrap intervals and diagnostics.
6. `budget_posthoc.py`: the floors, the spans of training and the checkpoint-1 and anchor checks of sections 8.1, 8.3, 8.4 and 8.9.
7. `report_tables.py`: the tables of the report that the scripts above don't print.
8. `deep_figures.py`: the six figures.

The notebook then builds each table of the report from those outputs with `src/report_notebook.py`. Table T6 says where each part of the report comes from.

**Table T6.** Sources of the numbers in the report and in these notes.

| In the report | Script | Output file |
|---|---|---|
| Tables 1, 3, 7, 8 and 9, and Tables T2–T4 of these notes; section 8.4 (checkpoint 0) | `report_tables.py` | `report_tables.txt` |
| Section 6 and Table 4, Phase 7; sections 7.1–7.2 and Table 6; Table 12, and the sweep's diagnostics in sections 8.1, 8.3 and 8.4 (where the picks fall, points at score 0, errors flagged) | `budget_sweep.py` | `budget_sweep.txt`, `budget_sweep.csv`, `budget_bootstrap.csv` |
| Tables 10, 11 and 13; the floors and spans of training in sections 8.1, 8.3 and 8.4 | `budget_posthoc.py` | `budget_posthoc.txt`, `budget_floor.csv` |
| Section 6 and Table 5, Phase 4 | `check_expectations.py` | `check_expectations.txt` |
| Section 6 and Table 5, Phase 5; Table 14 | `check_expectations.py` | `check_expectations_phase5.txt` |
| The other diagnostics of section 8, and Table T5 of these notes | `deep_analysis.py` | `deep_analysis.txt`, `deep_analysis_phase5.txt`, `deep/*.csv` |
| Post hoc checks in sections 8.6 and 8.7 | `phase5_posthoc.py` | `phase5_posthoc.txt` |
| Section 6 and Table 4, task 5.3; the Food-101 numbers of sections 7 and 8 | `check_expectations.py`, `budget_sweep.py`, `budget_posthoc.py`, `deep_analysis.py` | `check_expectations_cars_food.txt`, `deep_analysis_cars_food.txt`, and the files above |
| Section 8.9: the one-class start, and Table 15 | `report_notebook.py` (`one_class_start`, `cifar100_vs_food`), from the predictions, `deep/epochs.csv` and `budget_sweep.csv` | — |
| Figures 1–6 | `deep_figures.py` (Figure 1 also by `budget_sweep.py`) | `figures/` |
| Sections 2.2, 2.3, 3 (our first run) and 10 | `sanity_checks.py` | printed |

Some output files of task 5.3 are named `cars_food`: that round was planned with a second dataset, which the report leaves out because its runs didn't train. The weight shares in sections 2.2 and 8.4 follow from SPTD's formula alone. Our first run (Phase 1) is not one of the 18 runs, and its predictions are not included, so the few numbers that come from it (sections 2.2, 2.3, 3 and 10) are not recomputed by the notebook; `src/sanity_checks.py` computes them from that run's folder. `python src/test_sptd_analysis.py` runs the tests of the analysis code.

## 7. How the literature was searched

On 2026-12-05 we ran seven phrase queries over titles and abstracts in OpenAlex, such as `"selective classification"` and `"ensemble pruning" OR "ensemble selection" OR "selective ensemble"`, and screened the 25 most-cited results of each (175 records). Sorting by citations favours older work, so we added every paper that Semantic Scholar lists as citing SPTD (31), every work SPTD reviews or compares with (31), and five works we knew of: 242 records, 226 distinct works. We kept peer-reviewed work, or work SPTD cites, that proposes or evaluates a confidence or abstention method for deep classifiers (21 works), uses the checkpoints of one training run (10), selects a subset of trained models (8), or characterizes the early phase of training (4). Of the 183 works we excluded, 117 came from other fields, applied a method to one domain, or addressed another task, such as regression or language models.

## 8. The expectation documents, as written

Each round of results was preceded by a document of expectations (report, section 6). Here they are as they were committed, with the date and time of each commit, before the results they predict were analysed. Each is shown in full, with its title replaced by a heading and its own headings moved down two levels, except for cuts marked […]. The cuts remove what this folder doesn't hold: references to our project plan's task numbers, to the documents in which we then wrote the verdicts (the verdicts are in the report's Tables 4 and 5, and in sections 7 and 8), and to early drafts; and, in D.4 and D.5, the parts on a dataset that the report leaves out because its runs didn't train. A note under each heading says what was cut.

The documents cite some things in this folder under other names:
- they cite each other by file name: `expectations.md` is D.1, `expectations_phase5.md` D.2, `deep_analysis.md` the document whose section 8 is D.3, `expectations_budget.md` D.4 and `expectations_cars_food.md` D.5;
- `experiments/analysis/` is `src/` here, `output/` is `outputs/`, and `experiments/slurm/` is `training/experiments/slurm/`; the other files they name, such as `results.csv` or `budget_posthoc.txt`, are in `outputs/` once the notebook has run;
- problem numbers are those of section 1 of these notes;
- "the report" is the report as it was when each document was written. Its sections have kept their numbers and subjects, but not its tables: the Tables 16 and 17 of D.5 are Tables 13 and 14 of `report.ipynb`.
