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

### D.1 Phase 4: CIFAR-10, CIFAR-100 and SVHN (H1–H5 and each rule)

*Committed on 2026-12-02 at 12:49 UTC.*

*Cut, each marked […]: five references to the plan's task numbers, the last column of the table in section 7 (the same task numbers), and three references to working files that are not in this folder.*

**Status:** draft, written on 2026-12-02, before anyone ran the analysis on the new cluster runs or looked at their numbers. Once reviewed, it is committed […], and the commit date is the evidence that these expectations were not fitted to the results. They are not edited afterwards. Results are compared with them […], and anything we got wrong stays here as written.

**What we had seen when writing this:** only the old CIFAR-10 seed-42 run from Phase 1. Its validation images were augmented (Problem 5 […]), so its validation curves are noisier than the new runs' will be. Its *test* predictions are clean and recorded 8 times per epoch, as the new runs' validation predictions are, so we use them as a stand-in for a clean CIFAR-10 validation curve (section 1). Expectations for CIFAR-100 and SVHN rely on reasoning only, so they are less confident.

**Setup the expectations refer to:** ResNet-18, 100 epochs of SGD, learning rate 0.01 halved after epochs 25, 50 and 75, 3 seeds per dataset, rules computed on validation, AURC on test (exact AURC[…]). Epochs are counted from 0. "Start" means the first epoch from which diverse selection may pick checkpoints.

#### How expectations are judged

So the verdicts can't be bent afterwards, these criteria are fixed now:

- **Where a rule starts:** *confirmed* if the start is inside the stated range for all 3 seeds, *partly* for 2 of 3, *refuted* otherwise. A direction ("later on CIFAR-100 than on CIFAR-10") is confirmed if it holds for the mean over seeds and for at least 2 of the 3 seed pairs.
- **"A is better than B":** the mean test AURC over the 3 seeds is lower for A, *and* A is lower in all 3 seeds. A lower mean in only 2 of 3 seeds counts as *partly*. Otherwise we call it a tie.
- **Confidence** (high, medium, low) records how sure we were before the results, so the comparison also shows where our reasoning was weak.

#### 1. Evidence from the old run

**The training dynamics on clean CIFAR-10 data** (old run, test predictions, end of each epoch):

| Epoch | 1 | 3 | 5 | 10 | 15 | 20 | 24 | 26 | 40 | 51 | 60 | 76 | 90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Change rate over 1 epoch | 32% | 22% | 22% | 19% | 14% | 13% | 12% | 8% | 9% | 5% | 5% | 3% | 3% |
| Agreement with the final model | 65% | 75% | 81% | 81% | 87% | 88% | 89% | 92% | 92% | 94% | 95% | 96% | 97% |
| Accuracy | 64% | 74% | 79% | 80% | 84% | 86% | 86% | 88% | 87% | 89% | 89% | 90% | 90% |

Each learning-rate drop (after epochs 25, 50, 75) gives a visible step down in the change rate and a step up in agreement.

**Test AURC of diverse selection against its starting epoch** (old run, k = 3 / 5 / 10 checkpoints):

| Start (epoch) | 0 | 2 | 5 | 8 | 10 | 15 | 20 | 25 | 40 | 50 | 70 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k = 3 | .063 | .049 | **.044** | .045 | .049 | .050 | .052 | .056 | .056 | .066 | .072 | .076 |
| k = 5 | .046 | .040 | **.037** | .038 | .038 | .040 | .040 | .046 | .046 | .059 | .064 | .072 |
| k = 10 | .033 | .032 | **.031** | .031 | .031 | .032 | .032 | .036 | .038 | .050 | .057 | .066 |

Three things stand out:
- the curve is worst at start 0, lowest at starts of about 3–10, and rises slowly until 24;
- it **jumps when the start passes a learning-rate drop** (at 25 and again at 50), and is flat between drops;
- diverse selection takes **the earliest checkpoints after the start, plus the second-to-last checkpoint**. The farthest-first rule begins from the second-to-last checkpoint, and the checkpoints least like it are the earliest ones. Over all starts from epoch 0 to 60 on the old run:
  - the second-to-last checkpoint (epoch 98) was always picked;
  - the first pick was within 2 epochs of the start for 64% of starts at k = 3, and for at least 92% at k = 5 and 10;
  - the other k − 1 picks were always within 25 epochs of the start, and within 15 epochs for 95%, 89% and 49% of starts at k = 3, 5 and 10.

**Why this happens (from Phase 1's ties analysis[…]):**
- SPTD's score counts how often a checkpoint disagrees with the final model.
- Checkpoints from late training agree with the final model on almost every point, so with few of them most test points get the same score, 0, and can't be ranked.
- Checkpoints from the first epoch or two disagree almost everywhere, close to random, so they don't rank points either.
- Useful checkpoints are in between: they disagree with the final model on the hard points but not the easy ones.

#### 2. Main hypotheses

These are the expectations we consider most important; the per-rule ones in section 4 follow from them.

**H1. Where diverse selection starts matters more than which rule chose it** (confidence: high).
- On every dataset, the AURC-vs-start curve […] will have the shape seen above: bad at start 0, a minimum early in the first learning-rate phase (epochs 0–24), and a step up each time the start passes a learning-rate drop.
- A rule's test AURC will be explained by where its start lands on that curve: rules with similar starts will score about the same, whatever they measure.

**H2. The first learning-rate drop marks the end of the useful region, not its start** (confidence: high for CIFAR-10, medium for the others).
- So any rule that starts at or after epoch 25 will do worse than R0 at 10% on CIFAR-10. That includes R6, which was meant as an oracle-like reference.

**H3. Diverse selection ≈ the earliest checkpoints after the start** (confidence: high).
- For every rule that triggers, diverse selection's picks will be the second-to-last checkpoint plus k − 1 checkpoints within 25 epochs after the start.
- Consequence: diverse selection will beat random and evenly spaced picks spread over *all* checkpoints after the same start […], because those put most picks in late training.
- Diverse selection will roughly tie with random picks from a *short window right after the start*. Testing this needs a control the pipeline doesn't have yet: the second-to-last checkpoint plus k − 1 random picks within the first 25 epochs after the start.
- If both hold, diversity's contribution is mainly "pick early checkpoints", in line with Phase 1.

**H4. Rules that use only predictions (R1–R4) can do as well as R5, which uses labels** (confidence: medium).
- All of them follow the same underlying curve (the model settling), and the useful region is wide (about 3–20 epochs on CIFAR-10), so landing in it doesn't need labels.

**H5. No rule will clearly beat R0 at 10% on CIFAR-10** (confidence: medium).
- 10% (epoch 10) is already inside the good region there.
- The case for detection rules is that they adapt to the dataset, so their advantage, if any, should show on CIFAR-100 or SVHN, where a fixed 10% may land in the wrong place.

#### 3. Expectations per dataset

**Final test accuracy:**

| Dataset | Expected range | Confidence | Basis |
|---|---|---|---|
| CIFAR-10 | 88–92% | high | the old run reached 89.75% |
| CIFAR-100 | 55–70% | medium | |
| SVHN | 94–97% | medium | |

**How the training dynamics differ:**
- **CIFAR-100:** the model keeps changing its predictions for longer, and by more. With 100 classes and about a third of points misclassified, wrong predictions keep switching between classes. So the change rate stays above about 10% for most of training, and agreement with the final model stays below about 90% until late (confidence: medium).
- **SVHN:** the model settles faster. It is an easier task and has more mini-batches per epoch (516 vs 352). So the change rate drops below 5% and agreement passes 90% within the first 25 epochs (confidence: medium).
- **Effect on the useful region:** it is earlier on SVHN than on CIFAR-10, and later or wider on CIFAR-100 (confidence: low).

**Expected test AURC of the reference methods** (diverse selection with R0 at 10%, and SR):

| Comparison | CIFAR-10 | CIFAR-100 | SVHN | Confidence |
|---|---|---|---|---|
| SR beats SPTD with k ≤ 10 checkpoints, whatever the rule | yes | yes | yes | high on CIFAR-10 (Phase 1), medium elsewhere |
| SPTD with all checkpoints vs SR | tie (Phase 1: 0.0170 vs 0.0175) | unsure | unsure | low outside CIFAR-10 |
| Gap between SPTD with k ≤ 10 and SR | | | largest of the three | low |

The SVHN gap should be largest because few errors means most points share a score of 0 when only a few checkpoints are used.

#### 4. Expectations per rule

The start ranges for CIFAR-10 come from the clean curves in section 1, with a margin for seeds and for validation being half the size of test (5,000 vs 10,000 images). The ranges for CIFAR-100 and SVHN are reasoned guesses.

##### R0, fixed fraction (0, 5, 10, 20, 30%)

- **Start:** epochs 0, 5, 10, 20, 30 on every dataset, by definition.
- **Performance on CIFAR-10:**
  - 0% is clearly worst, because it uses near-random checkpoints (confidence: high);
  - 5% and 10% are best, 20% slightly worse (confidence: high);
  - 30% is worse than 20%, because the start is past the first drop (H2; confidence: high).
- **Performance across datasets:** the best fraction will differ between datasets. It will be lower on SVHN than on CIFAR-100 (confidence: low).
- **Why it matters:** R0 at 10% is the baseline every other rule must beat. If the best fraction changes across datasets, that is the case for detecting the start instead of fixing it.

##### R1, recent change (m = 2 or 3 epochs; below 5, 10, 15 or 20%)

**Start:**

| Setting | CIFAR-10 | CIFAR-100 | SVHN |
|---|---|---|---|
| below 20% | epochs 4–12 | later than CIFAR-10 | earlier than CIFAR-10 |
| below 15% | epochs 10–20 | later than CIFAR-10, possibly never | earlier than CIFAR-10 |
| below 10% | epochs 24–30, just after the first drop | likely never | earlier than CIFAR-10 |
| below 5% | epochs 50–60 | never | triggers before epoch 25 |

- **The m = 2 vs m = 3 setting:** barely matters; m = 3 starts at most 1–2 epochs later (confidence: high).
- **Failure modes:**
  - an absolute threshold means different things on different datasets: a threshold that fits CIFAR-10 starts too late or never on CIFAR-100, and too early on SVHN;
  - low thresholds start after the first drop, which H2 predicts is too late.
- **Performance on CIFAR-10:**
  - below 15% and 20% about tie with R0 at 10% (confidence: medium);
  - below 10% and 5% are worse than R0 at 10% (confidence: high).
- **Why:** this is the teacher's suggestion in its most direct form. It works when its threshold happens to fall inside the useful region, and that depends on the dataset.

##### R2, relative change (below 50% or 25% of the peak)

- **Start on CIFAR-10:** below 50% at epochs 2–8; below 25% at epochs 14–30 (confidence: medium).
  - The peak is in the first epoch, so 50% of it is reached very early.
  - On the old run's clean test curve: epoch 4 and epoch 17.
  - On its augmented validation curve: epoch 15, and never.
- **Start across datasets:** the start epochs will vary less across datasets than R1's (confidence: low). This is the point of a relative threshold: each run is compared with its own peak.
- **Performance on CIFAR-10:** both settings about tie with R0 at 10% (confidence: medium). Below 25% could slip past epoch 25 for some seeds, which would hurt it.
- **Why:** if R2's starts vary less across datasets than R1's, but its performance is no better, that supports H1: the start's position matters, not how it is computed.

##### R3, knee of the change-rate curve

- **Start on CIFAR-10:** epochs 10–30, the least stable across seeds of all rules; the starts for the 3 seeds may differ by more than 5 epochs (confidence: medium).
  - The curve has several bends: the early fall, and a step at each learning-rate drop. Which bend Kneedle picks depends on small differences between seeds.
  - Old run: epoch 15 on the clean test curve, epoch 27 on the augmented validation curve.
- **Start on CIFAR-100 and SVHN:** inside the first 30 epochs (confidence: low).
- **Performance on CIFAR-10:** ties with R0 at 10% when it picks the early bend, worse when it picks the step at epoch 25. Averaged over seeds, slightly worse than R0 at 10% (confidence: low).
- **Why:** R3 needs no setting, which is attractive, but a curve with several bends makes the knee ambiguous.

##### R4, agreement with the final model (at least 70, 80 or 90%)

**Start:**

| Setting | CIFAR-10 | CIFAR-100 | SVHN |
|---|---|---|---|
| at least 70% | epochs 1–5 | later than CIFAR-10 | earlier than CIFAR-10 |
| at least 80% | epochs 4–10 | later than CIFAR-10 | earlier than CIFAR-10 |
| at least 90% | epochs 20–28, near the first drop | after epoch 50, or very late | within the first 10 epochs |

- **Performance on CIFAR-10:**
  - at least 70% and 80% tie with or beat R0 at 10% (confidence: medium);
  - at least 90% is worse than R0 at 10% (confidence: medium).
- **Failure mode:** agreement levels depend on how often the final model is wrong, so a fixed threshold shifts with the dataset's difficulty, like R1's.
- **Why:** R4 measures the same quantity SPTD's score is built on, disagreement with the final model. Section 1 suggests the useful checkpoints are those agreeing with the final model on roughly 75–90% of points on CIFAR-10. So we expect R4 at 80% to be the most reliable rule on CIFAR-10 (confidence: low).

##### R5, validation accuracy (at least 90, 95 or 98% of its final value)

**Start:**

| Setting | CIFAR-10 | CIFAR-100 | SVHN |
|---|---|---|---|
| at least 90% | epochs 5–12 | later than CIFAR-10 | earlier than CIFAR-10 |
| at least 95% | epochs 14–22 | later than CIFAR-10 | earlier than CIFAR-10 |
| at least 98% | epochs 24–30, near the first drop | | |

- **Performance on CIFAR-10:** at least 90% ties with R0 at 10%; at least 95% ties or is slightly worse; at least 98% is worse (confidence: medium).
- **Why:** R5 is relative to the final value, so it adapts to each dataset's accuracy. It uses labels, though, so it is a comparison point, not a candidate method. If R1–R4 match it, labels aren't needed (H4).

##### R6, the first learning-rate drop (epoch 25)

- **Start:** epoch 25 on every dataset, by definition.
- **Performance:** worse than R0 at 10% on CIFAR-10 for every k (confidence: high, from section 1: at k = 3, start 25 gives 0.056 against 0.044–0.049 for starts 5–10). On CIFAR-100 and SVHN, also worse than R0 at 10% (confidence: medium).
- **Why:** we included R6 as an oracle-like reference, thinking the drop would mark the end of the initial stage. The old run suggests the opposite (H2): the most useful checkpoints come *before* the drop. If this holds, the report says so directly. The schedule still matters, but as the end of the useful region, so an oracle based on it would be "pick checkpoints before the first drop", not "start at the drop".

#### 5. Expectations about the study as a whole

| # | Expectation | Confidence |
|---|---|---|
| S1 | Differences between rules shrink as k grows. On CIFAR-10, the gap between the best and worst start within the first 30 epochs is about 0.02 at k = 3 and under 0.01 at k = 10 (old run: 0.044–0.063 against 0.030–0.037) | high |
| S2 | For a given rule, the setting chosen on validation […] has a test AURC within 10% of that rule's best setting on test, in at least two thirds of (dataset, k) cases. Clean validation should now track test, unlike in Phase 1, where augmented validation chose a 40% start that did worse than random | medium |
| S3 | The starts of the rules that use only predictions (R1–R4) vary across seeds by at most 3 epochs for a given dataset and setting, except R3 | medium |
| S4 | Rules that agree on the start agree on the AURC: for each dataset and k, test AURC is mostly explained by the start epoch alone, with no rule doing clearly better than another rule with a similar start (H1) | high |
| S5 | The best rule overall (lowest mean rank across the 3 datasets) is R4 at 80% or R2 at 50%. R0 at 10% is close behind, and the gap to it is a tie by the criteria above on at least one dataset | low |
| S6 | Diverse selection beats evenly spaced selection over the whole run on every dataset at k = 3, as in Phase 1 | high |

#### 6. What would change the story

- **H1 and H2 fail** (for example, a late start works well on CIFAR-100): the useful region depends on the dataset in a way our CIFAR-10 evidence didn't show. The adaptive rules then matter more than we expect.
- **H3 fails** (diverse selection clearly beats random picks right after the same start): diversity does contribute beyond picking early checkpoints. That would be a stronger result for the method than Phase 1 suggested.
- **Several rules beat R0 at 10% on all datasets:** detecting the start is worth it even where a fixed fraction looked fine.

Each of these is reported as found. The conclusions are limited to this setup: these datasets, ResNet-18, 100 epochs, this learning-rate schedule, 3 seeds.

#### 7. Where each expectation is checked

| Expectations | Pipeline output | […] |
|---|---|---|
| Where each rule starts, across seeds | `rule_starts.csv`, `starts_summary.csv` | […] |
| H1, H2, S1, S4 | AURC-vs-start curve (to be added to the pipeline) | […] |
| Performance per rule, S5, S6 | `results.csv`, `summary.csv` (method `diverse`) | […] |
| S2 | method `diverse, setting chosen on validation` | […] |
| H3 | methods `random after start`, `uniform after start`, the checkpoints column, plus the new "first 25 epochs after the start" control | […] |
| Reference rows (SR, all checkpoints) | `summary.csv` | […] |
| Dataset dynamics (section 3) | `curves.csv` | […] |

### D.2 Phase 5: FashionMNIST and GTSRB (P1–P5)

*Committed on 2026-12-03 at 00:27 UTC.*

*Cut, each marked […]: two references to the document with the verdicts of Phase 4, which is not in this folder.*

**Status:** written on 2026-12-02, while the 6 runs (2 datasets, seeds 42–44) were queued on the cluster. Nobody had seen any of their results. This document is committed before the analysis is run on them, and is not edited afterwards. The verdicts go in a later document[…].

**What we knew when writing this:**
- **All the Phase 4 results** (CIFAR-10, CIFAR-100, SVHN[…]). Unlike `expectations.md`, these expectations are informed by real results on three datasets. So they are also a test of whether the Phase 4 findings carry over to two datasets they weren't drawn from.
- **For FashionMNIST, one smoke test:** 1 epoch on a CPU, which reached 87% test accuracy. Nothing else about either dataset.
- **Facts checked in the code and the data** (below).

**Verdict criteria:** the same as in `expectations.md` (section "How expectations are judged"):
- a start is in range if it is for all 3 seeds;
- A is better (worse) than B if its test AURC is lower (higher) in every seed; otherwise it's a tie.

**Scope:** as before, every expectation is about this setup (ResNet-18, 100 epochs, learning rate 0.01 halved after epochs 25, 50 and 75, 3 seeds), not about the method in general.

#### 1. How these two datasets differ from the first three

| | FashionMNIST | GTSRB | For comparison |
|---|---|---|---|
| Images | 28×28 grayscale, 10 classes of clothing | traffic signs resized to 32×32, 43 classes | CIFAR: 32×32 colour |
| Training / validation / test | 54,000 / 6,000 / 10,000 | 35,288 / 3,921 / 12,630 | CIFAR: 45,000 / 5,000 / 10,000 |
| Checkpoints per epoch, T | 9, T = 900 | 6, T = 600 | CIFAR 8 (800), SVHN 11 (1,100) |
| Data augmentation | none | none | CIFAR: crop + flip; SVHN: crop + rotation |
| Model change | first layer is a 7×7 stride-2 convolution for 1 channel | none | |
| Validation set | a clean random 10% | **leaks** (below) | clean |

**GTSRB's validation set leaks.** GTSRB's training images come in 1,307 *tracks*: about 30 consecutive frames of the same physical sign. The code splits individual images at random, so *every* validation image has near-duplicates from its own track in training (checked: 100% of a simulated split). The test set comes from separate tracks. So on GTSRB:
- validation accuracy will be close to 100% and higher than test accuracy;
- the validation curves the rules use (change rate, agreement, accuracy) will settle earlier than the model's behaviour on new signs;
- diverse selection's distances, computed on validation predictions, will see very few disagreements late in training.

We keep the split as the code makes it: changing it now would mean retraining, and the leak is itself a test of how the rules behave when validation is unrepresentative. It is stated in the report as a property of these runs.

**No augmentation.** The model can fit its training set almost perfectly within the first learning-rate phase. After that, its predictions should change little, including at the learning-rate drops.

**Source of GTSRB:** the original server was down, so the images come from a Zenodo copy, converted losslessly (`experiments/slurm/gtsrb_from_zenodo.py`). Its counts and labels match the original release as far as we could check.

#### 2. Main expectations

The Phase 4 findings, restated as predictions for these two datasets:

**P1. Both datasets behave like SVHN, not like CIFAR-100** (confidence: medium).
- Both are easy for this model (test accuracy above 90%), with no augmentation to keep predictions moving. So the training curves settle early.
- Consequence: no rule that uses only predictions starts after epoch 25 on either dataset. The CIFAR-100 failure (rules waiting for a model that keeps changing) does not occur.

**P2. On GTSRB, the risk is the opposite: starting too early** (confidence: medium).
- The leaky validation set settles within the first few epochs. So several rules will start at epoch 0–2, where Phase 4 found diverse selection picks near-random checkpoints.
- Those rules (expected: R4 ≥ 70% and ≥ 80%, R5 ≥ 90%) will be worse than R0 at 10% at k = 3 in all seeds.
- Together with CIFAR-100, this would show the rules failing in both directions, depending on how fast the curve they measure settles.

**P3. The useful region is still early in the first learning-rate phase** (H1's shape, H2) (confidence: medium).
- On both datasets, the AURC-vs-start curve is lowest for a start between epochs 1 and 15, and worse at start 0.
- Starting at epoch 25 (R6) is worse than R0 at 10% at every k on both datasets. Confidence is only medium: without augmentation, the drop at epoch 25 may change the model too little to matter, and then R6 would tie.

**P4. Diverse selection beats random picks from the same 25-epoch window, except for very early starts** (the Phase 4 refutation of H3, replicated) (confidence: medium).
- For rules starting after epoch 5: diverse is better in all seeds for most rules, as in Phase 4.
- For rules starting at epochs 0–5: it ties or loses, as in Phase 4.
- Because more rules start at 0–5 here (P1, P2), diverse will beat the window control for fewer rules than in Phase 4, especially on GTSRB.

**P5. SPTD with all checkpoints is at least as good as SR** (Phase 4: a tie on CIFAR-10, better on CIFAR-100 and SVHN) (confidence: low). Tie or better in every seed, on both datasets.

#### 3. Expectations per dataset

| | FashionMNIST | GTSRB | Confidence |
|---|---|---|---|
| Test accuracy | 92–95% | 94–98.5% | medium |
| Validation accuracy | within 1 point of test | ≥ 99.5%, above test by at least 1 point in every seed | medium; high for GTSRB's gap |
| Agreement with the final model ≥ 90% (validation) | by epoch 5 | by epoch 3 | medium |
| Change rate below 5% (1-epoch change, validation) | between epochs 4 and 30 | by epoch 8 | low (FashionMNIST), medium (GTSRB) |
| Best start (AURC-vs-start minimum, per seed) | epochs 1–12 | epochs 1–8 | low |
| SR beats SPTD with k ≤ 10 (best diverse k = 10 vs SR) | yes | yes | high (held on all 3 Phase 4 datasets) |

**FashionMNIST errors** concentrate on a few similar classes (shirt, T-shirt, pullover, coat). Those points may keep switching between those classes, which is CIFAR-100's mechanism on a smaller scale. That is why its change-rate threshold crossing below 5% is the least certain value here.

#### 4. Where each rule starts (validation curves)

The earliest possible start differs by rule: R1 needs m epochs of history and R2 a 3-epoch mean, so on SVHN they started at epochs 2–3 at the earliest. "Earliest" below means that.

| Rule | FashionMNIST | GTSRB | Confidence |
|---|---|---|---|
| R0 0, 5, 10, 20, 30% | 0, 5, 10, 20, 30 | 0, 5, 10, 20, 30 | by definition |
| R1 < 20%, < 15% | earliest (2 for m = 2, 3 for m = 3) | earliest | medium |
| R1 < 10% | 2–6 | earliest, or 1 later | medium |
| R1 < 5% | 4–30 | 2–8 | low / medium |
| R1: m = 3 starts at most 2 epochs after m = 2 | yes | yes | medium |
| R2 < 50% of peak | 3–5 | 3–5 | medium |
| R2 < 25% of peak | 3–12 | 3–6 | low |
| R3 knee | 3–15 | 3–10 | low |
| R4 ≥ 70%, ≥ 80% | 0–1 | 0 | medium |
| R4 ≥ 90% | 0–5 | 0–3 | medium |
| R5 ≥ 90% of final | 0–1 | 0 | medium |
| R5 ≥ 95% of final | 0–3 | 0–1 | medium |
| R5 ≥ 98% of final | 2–12 | 1–5 | low |
| R6 | 25 | 25 | by definition |

**Spread across seeds** (S3 in `expectations.md`): at most 3 epochs for R1, R2 and R4 on both datasets (medium). Fast-settling curves cross their thresholds steeply, so seeds should agree; on CIFAR-100 the spread came from a flat curve.

#### 5. How well each rule does (test AURC, diverse selection, against R0 at 10%)

| Rule | Expectation | Confidence |
|---|---|---|
| R0 0% | worst R0 setting on both datasets, at every k | high |
| R0 30% and R6 | worse than R0 10% at k = 3, on both datasets | medium |
| Rules starting at epoch 0 (expected: R4 ≥ 70%, ≥ 80%, R5 ≥ 90%; R4 ≥ 90% on GTSRB) | worse than R0 10% at k = 3 in all seeds | medium |
| Rules starting at epochs 2–12 (most of R1, R2, R3) | tie with R0 10%; a few better in all seeds at k = 3, with a gain under 10% of R0 10%'s AURC, as on SVHN | low |
| Any rule better than R0 10% in all seeds at every k = 3, 5, 10 | none, on either dataset | medium |
| Best rule by mean rank over the two datasets and k | a rule starting at epochs 2–8 on both datasets (for example R1 m = 2 < 15% or R2 < 50%); R0 10% within the top third | low |

#### 6. The study as a whole

| # | Expectation | Confidence |
|---|---|---|
| Q1 | S6 replicated: diverse selection beats evenly spaced picks over the whole run at k = 3 in every seed, on both datasets | high |
| Q2 | S2 replicated: the setting chosen on validation is within 10% of the rule's best setting on test in at least two thirds of cases, on both datasets. On GTSRB this is weak evidence: if a rule's settings all start within a few epochs of each other, any choice is close to the best | medium |
| Q3 | The best–worst gap over starts 0–30 shrinks as k grows, on both datasets (S1's direction) | medium |
| Q4 | Diverse beats the window control for fewer rules than in Phase 4 (P4): at k = 3, for at most half of the rules on GTSRB | low |

#### 7. What would change the story

- **A rule using only predictions starts after epoch 25 on FashionMNIST** (P1 fails): the CIFAR-100 problem is not about difficulty alone. Class confusions that persist through training are enough, even on an easy dataset.
- **Rules starting at epoch 0 on GTSRB do as well as R0 10%** (P2 fails): starting too early costs less than Phase 4 suggested, at least when the model learns fast.
- **R6 ties with R0 10%** (P3's second half fails): the learning-rate drop matters only when the model is still changing at epoch 25. That would refine H2: the drop marks the end of the useful region only in runs that haven't settled by then.
- **Diverse ties with the window control after epoch 5** (P4 fails): Phase 4's diversity result does not carry over, and it is reported as dataset-dependent.

#### 8. Where each expectation is checked

The same pipeline and the same script as Phase 4: `run_pipeline.py`, then `check_expectations.py`, with the two new datasets added.

| Expectations | Output |
|---|---|
| Section 3 (accuracy, curves) | `curves.csv`; validation accuracy from `accuracy_curve` on the last checkpoint |
| Section 4 (starts) | `rule_starts.csv`, `starts_summary.csv` |
| P3, Q3, best start | `start_curve.csv` |
| Section 5, P2 | `results.csv` (method `diverse`) |
| P4, Q4 | the window control and the checkpoints column in `results.csv` |
| P5, SR row | `summary.csv` |
| Q2 | method `diverse, setting chosen on validation` |

### D.3 Phase 5: predictions M1–M6, from the analysis of Phase 4

*Committed on 2026-12-03 at 21:19 UTC.*

*Cut, each marked […]: a reference to the plan's task numbers, and one to a section of the same document that is not shown here.*

#### 8. Predictions for the Phase 5 runs, from this analysis

Written on 2026-12-03, before the FashionMNIST and GTSRB results were seen. They add to `expectations_phase5.md`, with the same verdict criteria, and are checked from the tables `deep_analysis.py` writes once the runs are copied back.

| # | Prediction, for each of FashionMNIST and GTSRB | Confidence |
|---|---|---|
| M1 | The one-epoch staircase appears: in every seed, SPTD on one epoch's checkpoints has a higher test AURC over the last 15 epochs of phase 2 than over the last 15 of phase 1 | low: without augmentation the model may settle before the first drop, leaving little to lose at it |
| M2 | J's onset on test is at epoch 3 or earlier in every seed | medium |
| M3 | Diverse selection's test AURC follows its picks' J: Spearman correlation across starts 0–60 of −0.8 or lower, in every seed and k | medium |
| M4 | The phase-1 level of each rule's quantity tells whether R1, R2, R4 or R5 starts in phase 1 in at least 90% of run × setting cases | high |
| M5 | At k = 3, under 10% of diverse selection's picks fall in a later phase than the start, and fewer than for the 25-epoch window control | medium |
| M6 | No rule is better than R0 10% beyond test noise in every seed, at any k | medium |

**A caveat on P2** (`expectations_phase5.md`).
- **What P2 expects:** the rules that start at epochs 0–2 on GTSRB lose to R0 10% at k = 3, because there "diverse selection picks near-random checkpoints". That reading came from […].
- **What this analysis shows:** the reading holds only for R0 0%, which starts at the first checkpoint. On SVHN, R4 ≥ 70% and ≥ 80% start half-way through epoch 0 and tie with R0 10% at k = 3 and 5, because their picks' J is already near its maximum […]. So whether P2 holds depends on how fast J rises on GTSRB, not on the start epoch alone.
- **What we do:** P2 stays as written and is checked as written.

### D.4 Phase 7: the budget sweep (B1–B7)

*Committed on 2026-12-04 at 11:45 UTC.*

*Cut, each marked […]: one sentence on a dataset that the report leaves out, references to the plan's task numbers, and references to working files that are not in this folder.*

*Written on 2026-12-04, before any subset of more than 10 checkpoints was scored on these runs (only SPTD with all of them was); the sweep's script doesn't exist yet. Once committed, this document is not edited: the verdicts go in […].*

**The question.** This is the project's starting question. Can SPTD with a few checkpoints chosen for diversity get results close to SPTD with all of them? At test time it would then need k + 1 forward passes per input instead of T (600–1,100 here), and k + 1 stored models instead of T. So far the study compared k = 3, 5 and 10 only.

**What counts as a few.** The goal is very few checkpoints: 20 or fewer, and 50 at most, which is 2–8% of T here. The grid goes on to 400 only to show where the curves meet all checkpoints. A selection that gets close to all checkpoints only at 100–400 checkpoints, between a tenth and two thirds of the run, does not answer the question with a yes.

**What selection still costs.** Choosing the checkpoints needs every checkpoint's validation predictions, recorded during training, and so do rules R1–R5. The saving comes after training.

#### 1. Design, fixed before the results

- **Runs:** the 15 runs of Phases 4 and 5 (CIFAR-10, CIFAR-100, SVHN, FashionMNIST and GTSRB; seeds 42–44). […]
- **Budgets:** k = 3, 5, 10, 15, 20, 30 and 50, the budgets the question is about; then 100, 200 and 400, only to see where the curves meet all checkpoints.
- **Main result:** the ratio to all checkpoints at k ≤ 50, per dataset and selection. k\* (below) comes second.
- **Selections**, all scored on test with SPTD's weights (κ = 3), as in the rest of the study:
  1. **diverse after R0 10%:** farthest-first from checkpoint T − 2, among the checkpoints from 10% of training on (the study's reference start);
  2. **diverse after R4 ≥ 70%:** the same, from the first checkpoint whose predictions agree with the final model's on 70% of validation points. With R4 ≥ 80%, it is the label-free rule that held up best on the five datasets (report section 8.8, an exploratory finding). It starts in epoch 0 on SVHN, FashionMNIST and GTSRB, at epoch 2.4–2.6 on CIFAR-10 and at epoch 25 on CIFAR-100;
  3. **evenly spaced over the run:** k checkpoints evenly spaced from 0 to T − 2. This is the usual way to subsample, and the only one the released code supports;
  4. **evenly spaced after R0 10%:** k checkpoints evenly spaced from the 10% start to T − 2. Same start as selection 1, without diversity.
- **References:** SPTD with all checkpoints; SPTD with all checkpoints from the 10% start on (what that start keeps at full budget); Softmax Response (SR, one forward pass).
- **Farthest-first is nested.** It adds one checkpoint at a time, so its picks for k = 10 are the first 10 of its picks for k = 400. Ties go to the earliest candidate. On GTSRB, ties at distance 0 will be common, because its validation set leaks: after epoch 10, each epoch's disagreement vector differs from T − 2's on 0.13% of validation points at most. There farthest-first soon runs out of distinct candidates and takes the rest in order. If k is at least the number of candidates, the selection is all of them (539 after the 10% start on GTSRB).
- **Metric:** exact test AURC, reported as a ratio to SPTD with all checkpoints (1.00 = as good as all checkpoints). Mean over the 3 seeds, unless a criterion says "in every seed".
- **Close to all checkpoints:** test AURC within 10% of SPTD with all checkpoints, in every seed. **k\*** is the smallest budget of the grid where a selection gets there; "not reached" if none does.
- **Comparisons,** as in `expectations.md`: A is better (worse) than B if its test AURC is lower (higher) in every seed; otherwise they tie. **Beyond noise** adds that the 95% paired bootstrap interval of the difference (1,000 resamples) excludes 0 in every seed.
- **Diagnostics, with no prediction attached:** for each selection and k, the share of test points with score 0 and their error rate, the number of distinct scores, and where the picks fall (share in each learning-rate phase). For B7, the share of GTSRB's test errors that at least one checkpoint after the 10% start flags.

#### 2. What we know before the sweep

**k ≤ 10 on these runs.** Test AURC divided by that of SPTD with all checkpoints, mean of 3 seeds (from `output/results.csv`):

| Selection | k | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|---|
| Diverse after R0 10% | 3 | 2.59 | 1.43 | 2.92 | 3.42 | 8.24 |
|  | 5 | 2.08 | 1.25 | 2.29 | 2.76 | 7.98 |
|  | 10 | 1.66 | 1.12 | 1.82 | 2.04 | 7.67 |
| Diverse after R4 ≥ 70% | 3 | 2.69 | 1.63 | 2.79 | 3.03 | 3.37 |
|  | 5 | 2.28 | 1.45 | 2.34 | 2.44 | 2.31 |
|  | 10 | 1.94 | 1.29 | 1.87 | 1.88 | 1.46 |
| Evenly spaced over the run | 3 | 3.96 | 2.04 | 4.85 | 5.83 | 8.83 |
|  | 5 | 2.79 | 1.57 | 3.30 | 4.69 | 8.48 |
|  | 10 | 2.03 | 1.29 | 2.37 | 3.44 | 7.92 |
| Evenly spaced after R0 10% | 3 | 3.01 | 1.57 | 3.31 | 4.25 | 8.24 |
|  | 5 | 2.53 | 1.42 | 2.75 | 4.06 | 8.10 |
|  | 10 | 1.96 | 1.25 | 2.21 | 3.42 | 7.78 |
| SR (one forward pass) | — | 1.01 | 1.01 | 1.51 | 1.10 | 0.62 |
| T, all checkpoints | — | 800 | 800 | 1,100 | 900 | 600 |

**How fast the gap closed.** From k = 5 to k = 10, the excess over all checkpoints (ratio − 1) shrank by these factors:

| Selection | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|
| Diverse after R0 10% | 0.61 | 0.48 | 0.64 | 0.59 | 0.95 |
| Diverse after R4 ≥ 70% | 0.73 | 0.65 | 0.65 | 0.61 | 0.35 |
| Evenly spaced over the run | 0.58 | 0.51 | 0.60 | 0.66 | 0.93 |
| Evenly spaced after R0 10% | 0.63 | 0.60 | 0.69 | 0.79 | 0.95 |

**Diversity at the same start.** At k ≤ 10, diverse after R0 10% is better than evenly spaced after R0 10% in every seed on the four datasets other than GTSRB, by 9–40%. On FashionMNIST its advantage grew with k: 20%, 32% and 40% at k = 3, 5 and 10. On GTSRB the two are within 1% of each other.

**Phase 1, the only evidence above k = 10.** On the old seed-42 CIFAR-10 run of Phase 1, evenly spaced checkpoints over the run scored 2.16 times all checkpoints at k = 10, 1.79 at 20, 1.27 at 50, 1.21 at 100, 1.08 at 200 and 1.03 at 400 […]. They needed about 200 of the 800 checkpoints to come within 10%.

**The paper** reports "favorable coverage/error trade-offs between 25 and 50 checkpoints" and that "even sub-sampling 10 intermediate models is sufficient for SOTA selective classification" (Sec. 4.1, Fig. 6). It varies how often checkpoints are taken, so its checkpoints are evenly spaced, like selection 3.

**What SPTD with all checkpoints rests on, on GTSRB.** With κ = 3, the second half of training holds 94% of SPTD's weight, and the first 10% of checkpoints 0.01%. On GTSRB, single checkpoints separate errors best in epochs 0–4 (test J of 18–38%, against a median of 5–7% per seed after epoch 10), and those epochs hold 0.0006% of the weight. Yet SPTD with all checkpoints has a test AURC of 4.1 (×1000), while 10 diverse picks after epoch 10 score 31.6, not far from a random ranking (whose AURC is about the test error, 37–43). Two explanations fit:
- the many late checkpoints, each weak, rank well together;
- the first epochs do most of the ranking. AURC depends only on the order of the scores, so even a weight of 0.0006% orders the points that no late checkpoint flags. With equal weights on epochs 0–4 alone, SPTD scores 4.2–5.3 (report section 8.7), close to the 3.7–4.4 of all checkpoints.

The sweep tells them apart (B7).

**Ties.** k checkpoints give at most 2^k distinct scores. At k = 3, diverse selection after R0 10% leaves 72, 45, 93, 89 and 99% of test points at score 0 (CIFAR-10, CIFAR-100, SVHN, FashionMNIST, GTSRB), against 5.6, 0.0, 7.7, 55.1 and 24.1% for all checkpoints.

#### 3. Expectations

**B1. More checkpoints help.**
- For every selection on every dataset, the ratio to all checkpoints is lower at k = 400 than at k = 10 (high; medium for the two selections after the 10% start on GTSRB).
- It is also lower at each budget of the grid than at the one before (medium).

**B2. How many it takes** (confidence: medium where marked, low elsewhere).
If the pace from k = 5 to 10 holds, k\* (within 10% of all checkpoints in every seed) is:

| Dataset | Diverse after R0 10% | Diverse after R4 ≥ 70% | Evenly spaced over the run |
|---|---|---|---|
| CIFAR-10 | 100–200 | not reached | 200 |
| CIFAR-100 | 15–20 (medium) | 50–100 | 30–50 |
| SVHN | 200–400 | 400 | 400 |
| FashionMNIST | 200–400 | 200–400 | not reached |
| GTSRB | above 50 (medium) | 20–50 (medium) | no prediction |

GTSRB is the one place where the pace can't be extrapolated. After epoch 10 its curves barely moved at k ≤ 10, and whether they bend later depends on what SPTD with all checkpoints rests on there (B7). Hence no prediction for evenly spaced picks over the run, and only "above 50" after the 10% start.

**Our answer to the starting question, before the sweep:** mostly no. With 20 or fewer, diverse checkpoints get within 10% of all of them only on CIFAR-100; with up to 50, also on GTSRB from the R4 ≥ 70% start. On CIFAR-10, SVHN and FashionMNIST it takes 100–400, about as many as evenly spaced picks.

**B3. Diverse selection beats the usual subsampling, by less as k grows** (confidence: medium).
- Diverse after R0 10% is better than evenly spaced picks over the run in every seed at every k up to 50, on CIFAR-10, CIFAR-100, SVHN and FashionMNIST. It was at k = 3, 5 and 10, by 13–41% at k = 10.
- Its advantage shrinks as k grows on CIFAR-10, CIFAR-100 and SVHN, as it did from k = 3 to 10. By k = 200 the two are within 5% of each other there (low).
- Where both reach k\*, diverse selection needs no more checkpoints than evenly spaced picks.
- GTSRB is left out: see B7.

**B4. Diversity matters at the same start** (confidence: medium).
Diverse after R0 10% is better than evenly spaced after R0 10% in every seed at every k up to 50, on the four datasets other than GTSRB. On GTSRB, no prediction: there farthest-first soon runs out of distinct candidates (section 1).

**B5. The start matters less as k grows, except on GTSRB** (confidence: high on GTSRB up to k = 50, medium otherwise).
- On GTSRB, diverse after R4 ≥ 70% is better than diverse after R0 10% in every seed at every k up to 50 (high), and at 100–400 (medium).
- On the other four datasets, the gap between the two starts is smaller at k = 400 than at k = 10. At k = 10, R4 ≥ 70% was 17% worse on CIFAR-10, 16% worse on CIFAR-100, 3% worse on SVHN and 8% better on FashionMNIST. In between, no prediction: on CIFAR-10 the gap grew from 4% at k = 3 to 17% at k = 10.

**B6. SR is hard to beat** (confidence as marked). SR's test AURC per seed, as a ratio to all checkpoints, is given in brackets.
- On GTSRB (0.59–0.64), no selection beats SR in every seed at any k (high).
- On CIFAR-10 (0.99–1.04), no selection beats SR in every seed at any k (medium). To do it, a selection would have to beat all checkpoints in one seed.
- On CIFAR-100 (1.003–1.011), no selection beats SR in every seed at k ≤ 50 (medium). Above 50, no prediction: a selection only has to come within 0.3% of all checkpoints in every seed.
- On SVHN (1.47–1.55), diverse after R0 10% beats SR in every seed at k = 50 and above (medium); at k = 20 it is about level with SR. It was at 1.82 at k = 10.
- On FashionMNIST (1.07–1.14), no selection beats SR in every seed at k ≤ 100 (medium); diverse after R0 10% does at k = 400 (low).

**B7. Skipping the first 10% costs little at full budget, except on GTSRB** (confidence: low).
- SPTD with all checkpoints from the 10% start on is within 5% of SPTD with all checkpoints on CIFAR-10, CIFAR-100, SVHN and FashionMNIST. The cut checkpoints hold 0.01% of the weight, so they only order points that the later checkpoints score alike.
- On GTSRB it is more than 10% worse, because the first epochs, not the late checkpoints together, do most of the ranking (section 2). If so, two things follow:
  - diverse selection after R0 10% doesn't get within 10% of all checkpoints at any k;
  - evenly spaced picks over the run improve sharply once they include checkpoints from epochs 1–5, which first happens at k = 20 (one, in epoch 5) and k = 50 (two, in epochs 2 and 4). At k = 50 their ratio is less than half of their 7.92 at k = 10.

#### 4. What would change the story

- **If diverse selection gets within 10% of all checkpoints with 20 or fewer on most datasets (50 at most),** the answer to the starting question is yes, and it becomes the report's headline. We expect this only on CIFAR-100, and on GTSRB from the R4 ≥ 70% start with up to 50 (B2).
- **If it takes 100–400, about as many as evenly spaced picks,** diversity pays off only at small budgets, where no selection gets close to all checkpoints. Then the answer is no: a few checkpoints don't replace all of them, and SR is the cheap alternative except on SVHN.
- **If evenly spaced picks overtake diverse selection at large k,** farthest-first's preference for early checkpoints (the farthest from T − 2) works against SPTD's weights, which favour late ones.
- **If the start stops mattering at large k, GTSRB included,** detecting the initial stage matters only for small budgets.
- **If B7 holds on GTSRB,** SPTD's ranking there comes from the first epochs, whose weight is almost zero. A selection must then keep them, as R4 ≥ 70% does, and choosing checkpoints for their weight would be the wrong idea.

#### 5. Where each expectation is checked

- `experiments/analysis/budget_sweep.py`, written after this document is committed […]. It writes `output/budget_sweep.csv` (one row per run, selection and k), `output/budget_sweep.txt` (the numbers behind B1–B7) and `output/figures/budget_curve.png` (test AURC over that of all checkpoints against k, log scale, with SR as a reference line).
- Verdicts: […].

### D.5 Task 5.3: Food-101 (N1–N8)

*Committed on 2026-12-05 at 02:25 UTC.*

*Cut, each marked […]: the parts on a second dataset of this round, which the report leaves out because its runs didn't train, and two references to the document with the verdicts, which is not in this folder.*

*Written on 2026-12-04, before the six runs are trained. Once committed, this document is not edited: the verdicts go in […]. […] Food-101 hasn't been downloaded yet.*

**Why two more datasets.** Several of the study's findings were made after seeing the first five datasets: the floor a start sets, the role of the first checkpoints (report sections 8.1 and 8.4), and which rules hold up (section 8.8). Only data we haven't seen can test them. […] They also differ from the five in what those findings say matters: more classes, and a final model that will be wrong on more points.

**The question is the same:** can a few diverse checkpoints get SPTD within 10% of all of them? On the five datasets, they did only on CIFAR-100 (15 of 800). "A few" is 20 or fewer, 50 at most […].

#### 1. Design, fixed before the results

**Runs.** […] Food-101, seeds 42–44, 100 epochs each, trained like the other 15 runs: SGD with learning rate 0.01, halved after epochs 25, 50 and 75; momentum 0.9; weight decay 10⁻⁴; batch size 128; validation and test predictions every 50 mini-batches. The paper trains for 200 epochs on Food-101 […] with the same schedule, so our runs are the first 100 epochs of its runs.

**What differs from the five datasets.** The released code uses another model and stronger augmentation for these two. If a finding fails on them, we won't be able to tell whether the data or the model is the cause.

| | The five datasets (Phases 4–5) | Food-101 | […] |
|---|---|---|---|
| Images (classes) | 28–32 pixels (10–100) | dishes (101) | […] |
| Train / validation / test | 35,288–65,931 / 3,921–7,326 / 10,000–26,032 | 68,175 / 7,575 / 25,250 | […] |
| Training images per class | 450–6,600 | 675 | […] |
| Checkpoints per epoch (T) | 6–11 (600–1,100) | 11 (1,100) | […] |
| SGD steps in 100 epochs | 27,600–51,600 | 53,300 | […] |
| Model | the code's ResNet-18 for small images | torchvision's ResNet-18 for 224×224 images, untrained | […] |
| Augmentation | crop and flip, crop and rotation, or none | random resized crop to 224×224, flip, rotation, and, each with probability 0.5, sharpness, greyscale, perspective and posterize | […] |
| Labels | clean | training labels noisy by design; test labels cleaned | […] |
| Paper's accuracy at full coverage | — | 81.1% (200 epochs) | […] |

**Other changes.**
- […]
- The data is loaded with 8 workers instead of 4. That makes loading faster, and changes which random augmentation each image gets, as a different seed would.

**Budgets.**
- Food-101: k = 3, 5, 10, 15, 20, 30, 50, 100, 200 and 400, as on the five datasets.
- […]
- "A few" stays 20 or fewer, the same cost at test time as on the five datasets. […]

**Selections, references and rules.**
- The four selections of the budget sweep: diverse after R0 10%, diverse after R4 ≥ 70%, evenly spaced over the run, evenly spaced after R0 10% (`expectations_budget.md`, section 1).
- Two new ones, fixed in section 2: the two diverse selections with the anchors.
- References: SPTD with all checkpoints, SPTD with all checkpoints from the 10% start on, and SR.
- The rules of Phases 4–5 (R0–R6, every setting), each followed by diverse selection at k = 3, 5 and 10, and the AURC-vs-start curve over whole-epoch starts 0–60. New: the same curve at k = 10 and 20, with and without the anchors.

**Criteria, unchanged** (report section 5).
- Test AURC is reported as a ratio to SPTD with all checkpoints in the same run.
- A is better (worse) than B if its test AURC is lower (higher) in every seed. Beyond noise adds that the 95% paired bootstrap interval of the difference (1,000 resamples) excludes 0 in every seed.
- A selection is close to all checkpoints if its test AURC is within 10% of theirs in every seed. k\* is the smallest budget where it gets there.

**Order of work.**
1. Commit this document.
2. Train the six runs, and copy their predictions back only after step 1 (`experiments/slurm/README.md`).
3. Add the two datasets to the analysis scripts (section 6). These changes don't depend on the results.
4. Run the scripts and write the verdicts.

#### 2. The anchored selection: keeping the first checkpoints whatever the start

**Where the idea comes from (post hoc, on the 15 runs).**
- A start sets a floor: SPTD with all the checkpoints after it can't do better (report section 8.1).
- The floor tracks the final model's test errors that no checkpoint after the start flags. Those checkpoints give them score 0, so only the cut checkpoints can order them (`budget_posthoc.txt`, check 6). After the 10% start, they are 0.5% of the errors on CIFAR-100 (floor 1.01), 1.9% on CIFAR-10 (1.03), 7–8% on SVHN and FashionMNIST (1.18–1.19), and 65% on GTSRB (6.5).
- On GTSRB, adding checkpoint 1 back to diverse selection after R4 ≥ 70% removed most of its gap (report Table 16). Section 8.4 ends with the idea tested here: keep the first checkpoints whatever the start.

**How the version tested here was chosen, also post hoc.** After those checks, we tried four versions at k = 20 on the 15 runs. Each adds checkpoints from early in training:
- checkpoint 1;
- the first checkpoint whose validation predictions agree with the final model's on 50% of points;
- the first ones at 30% and 70%;
- the first ones at 25%, 50% and 75%.

The last did best where the start loses information. GTSRB after R0 10% went from 7.44 to 2.67 (4.96 with checkpoint 1), SVHN after R0 10% from 1.59 to 1.30, and CIFAR-100 after R4 ≥ 70% from 1.20 to 1.10. Its results on the 15 runs are how it was chosen, not evidence for it. The six new runs are its first test.

**Definition** (`anchors` and `select_anchored` in `experiments/analysis/sptd_analysis/selection.py`, tested in `test_sptd_analysis.py`).
1. **The anchors:** for each level 25%, 50% and 75%, the first checkpoint from checkpoint 1 on whose validation predictions agree with the final model's on at least that share of validation points. A checkpoint that is the first for two levels counts once. Like R4, this uses no labels.
2. **The selection with budget k:** the anchors, then diverse picks after the start, by farthest-first from T − 2 as in diverse selection, until there are k distinct checkpoints. A diverse pick that is already an anchor doesn't count, and the next one is taken. So the anchors replace diverse picks; they don't add to the budget.
3. **It keeps at least two diverse picks:** it isn't defined for k below the number of anchors plus 2. With three anchors, it starts at k = 5.
4. **It is applied** after both starts (diverse after R0 10% + anchors, diverse after R4 ≥ 70% + anchors) and along the start curve.

**What it did on the 15 runs** (post hoc; `budget_posthoc.txt`, checks 5–7). Ratio to all checkpoints at k = 20, means over seeds, without → with the anchors. The floor of each start is in brackets. The last column is the worst start of the curve over epochs 0–60.

| Dataset | After R0 10% | After R4 ≥ 70% | Worst start, epochs 0–60 |
|---|---|---|---|
| CIFAR-10 | 1.42 → 1.38 (1.03) | 1.72 → 1.73 (1.01) | 2.40 → 1.94 |
| CIFAR-100 | 1.05 → 1.05 (1.01) | 1.20 → 1.10 (1.07) | 1.66 → 1.22 |
| SVHN | 1.59 → 1.30 (1.19) | 1.54 → 1.50 (1.04) | 2.53 → 1.58 |
| FashionMNIST | 1.59 → 1.39 (1.18) | 1.42 → 1.42 (1.00) | 5.55 → 3.51 |
| GTSRB | 7.44 → 2.67 (6.53) | 1.17 → 1.08 (1.11) | 7.98 → 2.84 |

- **It helped where the start loses information, and changed little elsewhere.** We looked at each run and start at k = 20 and 50. The anchors were at least 5% better where the floor is above 1.05, and within 5% where it isn't, in 56 of 60 cases. The 4 exceptions are two runs with floors just above 1.05 (1.051 and 1.068).
- **With few picks, it costs.** The anchors take the place of diverse picks. At k = 5, the anchored selection is up to 8% worse than the plain one (CIFAR-10 after R0 10%, mean over seeds), and up to 20% in one seed.
- **It made the start matter less.** Along the start curve at k = 10 and 20, the worst start's ratio fell by 19–65%, and the best start's never rose.

#### 3. What we know before the runs

The numbers the expectations extrapolate from, on the five datasets (means over seeds, or ranges over seeds):

| | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|
| Test accuracy | 89.3–89.6% | 62.4–62.6% | 95.8–96.0% | 91.7–92.2% | 95.7–96.3% |
| k\*, diverse after R0 10% | 200 | **15** | not reached | not reached | not reached |
| Diverse after R0 10%, ratio at k = 10 / 20 | 1.66 / 1.42 | 1.12 / 1.05 | 1.82 / 1.59 | 2.04 / 1.59 | 7.67 / 7.44 |
| Test errors flagged by those 10 checkpoints | 90.6% | 95.7% | 82.9% | 78.1% | 22.6% |
| Floor of the 10% start | 1.03 | 1.01 | 1.19 | 1.18 | 6.53 |
| Test errors flagged by all checkpoints after the 10% start | 98.1% | 99.5% | 91.8% | 93.0% | 35.0% |
| R4 ≥ 70% starts at epoch | 2.4–2.6 | 25.1 | 0.5 | 0.1 | 0.3 |
| Floor of R4 ≥ 70% | 1.01 | 1.07 | 1.04 | 1.00 | 1.11 |
| SR, ratio to all checkpoints | 0.99–1.04 | 1.00–1.01 | 1.47–1.55 | 1.07–1.14 | 0.59–0.64 |

- **A few checkpoints were enough only where the final model is wrong on many points.**
  - CIFAR-100 is the only dataset with k\* ≤ 20, and the one with the lowest accuracy (62%).
  - Its errors keep switching between wrong classes (report section 8.5). So 10 diverse checkpoints already flag 96% of them, and few points are left tied at score 0.
  - In these five datasets, accuracy and the number of classes go together, so we can't tell which one matters.
- **The floor is about 1 where almost every error is still flagged after the start.**
- **The label-free rules start when the validation predictions settle** (report section 8.5). On CIFAR-100 that happens only after the first learning-rate drop, past the checkpoints that separate errors best (section 8.6).
- **SR,** with one forward pass, is about as good as SPTD with all checkpoints on CIFAR-10 and CIFAR-100.

#### 4. Expectations

**N1. Both end less accurate than in the paper** (confidence: high; the ranges, as marked).
- Both end below the paper's accuracy at full coverage (Food-101 81.1% after 200 epochs[…]). Our runs stop at epoch 100 of the same schedule and train on 90% of the training images.
- Food-101 ends at 65–80% test accuracy (medium)[…]. Both would be below the four datasets where a few checkpoints weren't enough (89–96%).

**N2. The 10% start loses nothing on either dataset** (confidence: […] medium on Food-101).
- SPTD with all checkpoints from epoch 10 on is within 5% of SPTD with all checkpoints, in every seed.
- Why: both learn more slowly than CIFAR-100, with more classes and heavier augmentation[…]. So after epoch 10 the checkpoints still flag at least 98% of the final model's test errors, as they flag 99.5% on CIFAR-100.

**N3. A few diverse checkpoints get within 10% of all of them** (the starting question; confidence: medium on Food-101[…]).
- Diverse after R0 10% reaches k\* ≤ 20 on both: within 10% of all checkpoints in every seed, with 20 checkpoints or fewer.
- The mechanism: at k = 10, its checkpoints flag at least 95% of the final model's test errors on both, as on CIFAR-100 (95.7%).
- Evenly spaced picks over the run need more checkpoints than diverse selection to get within 10%, or don't get there (medium).
- […]

**Our answer before the runs: yes on both.** In our seven datasets, a few diverse checkpoints would then be enough exactly where the final model is wrong on many points.

**N4. Diversity pays at small budgets** (confidence: medium on Food-101[…]).
- Diverse after R0 10% is better than evenly spaced after R0 10% in every seed at every k ≤ 20. In the budget sweep it was, at every k ≤ 50, on the four datasets other than GTSRB (28 of 28 cells), by 6–12% on CIFAR-100 (B4).
- It is also better than evenly spaced picks over the run in every seed at every k ≤ 20 (B3).
- […]

**N5. The label-free rule starts late, and costs** (confidence: medium, except where marked).
- R4 ≥ 70% starts after the first learning-rate drop (epoch 25 or later) in every seed on both, as on CIFAR-100 (epoch 25.1). […]
- Diverse after R4 ≥ 70% is worse than diverse after R0 10% in every seed at every k ≤ 20, as on CIFAR-100. The checkpoints it skips are those that separate errors best (report section 8.6).
- The floor of R4 ≥ 70% is above 1.05 on both (low).

**N6. Section 8.8's rules on new data** (confidence: low).
This is the test the report promised (section 11). Do R5 ≥ 90% of the final validation accuracy and R4 ≥ 70% land within 25% of the best start, at k = 3, 5 and 10? Distances are measured as in Table 17: diverse selection after the rule, in % above the lowest point of the AURC-vs-start curve (whole-epoch starts 0–60, means over seeds).
- **Food-101:** yes for both, as on CIFAR-100, where they were 2–3% (R5 ≥ 90%) and 15–17% (R4 ≥ 70%) above.
- […]

**N7. Keeping the anchors helps, and makes the start matter less** (section 2; confidence: medium).
- **(a) A small cost.** At k = 10, 20 and 50, the anchored version of each diverse selection is never more than 5% worse than the plain one (mean over seeds), on both datasets.
- **(b) Gains where the start loses information.** For each dataset and start, at k = 20 and 50:
  - if the start's floor is above 1.10 in every seed, the anchored version is better in every seed;
  - if it is below 1.05 in every seed, the two are within 5% of each other (mean over seeds);
  - in between, no prediction. On the 15 runs, the four such cases changed by between 0.2% worse and 16% better per run.

  With N2 and N5, this means no change after the 10% start, and a gain after R4 ≥ 70% only if its floor goes above 1.10.
- **(c) The start matters less: the main test.** On each dataset, at k = 10 and 20, along the AURC-vs-start curve (whole-epoch starts 0–60, means over seeds):
  - the worst start's ratio is at least 10% lower with the anchors than without;
  - the best start's ratio is at most 2% higher.

  On the 15 runs, the worst start was 19–65% lower and the best was never higher (section 2).
- **Why (c) is the main test.** (b) depends on where the two rules happen to start. If neither start's floor exceeds 1.10, (b) tests only the "no change" side. The curve includes late starts, with high floors, in every run.

**N8. SR** (confidence: medium on Food-101[…]).
- On Food-101, no selection beats SR in every seed at k ≤ 20, as on CIFAR-100.
- […]

#### 5. What would change the story

- **If N3 holds on both,** the report's answer becomes: a few diverse checkpoints are enough where the final model is wrong on many points (CIFAR-100, Food-101[…]), not where it is right on 90% or more. In our seven datasets, accuracy and the number of classes go together, so the report couldn't say which of the two matters.
- **If N3 fails on Food-101, the dataset closest to CIFAR-100,** CIFAR-100's result doesn't carry over. Then either the explanation in report section 8 is incomplete, or the change of model and augmentation matters. The answer would be no on every dataset but CIFAR-100.
- **If N7 holds,** keeping the anchors becomes a tested part of the method, on runs that played no part in choosing it, and diverse selection depends less on choosing the right start. If (c) fails, keeping the first checkpoints stays an observation on the runs where it was found.
- […] If they fail on Food-101, section 8.8's finding doesn't extend beyond the five datasets.

#### 6. Where each expectation is checked

- `experiments/analysis/report_tables.py`: test accuracy (N1).
- `experiments/analysis/run_pipeline.py` and `check_expectations.py`: rule starts, the start curve and Table 17's distances (N5, N6). They need the two datasets' checkpoints per epoch: 11 for Food-101[…].
- `experiments/analysis/budget_sweep.py`: N3, N4, N5, N7 (a) and (b), and N8. It needs the two datasets[…] and the two anchored selections of section 2.
- `experiments/analysis/budget_posthoc.py`:
  - checks 1 and 6, for the floors and the errors flagged after each start (N2, N5);
  - check 7, for the start curve with and without the anchors (N7 c).
- Verdicts: […]. Then the report's tables and sections[…].
