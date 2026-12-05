# Expectations for Stanford Cars and Food-101 (task 5.3)

*Written on 2026-12-04, before the six runs are trained. Once committed, this document is not edited: the verdicts go in `results_vs_expectations_cars_food.md`. So far we have only checked Stanford Cars' data (split sizes and labels) and run the training code on it for one epoch on a CPU, as a test. That run's outputs were deleted without being analysed. Food-101 hasn't been downloaded yet.*

**Why two more datasets.** Several of the study's findings were made after seeing the first five datasets: the floor a start sets, the role of the first checkpoints (report sections 8.1 and 8.4), and which rules hold up (section 8.8). Only data we haven't seen can test them. Stanford Cars and Food-101 are the paper's two image datasets that we haven't run yet. They also differ from the five in what those findings say matters: more classes, and a final model that will be wrong on more points.

**The question is the same:** can a few diverse checkpoints get SPTD within 10% of all of them? On the five datasets, they did only on CIFAR-100 (15 of 800). "A few" is 20 or fewer, 50 at most, except on Stanford Cars (section 1).

## 1. Design, fixed before the results

**Runs.** Stanford Cars and Food-101, seeds 42–44, 100 epochs each, trained like the other 15 runs: SGD with learning rate 0.01, halved after epochs 25, 50 and 75; momentum 0.9; weight decay 10⁻⁴; batch size 128; validation and test predictions every 50 mini-batches. The paper trains for 200 epochs on Food-101 and 400 on Stanford Cars with the same schedule, so our runs are the first 100 epochs of its runs.

**What differs from the five datasets.** The released code uses another model and stronger augmentation for these two. If a finding fails on them, we won't be able to tell whether the data or the model is the cause.

| | The five datasets (Phases 4–5) | Food-101 | Stanford Cars |
|---|---|---|---|
| Images (classes) | 28–32 pixels (10–100) | dishes (101) | car models (196) |
| Train / validation / test | 35,288–65,931 / 3,921–7,326 / 10,000–26,032 | 68,175 / 7,575 / 25,250 | 7,329 / 815 / 8,041 |
| Training images per class | 450–6,600 | 675 | 37 |
| Checkpoints per epoch (T) | 6–11 (600–1,100) | 11 (1,100) | 2 (200) |
| SGD steps in 100 epochs | 27,600–51,600 | 53,300 | 5,800 |
| Model | the code's ResNet-18 for small images | torchvision's ResNet-18 for 224×224 images, untrained | same as Food-101 |
| Augmentation | crop and flip, crop and rotation, or none | random resized crop to 224×224, flip, rotation, and, each with probability 0.5, sharpness, greyscale, perspective and posterize | same as Food-101 |
| Labels | clean | training labels noisy by design; test labels cleaned | clean |
| Paper's accuracy at full coverage | — | 81.1% (200 epochs) | 77.6% (400 epochs) |

**Other changes.**
- Stanford Cars' validation set is a random 10% of its training set, as on the other datasets. In the released code the split had no effect, so validation was the whole training set (`docs/reproducibility_notes.md`, Problem 7).
- Stanford Cars' files are no longer on its original server. They come from the Internet Archive's copy, checked against the checksums torchvision uses for the originals, so they are the same files.
- The data is loaded with 8 workers instead of 4. That makes loading faster, and changes which random augmentation each image gets, as a different seed would.

**Budgets.**
- Food-101: k = 3, 5, 10, 15, 20, 30, 50, 100, 200 and 400, as on the five datasets.
- Stanford Cars: k = 3, 5, 10, 15, 20, 30, 50 and 100. Its runs have only 200 checkpoints, so 200 and 400 don't exist.
- "A few" stays 20 or fewer, the same cost at test time as on the five datasets. On Stanford Cars that is 10% of the run, against 2–3% elsewhere. There, 30 and 50 are 15% and 25% of the run: we report them, but don't count them as a few.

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

## 2. The anchored selection: keeping the first checkpoints whatever the start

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

## 3. What we know before the runs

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

## 4. Expectations

**N1. Both end less accurate than in the paper** (confidence: high; the ranges, as marked).
- Both end below the paper's accuracy at full coverage (Food-101 81.1% after 200 epochs, Stanford Cars 77.6% after 400). Our runs stop at epoch 100 of the same schedule and train on 90% of the training images.
- Food-101 ends at 65–80% test accuracy (medium), Stanford Cars at 25–65% (low). Both would be below the four datasets where a few checkpoints weren't enough (89–96%).

**N2. The 10% start loses nothing on either dataset** (confidence: high on Stanford Cars, medium on Food-101).
- SPTD with all checkpoints from epoch 10 on is within 5% of SPTD with all checkpoints, in every seed.
- Why: both learn more slowly than CIFAR-100, with more classes and heavier augmentation; Stanford Cars gets 5,800 SGD steps in all. So after epoch 10 the checkpoints still flag at least 98% of the final model's test errors, as they flag 99.5% on CIFAR-100.

**N3. A few diverse checkpoints get within 10% of all of them** (the starting question; confidence: medium on Food-101, low on Stanford Cars).
- Diverse after R0 10% reaches k\* ≤ 20 on both: within 10% of all checkpoints in every seed, with 20 checkpoints or fewer.
- The mechanism: at k = 10, its checkpoints flag at least 95% of the final model's test errors on both, as on CIFAR-100 (95.7%).
- Evenly spaced picks over the run need more checkpoints than diverse selection to get within 10%, or don't get there (medium).
- Confidence is lower on Stanford Cars because it is the furthest from anything we have run: 37 training images per class, and 200 checkpoints in all.

**Our answer before the runs: yes on both.** In our seven datasets, a few diverse checkpoints would then be enough exactly where the final model is wrong on many points.

**N4. Diversity pays at small budgets** (confidence: medium on Food-101, low on Stanford Cars).
- Diverse after R0 10% is better than evenly spaced after R0 10% in every seed at every k ≤ 20. In the budget sweep it was, at every k ≤ 50, on the four datasets other than GTSRB (28 of 28 cells), by 6–12% on CIFAR-100 (B4).
- It is also better than evenly spaced picks over the run in every seed at every k ≤ 20 (B3).
- Lower on Stanford Cars: every checkpoint there will disagree with the final model on many points, so diversity may have little to choose between.

**N5. The label-free rule starts late, and costs** (confidence: medium, except where marked).
- R4 ≥ 70% starts after the first learning-rate drop (epoch 25 or later) in every seed on both, as on CIFAR-100 (epoch 25.1). On Stanford Cars, after the second drop (epoch 50 or later) (low).
- Diverse after R4 ≥ 70% is worse than diverse after R0 10% in every seed at every k ≤ 20, as on CIFAR-100. The checkpoints it skips are those that separate errors best (report section 8.6).
- The floor of R4 ≥ 70% is above 1.05 on both (low).

**N6. Section 8.8's rules on new data** (confidence: low).
This is the test the report promised (section 11). Do R5 ≥ 90% of the final validation accuracy and R4 ≥ 70% land within 25% of the best start, at k = 3, 5 and 10? Distances are measured as in Table 17: diverse selection after the rule, in % above the lowest point of the AURC-vs-start curve (whole-epoch starts 0–60, means over seeds).
- **Food-101:** yes for both, as on CIFAR-100, where they were 2–3% (R5 ≥ 90%) and 15–17% (R4 ≥ 70%) above.
- **Stanford Cars:** no. Both start after epoch 50, as accuracy and agreement keep rising until the last drops, and both land more than 25% above the best start at k = 3.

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

**N8. SR** (confidence: medium on Food-101; no prediction on Stanford Cars).
- On Food-101, no selection beats SR in every seed at k ≤ 20, as on CIFAR-100.
- On Stanford Cars, no prediction: none of the five datasets is like it.

## 5. What would change the story

- **If N3 holds on both,** the report's answer becomes: a few diverse checkpoints are enough where the final model is wrong on many points (CIFAR-100, Food-101, Stanford Cars), not where it is right on 90% or more. In our seven datasets, accuracy and the number of classes go together, so the report couldn't say which of the two matters.
- **If N3 fails on Food-101, the dataset closest to CIFAR-100,** CIFAR-100's result doesn't carry over. Then either the explanation in report section 8 is incomplete, or the change of model and augmentation matters. The answer would be no on every dataset but CIFAR-100.
- **If N7 holds,** keeping the anchors becomes a tested part of the method, on runs that played no part in choosing it, and diverse selection depends less on choosing the right start. If (c) fails, keeping the first checkpoints stays an observation on the runs where it was found.
- **If R4 ≥ 70% and R5 ≥ 90% hold up on Stanford Cars too (N6),** the rules generalize better than the mechanism of section 8.6 predicts. If they fail on Food-101, section 8.8's finding doesn't extend beyond the five datasets.

## 6. Where each expectation is checked

- `experiments/analysis/report_tables.py`: test accuracy (N1).
- `experiments/analysis/run_pipeline.py` and `check_expectations.py`: rule starts, the start curve and Table 17's distances (N5, N6). They need the two datasets' checkpoints per epoch: 11 for Food-101, 2 for Stanford Cars.
- `experiments/analysis/budget_sweep.py`: N3, N4, N5, N7 (a) and (b), and N8. It needs the two datasets, Stanford Cars' budgets (up to 100) and the two anchored selections of section 2.
- `experiments/analysis/budget_posthoc.py`:
  - checks 1 and 6, for the floors and the errors flagged after each start (N2, N5);
  - check 7, for the start curve with and without the anchors (N7 c).
- Verdicts: `docs/report/results_vs_expectations_cars_food.md`. Then the report's tables and sections, with Problem 7 added to Appendix A (task 5.3).
