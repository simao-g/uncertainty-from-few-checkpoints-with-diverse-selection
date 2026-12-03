# Results vs expectations, Phase 5: FashionMNIST and GTSRB (task 5.2)

This document compares the 6 Phase 5 runs (FashionMNIST and GTSRB, seeds 42–44) with two sets of expectations, both written before any of their results were seen:
- `docs/report/expectations_phase5.md` (P1–P5, its per-dataset tables, Q1–Q4), committed in f628949 on 2026-12-03 at 00:27 UTC;
- predictions M1–M6 in section 8 of `docs/report/deep_analysis.md`, committed in f1eff22 on 2026-12-03 at 21:19 UTC.

The runs were copied back from the cluster on 2026-12-03 at 21:57 UTC, after both commits. Neither document is edited; where we were wrong, this one says so.

- **Numbers:** `run_pipeline.py`, then `deep_analysis.py` and `check_expectations.py` (in `experiments/analysis/`). Their Phase 5 output is saved in `output/check_expectations_phase5.txt` and `output/deep_analysis_phase5.txt`; the post hoc checks of section 7 in `output/phase5_posthoc.txt`. Adding the new runs changed no Phase 4 number. Every Phase 4 row is textually identical in 14 of the 15 tables; in `deep/onset.csv`, four values differ in their last digit (by under 1e-16, floating-point rounding). Both Phase 4 reports are byte-identical.
- **Units:** exact test AURC × 1000, the mean over 3 seeds unless stated otherwise.
- **Verdict criteria** (fixed in `expectations.md`):
  - a start is in range if it is for all 3 seeds;
  - A is better (worse) than B if its AURC is lower (higher) in every seed; otherwise it's a tie.
  - **Beyond noise** means the 95% paired bootstrap interval of the difference excludes 0 in every seed (task 4.8). It is used where a prediction asks for it (M6, P5).
- **Scope:** every statement is about these runs: ResNet-18, 100 epochs, learning rate 0.01 halved after epochs 25, 50 and 75, 3 seeds. None is a claim about diverse selection or SPTD in general.
- **How these runs differ from Phase 4's** (`expectations_phase5.md`, section 1):
  - both datasets are trained without data augmentation; CIFAR and SVHN were trained with it;
  - GTSRB's validation images have near-duplicates in its training set, but its test set doesn't;
  - T = 900 checkpoints for FashionMNIST and 600 for GTSRB.

## Summary

Counted from the verdicts in sections 1–6:

| | Confirmed | Partly | Refuted |
|---|---|---|---|
| Accuracy and training curves (section 1) | 9 | 2 | 1 |
| Main expectations P1–P5 (section 2) | 0 | 4 | 1 |
| Where each rule starts (section 3) | 15, two of them (R0, R6) true by definition | 0 | 0 |
| How well each rule does (section 4) | 1 | 1 | 4 |
| The study as a whole, Q1–Q4 (section 5) | 2 | 0 | 2 |
| Predictions from the deep analysis, M1–M6 (section 6) | 3 | 2 | 1 |

What we got right, and what we got wrong:
1. **Right: where the rules start, and why.**
   - Every start-epoch prediction held on both datasets. The validation curves settle within the first few epochs, so most rules start at epochs 0–3.
   - As in Phase 4, the level of each rule's quantity in the first learning-rate phase predicts whether the rule starts in that phase: in all 96 cases (M4).
2. **Wrong: what an early start costs.**
   - From Phase 4 we expected that starting at epoch 0 hurts. On these two datasets, the most useful checkpoints are in the first one or two epochs.
   - The rules that start in epoch 0 are among the best. On GTSRB they beat R0 10% beyond noise in every seed (P2; section 4).
3. **Wrong: "no rule beats R0 10%" (M6).**
   - On GTSRB, 17–19 of 22 rules beat R0 10% beyond noise at each k. On FashionMNIST, 8 do at k = 5 and 3 at k = 10.
   - R0 10% ranks 19th of 23. Epoch 10 is past GTSRB's useful checkpoints and past FashionMNIST's best ones. Phase 4 put R0 10%'s success down to epoch 10 happening to fall in the useful window on its three datasets; on these two it doesn't.
4. **Partly wrong: diversity.** Diverse selection beats random picks from the same window more broadly than we predicted, also for rules that start at epochs 0–5 (P4, Q4).
5. **Not foreseen: SR beats SPTD with all checkpoints on GTSRB,** beyond noise in every seed (P5).

Section 7 explains these results. Section 8 looks at all five datasets together.

## 1. Accuracy and training curves

From `expectations_phase5.md`, section 3. Values per seed (42 / 43 / 44). Epochs are decimal: 1.3 is a third of the way through epoch 1.

| Expectation | Dataset | Expected | Observed | Verdict |
|---|---|---|---|---|
| Test accuracy | FashionMNIST | 92–95% | 92.2 / 91.7 / 91.9% | **refuted** (two seeds just below 92%) |
| | GTSRB | 94–98.5% | 95.7 / 96.3 / 96.0% | confirmed |
| Validation accuracy | FashionMNIST | within 1 point of test | 92.1 / 91.8 / 92.1% (−0.1 to +0.3 points from test) | confirmed |
| | GTSRB | at least 99.5%, and at least 1 point above test in every seed | 99.7 / 99.7 / 99.5% (99.46 in seed 44); 3.4–4.1 points above test | partly: the gap (high confidence) confirmed; the level missed by 0.04 points in one seed |
| Agreement with the final model reaches 90% (validation) | FashionMNIST | by epoch 5 | epoch 1.3 / 1.4 / 1.2 | confirmed |
| | GTSRB | by epoch 3 | 0.7 / 0.5 / 0.7 | confirmed |
| One-epoch change rate falls below 5% (validation) | FashionMNIST | between epochs 4 and 30 | 25.9 / 25.3 / 24.1 | confirmed |
| | GTSRB | by epoch 8 | 1.7 / 1.7 / 1.8 | confirmed |
| Best start (lowest point of the AURC-vs-start curve) | FashionMNIST | epochs 1–12 | k = 3: 7 / 2 / 3; k = 5: 5 / 1 / 4; k = 10: 3 / 6 / 1 | confirmed |
| | GTSRB | epochs 1–8 | k = 3: 1 / 1 / 2; k = 5: 0 / 0 / 1; k = 10: 0 / 0 / 0 | partly (only at k = 3; at k = 5 and 10, start 0 is best) |
| SR better than SPTD with 10 or fewer checkpoints | FashionMNIST | yes | best diverse at k = 10: 23.7, against SR 14.4 (1.65×) | confirmed |
| | GTSRB | yes | 6.0 against 2.5 (2.36×) | confirmed |

GTSRB's validation set leaks as expected: 3.4–4.1 points more accurate than test.

## 2. Main expectations

**P1. Both datasets behave like SVHN, not like CIFAR-100.** *Partly confirmed.*
- **Both datasets are easy for this model:** test accuracy 91.7–92.2% and 95.7–96.3%. Their validation curves settle early (section 1).
- **GTSRB:** every rule that uses only predictions starts by epoch 5. R3, the latest, starts at 4–5.
- **FashionMNIST:** 12 of the 14 settings of R1–R4 start by epoch 5.
  - The two strictest, R1 < 5% with m = 2 and m = 3, start right after the first drop (epochs 25.1–26.3). That is CIFAR-100's failure in a mild form.
  - At the end of the first phase their quantity is 6.3–6.5%, just above the threshold (section 7.4).

**P2. On GTSRB, the risk is starting too early.** *Refuted.*
- **The early starts happened.** R4 and R5 start in epoch 0 or 1 in all their settings, and R1 with m = 2 at epoch 2.
- **They didn't cost anything.** At k = 3 these rules are much better than R0 10%, not worse, beyond noise in every seed: R4 ≥ 70% scores 13.9, R4 ≥ 80% 14.9 and R5 ≥ 90% 15.6, against 33.9 for R0 10%.
- So the rules don't fail "in both directions". On GTSRB the useful checkpoints are in the first epoch or two (section 7.1), and an early start is what works.
- **Anticipated in part:** the caveat on P2 in `deep_analysis.md` section 8, written before the results, said that the cost of an early start depends on how fast J rises. On GTSRB, J in epoch 0 is already 85–91% of its peak.

**P3. The useful region is still early in the first learning-rate phase.** *Partly confirmed.*
- **FashionMNIST:** the curve is lowest at start 2 at every k, and worse at start 0 (k = 3: 40.9 against 48.7).
- **GTSRB:** the curve is lowest at start 1 at k = 3 (17.8, against 20.8 at start 0), but at start 0 at k = 5 and 10 (11.7 and 6.2). The useful region is the first epoch or two, earlier than we expected.
- **Starting at epoch 25 (R6) is worse than R0 10% at every k on both datasets,** as expected:

  | Test AURC, R6 / R0 10% | k = 3 | k = 5 | k = 10 |
  |---|---|---|---|
  | FashionMNIST | 59.0 / 44.7 | 53.4 / 36.0 | 48.3 / 26.7 |
  | GTSRB | 35.2 / 33.9 | 34.4 / 32.9 | 33.6 / 31.6 |

- **On GTSRB, not for the expected reason.**
  - The curve has no step at epoch 25: 35.3 at start 24, 35.2 at start 25.
  - Both starts are on the flat part of the curve that begins around epoch 8, where SPTD barely beats a random ranking (section 7.1). R0 10% is a little lower because the curve still rises slowly along that flat part.
  - On FashionMNIST the step is there: 52.6 at start 24, 59.0 at start 25.

**P4. Diverse selection beats random picks from the same 25-epoch window, except for very early starts.** *Partly confirmed: the main claim held, the exception didn't.*
- **Rules that start after epoch 5:** diverse is better in every seed for all 6 such rules on FashionMNIST, at every k. On GTSRB it is better for 2–3 of the 4, which start on the flat part of the curve; the others tie.
- **Rules that start at epochs 0–5:** diverse is also better there. It wins for 16 of the 17 rules on FashionMNIST at k = 3 and 5 (15 at k = 10), and all 19 on GTSRB at every k. Its only loss is R0 0% on FashionMNIST at k = 3.
- So diverse beats the window control for 21–22 of 23 rules on both datasets, at every k. That is not fewer than in Phase 4 (15–22). Section 7.3 explains why.

**P5. SPTD with all checkpoints is at least as good as SR.** *Partly confirmed: yes on FashionMNIST, refuted on GTSRB.*

| Test AURC per seed | SPTD, all checkpoints | SR | SPTD − SR [95% bootstrap interval] |
|---|---|---|---|
| FashionMNIST | 13.1 / 13.4 / 12.8 | 14.0 / 15.2 / 14.0 | −0.95 [−1.97, −0.02], −1.81 [−3.22, −0.38], −1.23 [−2.34, −0.10] |
| GTSRB | 4.4 / 3.7 / 4.2 | 2.8 / 2.4 / 2.5 | +1.67 [0.39, 2.78], +1.35 [0.12, 2.50], +1.74 [0.71, 2.79] |

SPTD is better beyond noise in every seed on FashionMNIST; SR is better beyond noise in every seed on GTSRB (section 7.5).

## 3. Where each rule starts

From `expectations_phase5.md`, section 4. Start epochs per seed (42 / 43 / 44), counted in whole epochs as in Phase 4; the decimal starts are in `output/deep_analysis_phase5.txt`.

| Rule | FashionMNIST expected | observed | GTSRB expected | observed | Verdict |
|---|---|---|---|---|---|
| R1 < 20%, < 15% | earliest: 2 for m = 2, 3 for m = 3 | 2 / 2 / 2 and 3 / 3 / 3 | earliest | 2 / 2 / 2 and 3 / 3 / 3 | confirmed |
| R1 < 10% (m = 2; m = 3) | 2–6 | 2 / 2 / 2; 3 / 3 / 3 | earliest, or 1 later | 2 / 2 / 2; 3 / 3 / 3 | confirmed |
| R1 < 5% (m = 2; m = 3) | 4–30 | 26 / 26 / 25; 26 / 26 / 26 | 2–8 | 2 / 2 / 2; 3 / 3 / 3 | confirmed (on FashionMNIST after the first drop: P1) |
| R1: m = 3 starts at most 2 epochs after m = 2 | yes | 0–1 epochs | yes | 1 | confirmed |
| R2 < 50% of peak | 3–5 | 3 / 3 / 3 | 3–5 | 3 / 3 / 3 | confirmed |
| R2 < 25% of peak | 3–12 | 3 / 3 / 3 | 3–6 | 3 / 3 / 3 | confirmed |
| R3 knee | 3–15 | 5 / 4 / 5 | 3–10 | 5 / 4 / 5 | confirmed |
| R4 ≥ 70%, ≥ 80% | 0–1 | 0 / 0 / 0 | 0 | 0 / 0 / 0 | confirmed |
| R4 ≥ 90% | 0–5 | 1 / 1 / 1 | 0–3 | 0 / 0 / 0 | confirmed |
| R5 ≥ 90% of final | 0–1 | 0 / 0 / 0 | 0 | 0 / 0 / 0 | confirmed |
| R5 ≥ 95% of final | 0–3 | 0 / 0 / 1 | 0–1 | 0 / 0 / 0 | confirmed |
| R5 ≥ 98% of final | 2–12 | 2 / 4 / 2 | 1–5 | 1 / 1 / 1 | confirmed |
| Spread across seeds of R1, R2 and R4: at most 3 epochs | | at most 1 | | 0 | confirmed |
| R0 0, 5, 10, 20, 30% | as defined | as defined | as defined | as defined | confirmed (by definition) |
| R6 | 25 | 25 | 25 | 25 | confirmed (by definition) |

The rules start much earlier than on the Phase 4 datasets. Fast-settling curves cross their thresholds steeply, so the seeds agree to within one epoch.

## 4. How well each rule does

From `expectations_phase5.md`, section 5: diverse selection after each rule, against R0 10%.

| Expectation | FashionMNIST | GTSRB | Verdict |
|---|---|---|---|
| R0 0% is the worst R0 setting at every k (high confidence) | No: R0 30% is worse at every k (k = 3: 66.4 against 48.7), and R0 20% at k = 5 and 10 | No: R0 0% is the *best* R0 setting at every k (k = 3: 20.8; R0 10%: 33.9) | **refuted** |
| R0 30% and R6 worse than R0 10% at k = 3 | yes: 66.4 and 59.0 against 44.7 | yes: 35.5 and 35.2 against 33.9 | confirmed |
| Rules starting at epoch 0 (R4 ≥ 70%, ≥ 80%, R5 ≥ 90%; also R4 ≥ 90% on GTSRB) worse than R0 10% at k = 3 | better in every seed: 39.6, 40.1, 40.5 against 44.7 (by sign; within noise at k = 3) | better beyond noise in every seed: 13.9, 14.9, 15.6, 15.6 | **refuted** |
| Rules starting at epochs 2–12 (R1 other than < 5%, R2, R3) tie with R0 10%; a few better in every seed at k = 3, by under 10% | all 9 better in every seed at k = 3, by 3–9%; none beyond noise at k = 3, 7 of them at k = 5 | R1 and R2 (starts 2–3) better beyond noise, by 20–40%; R3 (4–5) ties | partly: the size is right on FashionMNIST (but all of them gain, not a few); refuted on GTSRB |
| No rule better than R0 10% in every seed at all of k = 3, 5 and 10 | 15 rules are, by sign; none beyond noise at all three k | 17 are, all beyond noise | **refuted** |
| Best rule by mean rank over both datasets and k: one starting at epochs 2–8; R0 10% in the top third | best: R4 ≥ 70%, which starts in epoch 0 on both datasets; R0 10% is 19th of 23 | | **refuted** |

The high-confidence expectation that failed, "R0 0% is the worst R0 setting", came straight from Phase 4, where starting at the first checkpoint was always bad. Section 7.1 explains why it isn't here.

## 5. The study as a whole

| # | Expectation | Observed | Verdict |
|---|---|---|---|
| Q1 | Diverse (R0 10%) beats evenly spaced picks over the whole run at k = 3, in every seed, on both datasets (high confidence) | FashionMNIST 43.0 / 45.0 / 46.0 against 75.9 / 78.5 / 74.1; GTSRB 37.0 / 31.0 / 33.8 against 40.5 / 32.2 / 36.7 | confirmed (on GTSRB by only 1.2–3.5) |
| Q2 | The setting chosen on validation is within 10% of the rule's best setting on test in at least two thirds of cases | FashionMNIST: 15 of 15; GTSRB: 13 of 15 (the worst 20% above) | confirmed; on GTSRB weak evidence, as foreseen (section 7.6) |
| Q3 | The best–worst gap over starts 0–30 shrinks as k grows | It grows: FashionMNIST 25.5, 31.4, 34.0 at k = 3, 5, 10; GTSRB 17.7, 22.7, 27.4 | **refuted** |
| Q4 | Diverse beats the window control for fewer rules than in Phase 4; at most half on GTSRB at k = 3 | 22 of 23 on both datasets at k = 3 | **refuted** |

**Why Q3 failed.** More checkpoints help an early start much more than a late one, because late checkpoints rarely disagree with the final model (section 7.1):
- on FashionMNIST, going from k = 3 to k = 10 lowers the AURC from 40.9 to 23.7 from start 2, but only from 66.4 to 57.8 from start 30;
- on GTSRB, from 20.8 to 6.2 from start 0, but only from 35.5 to 33.4 from start 30.

## 6. Predictions from the deep analysis (M1–M6)

From `deep_analysis.md`, section 8, each for both datasets.

| # | Prediction | FashionMNIST | GTSRB | Verdict |
|---|---|---|---|---|
| M1 | SPTD on one epoch's checkpoints has a higher test AURC over the last 15 epochs of phase 2 than of phase 1, in every seed (low confidence) | 70.2 / 73.2 / 66.0 against 30.8 / 31.3 / 32.0 (2.1–2.3×) | 38.8 / 31.8 / 33.8 against 38.0 / 31.7 / 33.8 (1.00–1.02×) | partly: holds on FashionMNIST. On GTSRB it holds by sign but by 0–2%, which is no staircase. The caveat attached to M1 came true: the model settled before the drop |
| M2 | J's onset on test at epoch 3 or earlier, in every seed | 0 / 0 / 1 | 0 / 1 / 1 | confirmed |
| M3 | Diverse selection's AURC follows its picks' J: Spearman correlation across starts 0–60 of −0.8 or lower, in every seed and k | −0.97 to −0.99 | seed 43: −0.37, −0.69, −0.58 at k = 3, 5, 10; the other seeds −0.85 to −0.93 | partly: fails on GTSRB, for the reason in section 7.1 |
| M4 | The first phase's level of each rule's quantity tells whether R1, R2, R4 and R5 start in phase 1, in at least 90% of cases | 48 of 48 | 48 of 48 | confirmed |
| M5 | At k = 3, under 10% of diverse selection's picks fall in a later phase than the start, and fewer than for the window control | 0.0%, against 12.5% | 2.2%, against 14.1% | confirmed |
| M6 | No rule better than R0 10% beyond noise in every seed, at any k | 0 of 22 rules at k = 3, 8 at k = 5, 3 at k = 10 | 17, 19 and 18 of 22 at k = 3, 5, 10 | **refuted** |

The mechanisms predicted from Phase 4 held: J's onset (M2), what the rules measure (M4), where diverse selection picks (M5). What failed is what those mechanisms imply when the useful checkpoints sit at the very start of training (M6, and M1 and M3 on GTSRB).

## 7. Why: what these two datasets show

The diagnostics are those of `deep_analysis.md`, run on the new runs (`output/deep_analysis_phase5.txt`). Three checks were added after seeing the results, to test explanations; they are marked *post hoc*, and `experiments/analysis/phase5_posthoc.py` prints them (`output/phase5_posthoc.txt`), with the accuracy of the first checkpoints quoted in section 7.1. Like the rest of the deep analysis, they use labels and test data to explain results. They select nothing.

### 7.1 The useful checkpoints are in the first few epochs

A checkpoint helps SPTD when it disagrees with the final model on the final model's errors but not on its correct predictions (J = TPR − FPR, `deep_analysis.md` section 1). On these two datasets, J is highest at the very start of training, then falls:

| Test, mean over seeds | epoch 1 | 3 | 5 | 10 | 24 | 26 | 49 |
|---|---|---|---|---|---|---|---|
| FashionMNIST: J (%) | 36.0 | 34.4 | 33.7 | 30.8 | 23.2 | 14.1 | 5.3 |
| FashionMNIST: SPTD on that epoch's checkpoints, AURC | 30.3 | 29.9 | 28.6 | 29.4 | 34.6 | 57.9 | 71.9 |
| GTSRB: J (%) | 37.7 | 24.3 | 14.3 | 9.5 | 7.0 | 6.7 | 6.3 |
| GTSRB: SPTD on that epoch's checkpoints, AURC | 9.7 | 19.0 | 31.1 | 33.8 | 34.7 | 35.1 | 34.6 |

- **The contrast with Phase 4.** There, J stayed near its first-phase peak until the first drop: at epoch 24 it was 36.9% against a peak of 39.7% on CIFAR-10, 39.1 against 41.1 on CIFAR-100, and 46.6 against 52.7 on SVHN. Here it is 23.2 against 36.0 on FashionMNIST, and 7.0 against 37.7 on GTSRB.
- **On GTSRB, the final model's errors stop changing within a few epochs.**
  - The share of them whose prediction changes within an epoch falls from 82% in epoch 1 to 17% in epoch 5, then stays at 10–16%.
  - From epoch 10 on, the checkpoints make the same mistakes as the final model: they disagree with it on only 6–10% of its errors.
  - SPTD on those checkpoints does little better than ranking at random. Random ranking would give an AURC equal to the error rate, 40 here; SPTD on one late epoch gives about 35.
  - Validation, whose images have near-duplicates in training, is 99% accurate from epoch 1.5–2.5. So the model fits its training images within two or three epochs.
- **On FashionMNIST, the final model's errors keep changing until the first drop.** 66–74% of them change within an epoch throughout phase 1. So J falls slowly until the drop, then quickly: the useful checkpoints are roughly the first 10 epochs.
- **A likely common cause, not tested: no data augmentation.** Both datasets were trained without it, unlike CIFAR and SVHN, which fits predictions that stop changing early. We ran neither dataset with augmentation, so we can't separate the effect of the dataset from that of augmentation.
- **Why R0 0% loses although the best checkpoints are in epoch 0.** The first checkpoint is near random: its validation accuracy is 3.6% on GTSRB (43 classes) and 9.8% on FashionMNIST.
  - From R0 0%, diverse selection picks that checkpoint as one of its k = 3 picks, because it is the farthest from T − 2.
  - R4 ≥ 70% starts one or two checkpoints later. Besides T − 2 it picks checkpoints 2 and 3 on GTSRB (72% and 88% accurate on validation) and 1 and 2 on FashionMNIST (79% and 82%).
  - On GTSRB that is the difference between 20.8 and 13.9; on FashionMNIST, between 48.7 and 39.6. Starting too early costs only at the very first checkpoints.
- **Why M3 fails on GTSRB** (*post hoc*).
  - Over starts 0–10, the correlation between diverse selection's AURC and its picks' J is −0.88 to −0.99 in every seed and at every k.
  - Over starts 11–60, both barely move: the AURC varies by 1.3–3.6 and J by 1.6–5.3 points within each seed. Their ranking there is noise, and it drags the correlation over 0–60 down in seed 43.
  - So J still explains the curve wherever the curve changes.

### 7.2 Why the detection rules beat R0 10% here

- **The rules start when the validation predictions settle,** as in Phase 4 (M4: 96 of 96 cases here, 140 of 144 there).
  - On these datasets, validation settles within 0–3 epochs: agreement with the final model reaches 90% at epochs 0.5–1.4.
  - So most rules start at epochs 0–3, which is also where the useful checkpoints are.
- **R0 10% starts at epoch 10.** On GTSRB that is on the flat part of the curve: 33.9, against 13.9 for R4 ≥ 70%. On FashionMNIST it is past the lowest point: 44.7, against 40.9 at start 2.
- **The same mechanism as on CIFAR-100, with the opposite outcome.** In both cases the rules start when the model settles. On CIFAR-100 that was long after the useful checkpoints; here it is right at them.
- **On GTSRB each epoch of delay costs a lot.** At k = 3, against 33.9 for R0 10%:
  - R1 with m = 2 starts at epochs 2.3–2.7 and scores 20.4–22.0;
  - R1 with m = 3 and R2 start at 3.3–3.7 and score 26.8–27.0;
  - R3 starts at 4.3–5.5 and scores 31.5.

### 7.3 Why diverse selection beats the window control even for early starts

- **In Phase 4,** diverse selection lost to random picks from the same window when the start was at epochs 0–5. Its picks went to the earliest checkpoints, the farthest from T − 2, and those were near random.
- **Here,** once the first few checkpoints are passed, the earliest checkpoints are the most useful ones. So the same preference helps.
  - At k = 3 (mean over rules and seeds), diverse selection's picks have J = 30.4% on FashionMNIST, against 24.1% for the window control; on GTSRB, 25.5% against 9.6%.
  - Its mean pick epoch is 9.4 against 19.9 on FashionMNIST, and 7.0 against 18.1 on GTSRB.
- **On GTSRB, the window control's picks flag almost nothing.** 98.2% of test points get a score of 0 from them, and those points have an error rate of 3.3%, close to the overall 4.0%.
- **Where the advantage comes from.**
  - Staying before the next drop explains 26–31% of the gap on FashionMNIST and 2–3% on GTSRB, where the curve has no step at the drop. On CIFAR in Phase 4 it explained about half.
  - The rest comes from where within the window the picks go.
- **The exception: FashionMNIST, rules that start in epoch 0, at k = 5 and 10** (5 cases).
  - There, diverse selection is worse than evenly spaced picks up to the drop, although its picks' J is higher (36% against 30%).
  - Its picks average epochs 0.5–1.8, against 12.5 for the evenly spaced ones. The picks' mean J doesn't capture this, as in some cases in `deep_analysis.md` section 3.4. We didn't look further.

### 7.4 Why R1 < 5% waits for the first drop on FashionMNIST

- **R1's quantity in the last 5 epochs of phase 1 is 6.4%** (6.3–6.5% across seeds): the change rate averaged over the last 2 epochs, on validation. It falls below 5% only at the drop, and is 1.0% at the end of phase 2. So R1 < 5% can't start before epoch 25.
- **What keeps changing** (*post hoc*). In epochs 20–24, 6.3–6.4% of validation predictions change from one epoch to the next.
  - 72–77% of these changes are on T-shirts, pullovers, coats and shirts, which are 40–41% of the points.
  - In 62–64% of the changes, both the old and the new prediction are among those four classes.
- **Unlike CIFAR-100,** most of these changes go between the right class and a wrong one: 2.8% of points go right → wrong and 2.8% wrong → right per epoch, against 0.8% wrong → other wrong. And 59% of the change is on points the final model gets right.
- So the first item in `expectations_phase5.md` section 7 happened, in a limited form. Persistent confusion between similar classes keeps the change rate above 5% until the drop, even on a dataset the model learns quickly. It affects only the strictest threshold; the others are crossed in epochs 2–3.

### 7.5 SPTD with all checkpoints against SR

- **On GTSRB, SR separates errors better than SPTD:**
  - SR's AUROC is 0.97 in every seed, against 0.94 for SPTD;
  - at 50% coverage, SR's selective risk is 0.04%, against 0.20% for SPTD.
- **One explanation, ruled out** (*post hoc*).
  - The suspicion: SPTD's weights (t/(T − 1))³ give epochs 0–4 almost no weight (under 0.001% of the total), and those are where GTSRB's useful checkpoints are.
  - The check: with equal weights, SPTD with all checkpoints gets worse (4.1–5.1 against 3.7–4.4). With equal weights on epochs 0–4 only, it gets worse still (4.2–5.3).
  - So the weighting isn't the reason. We have not found why SR does better on GTSRB, and report it as observed.
- **Over all five datasets,** SPTD with all checkpoints against SR is:
  - better beyond noise on SVHN and FashionMNIST;
  - better by sign only on CIFAR-100;
  - a tie on CIFAR-10;
  - worse beyond noise on GTSRB.

  In these runs it is not uniformly better than SR.

### 7.6 What GTSRB's leaky validation set changed

- **The rules start at once.** Validation is 99.5–99.7% accurate against 95.7–96.3% on test, and its curves settle within the first epochs: 99% accuracy from epoch 1.5–2.5; at the end of the first phase, agreement with the final model is 99.9–100% and the change rate 0.0–0.1%. So every rule starts by epoch 5.
- **Diverse selection sees no distance late in training.** After epoch 10, each checkpoint's validation predictions differ from T − 2's on 0.0–0.1% of points. Diverse selection can only find distance in the first epochs.
- **Validation no longer ranks the start epochs as test does.** The Spearman correlation across starts 0–60 is −0.14 to 0.61. On FashionMNIST it is 0.97–0.99, and it was 0.90–0.98 in Phase 4.
  - The best start on validation (epochs 0–2) is still close to the best on test (epochs 0–2).
  - Q2 holds, but as foreseen the evidence is weak: every setting of a rule starts within about one epoch of the others.
- **The leak didn't hurt the rules here,** because the useful checkpoints happen to be early too. It would have hurt if GTSRB's useful checkpoints had come later than validation's settling.

## 8. All five datasets: how far each rule lands from the best start (exploratory)

This analysis was not planned. We did it after seeing the Phase 5 results, to ask which rules hold up on all five datasets. It uses test results, so it describes these 15 runs; it can't choose a rule for new ones. Numbers from `check_expectations.py` (`rule_regret`, last section of `output/check_expectations_phase5.txt`; also in `notebooks/results.ipynb`).

**How to read it.** For each rule: how far diverse selection after it lands above the lowest point of its dataset's AURC-vs-start curve, in % of that point (means over seeds). The curve starts at whole epochs, so a rule that starts part-way through epoch 0 can land below it (negative values). "Worst" is the largest value over the five datasets.

| Rule (k = 3) | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB | worst, k = 3 | worst, k = 5 | worst, k = 10 |
|---|---|---|---|---|---|---|---|---|
| R5 ≥ 90% of final | 1.7 | 3.1 | 8.1 | −0.9 | −12.5 | **8.1** | **14.3** | **8.6** |
| R4 ≥ 70% | 6.1 | 14.7 | 6.6 | −3.2 | −21.9 | 14.7 | 16.9 | 23.7 |
| R5 ≥ 95% of final | 2.7 | 14.7 | 5.2 | 2.8 | −11.7 | 14.7 | 16.9 | 16.2 |
| R4 ≥ 80% | 2.6 | 23.5 | 9.6 | −2.1 | −16.1 | 23.5 | 24.7 | 22.0 |
| R1 m=2, < 20% | 0.1 | 34.0 | 5.8 | 0.0 | 14.7 | 34.0 | 40.2 | 122.1 |
| R2 < 50% of peak | 5.9 | 15.9 | 7.3 | 5.6 | 50.4 | 50.4 | 94.6 | 231.3 |
| R3 knee | 3.8 | 20.1 | 10.5 | 5.4 | 76.8 | 76.8 | 155.2 | 359.9 |
| R0 0% | 50.2 | 18.5 | 71.6 | 19.1 | 16.5 | 71.6 | 51.7 | 45.1 |
| R0 5% | 5.5 | 1.6 | 8.2 | 6.2 | 79.3 | 79.3 | 162.1 | 369.8 |
| R0 10% | 2.0 | 0.9 | 12.1 | 9.3 | 90.5 | 90.5 | 182.4 | 408.4 |
| R6 first drop | 18.3 | 11.9 | 34.2 | 44.2 | 97.3 | 97.3 | 195.0 | 440.2 |

The full table, with every setting and k, is in the output file.

- **R5 ≥ 90% of the final validation accuracy** lands within 8.1% of the best start on every dataset at k = 3 (14.3% at k = 5, 8.6% at k = 10). It is the most robust rule in these runs, and it uses labels.
- **Of the rules that use only predictions, R4 ≥ 70% and ≥ 80% hold up best:** both stay within 25% of the best start on every dataset at every k (R4 ≥ 70%: 14.7%, 16.9% and 23.7% at k = 3, 5 and 10; R4 ≥ 80%: 23.5%, 24.7% and 22.0%). Every other rule that uses only predictions lands at least 34% above the best start on some dataset at k = 3. R4 ≥ 70%'s worst case is CIFAR-100 at k = 3 and 5, where it starts at the first drop, and CIFAR-10 at k = 10, where it starts at epoch 2, at or before J's onset (`deep_analysis.md` section 2.6). *(Corrected on 2026-12-03: this said R4 ≥ 70% does best at every k; at k = 10, R4 ≥ 80% has the smaller worst case.)*
- **R0 10% is within 12.1% on the four other datasets at k = 3, but 90.5% above on GTSRB** (182% and 408% at k = 5 and 10).
- **No fixed fraction works on all five.** The best fraction on GTSRB, R0 0%, is 50–72% above on CIFAR-10 and SVHN.
- **Why R4 and R5 at low thresholds hold up.** Both start once validation predictions are mostly the final model's, which on every dataset here happened before or near the end of the useful checkpoints. On CIFAR-100, R5 ≥ 90% starts in phase 1 (epoch 17) because it is relative to the final accuracy; R4 ≥ 70% waits for the drop.
- **Not shown:** that these two rules would hold up on other datasets, architectures or schedules. They were picked out after seeing all five datasets, and the five share one architecture and one schedule.

## 9. What changes in the story

**The four outcomes `expectations_phase5.md` section 7 said would change the story:**
1. **A rule using only predictions starts after epoch 25 on FashionMNIST.** It happened, for R1 < 5% only (section 7.4). CIFAR-100's problem, rules waiting for a model that keeps changing, is not about difficulty alone. But on FashionMNIST it reaches only the strictest threshold.
2. **Rules starting at epoch 0 on GTSRB do as well as R0 10%.** They did far better. What costs is starting at the first, near-random checkpoints, or after the useful checkpoints are over.
3. **R6 ties with R0 10%.** Not by the criterion: R6 is worse on both datasets. But on GTSRB the drop makes no difference to the curve; the useful checkpoints end by epoch 8, long before it. This refines H2: in these runs the first drop ended the useful region only where the model was still changing at epoch 25 (CIFAR-10, CIFAR-100, SVHN, FashionMNIST).
4. **Diverse selection ties with the window control after epoch 5.** It didn't. It beat the window control more broadly than in Phase 4.

**The findings over all 15 runs, updated** (each scoped to these runs):
1. **The useful checkpoints are those that still disagree with the final model on its errors.** Where they are depends on the dataset: the first learning-rate phase on CIFAR-10, CIFAR-100 and SVHN, the first 10 or so epochs on FashionMNIST, the first one or two on GTSRB.
2. **The detection rules measure when validation predictions settle:** in 236 of 240 run × setting cases. That helps when the useful checkpoints come at or after settling (GTSRB, FashionMNIST, SVHN), and hurts when they come before (CIFAR-100).
3. **A fixed 10% start does well on four datasets and badly on GTSRB.** Phase 1 suspected that a fixed fraction is fragile across datasets; Phase 4 alone couldn't show it, and Phase 5 does.
4. **Diversity adds something on all five datasets.**
5. **SPTD with all checkpoints against SR depends on the dataset:** better on two, worse on one.

## 10. Limits

- **One setup:** ResNet-18, one schedule, 100 epochs, 3 seeds per dataset (`deep_analysis.md` section 7).
- **The two new datasets differ from the first three in more than the images.** They were trained without augmentation, and FashionMNIST's first layer is adapted to one channel. The differences between Phase 4 and Phase 5 could come from the datasets or from these choices; these runs can't tell them apart.
- **GTSRB's validation set leaks** (section 7.6), and its images come from a third-party copy (`experiments/slurm/gtsrb_from_zenodo.py`).
- **Some analyses were added after seeing the results:** the post hoc checks in section 7 and the analysis in section 8.
