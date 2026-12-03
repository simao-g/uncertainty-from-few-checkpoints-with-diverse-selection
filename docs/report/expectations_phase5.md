# Expectations for FashionMNIST and GTSRB, written before their results (task 5.2)

**Status:** written on 2026-12-02, while the 6 runs (2 datasets, seeds 42–44) were queued on the cluster. Nobody had seen any of their results. This document is committed before the analysis is run on them, and is not edited afterwards. The verdicts go in a later document, as `results_vs_expectations.md` did for Phase 4.

**What we knew when writing this:**
- **All the Phase 4 results** (CIFAR-10, CIFAR-100, SVHN; `docs/report/results_vs_expectations.md`). Unlike `expectations.md`, these expectations are informed by real results on three datasets. So they are also a test of whether the Phase 4 findings carry over to two datasets they weren't drawn from.
- **For FashionMNIST, one smoke test:** 1 epoch on a CPU, which reached 87% test accuracy. Nothing else about either dataset.
- **Facts checked in the code and the data** (below).

**Verdict criteria:** the same as in `expectations.md` (section "How expectations are judged"):
- a start is in range if it is for all 3 seeds;
- A is better (worse) than B if its test AURC is lower (higher) in every seed; otherwise it's a tie.

**Scope:** as before, every expectation is about this setup (ResNet-18, 100 epochs, learning rate 0.01 halved after epochs 25, 50 and 75, 3 seeds), not about the method in general.

## 1. How these two datasets differ from the first three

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

## 2. Main expectations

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

## 3. Expectations per dataset

| | FashionMNIST | GTSRB | Confidence |
|---|---|---|---|
| Test accuracy | 92–95% | 94–98.5% | medium |
| Validation accuracy | within 1 point of test | ≥ 99.5%, above test by at least 1 point in every seed | medium; high for GTSRB's gap |
| Agreement with the final model ≥ 90% (validation) | by epoch 5 | by epoch 3 | medium |
| Change rate below 5% (1-epoch change, validation) | between epochs 4 and 30 | by epoch 8 | low (FashionMNIST), medium (GTSRB) |
| Best start (AURC-vs-start minimum, per seed) | epochs 1–12 | epochs 1–8 | low |
| SR beats SPTD with k ≤ 10 (best diverse k = 10 vs SR) | yes | yes | high (held on all 3 Phase 4 datasets) |

**FashionMNIST errors** concentrate on a few similar classes (shirt, T-shirt, pullover, coat). Those points may keep switching between those classes, which is CIFAR-100's mechanism on a smaller scale. That is why its change-rate threshold crossing below 5% is the least certain value here.

## 4. Where each rule starts (validation curves)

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

## 5. How well each rule does (test AURC, diverse selection, against R0 at 10%)

| Rule | Expectation | Confidence |
|---|---|---|
| R0 0% | worst R0 setting on both datasets, at every k | high |
| R0 30% and R6 | worse than R0 10% at k = 3, on both datasets | medium |
| Rules starting at epoch 0 (expected: R4 ≥ 70%, ≥ 80%, R5 ≥ 90%; R4 ≥ 90% on GTSRB) | worse than R0 10% at k = 3 in all seeds | medium |
| Rules starting at epochs 2–12 (most of R1, R2, R3) | tie with R0 10%; a few better in all seeds at k = 3, with a gain under 10% of R0 10%'s AURC, as on SVHN | low |
| Any rule better than R0 10% in all seeds at every k = 3, 5, 10 | none, on either dataset | medium |
| Best rule by mean rank over the two datasets and k | a rule starting at epochs 2–8 on both datasets (for example R1 m = 2 < 15% or R2 < 50%); R0 10% within the top third | low |

## 6. The study as a whole

| # | Expectation | Confidence |
|---|---|---|
| Q1 | S6 replicated: diverse selection beats evenly spaced picks over the whole run at k = 3 in every seed, on both datasets | high |
| Q2 | S2 replicated: the setting chosen on validation is within 10% of the rule's best setting on test in at least two thirds of cases, on both datasets. On GTSRB this is weak evidence: if a rule's settings all start within a few epochs of each other, any choice is close to the best | medium |
| Q3 | The best–worst gap over starts 0–30 shrinks as k grows, on both datasets (S1's direction) | medium |
| Q4 | Diverse beats the window control for fewer rules than in Phase 4 (P4): at k = 3, for at most half of the rules on GTSRB | low |

## 7. What would change the story

- **A rule using only predictions starts after epoch 25 on FashionMNIST** (P1 fails): the CIFAR-100 problem is not about difficulty alone. Class confusions that persist through training are enough, even on an easy dataset.
- **Rules starting at epoch 0 on GTSRB do as well as R0 10%** (P2 fails): starting too early costs less than Phase 4 suggested, at least when the model learns fast.
- **R6 ties with R0 10%** (P3's second half fails): the learning-rate drop matters only when the model is still changing at epoch 25. That would refine H2: the drop marks the end of the useful region only in runs that haven't settled by then.
- **Diverse ties with the window control after epoch 5** (P4 fails): Phase 4's diversity result does not carry over, and it is reported as dataset-dependent.

## 8. Where each expectation is checked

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
