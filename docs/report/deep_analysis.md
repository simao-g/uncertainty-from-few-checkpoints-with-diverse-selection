# Deep analysis: what worked, what didn't, and why (task 4.11)

`results_vs_expectations.md` (task 4.10) says *what* happened in the 9 Phase 4 runs, and its section 6 lists five results to explain. This document explains them with diagnostics that look inside the runs:
- question 1 (why the useful region ends at the first drop) → section 1;
- questions 2 and 4 (why the rules start where they do, and why R5 differs) → section 2;
- question 3 (what diverse selection adds) → section 3;
- question 5 (SPTD against SR) → section 4.

Section 5 sums up what worked and what didn't. Section 6 checks the rule verdicts against test noise (task 4.8). Where something is suspected but not tested, it says so.

**Data and scope.**
- **Runs:** the 9 Phase 4 runs. CIFAR-10, CIFAR-100 and SVHN, seeds 42–44, ResNet-18, 100 epochs of SGD, learning rate 0.01 halved after epochs 25, 50 and 75.
- **Claims:** everything below describes these runs. None of it is a claim about SPTD or diverse selection in general: other schedules, architectures, training lengths or datasets may behave differently (section 7).
- **Phase 5:** the FashionMNIST and GTSRB runs weren't available yet. Section 8 states what this analysis predicts for them. *(Added on 2026-12-03, after Phase 5: these predictions are checked in `results_vs_expectations_phase5.md`, which also explains the Phase 5 results with the same diagnostics. The figures now show all five datasets; every Phase 4 number quoted here is unchanged.)*

**How the numbers were made.**
- `python experiments/analysis/deep_analysis.py` writes the tables to `experiments/analysis/output/deep/`, and every number quoted here to `experiments/analysis/output/deep_analysis.txt`. `python experiments/analysis/deep_figures.py` draws the figures in `experiments/analysis/output/figures/`. The diagnostics are in `sptd_analysis/mechanisms.py`, with tests in `test_sptd_analysis.py`.
- The diagnostics use labels (test labels, and validation labels for the rules' curves). That's fine for explaining results, but none of them could be used to select checkpoints. Apart from R5, no rule or selection method sees labels.
- **Verdicts against R0 10%:** "better" or "worse" means in all 3 seeds, Phase 4's criterion. "Beyond noise" adds that a 95% paired bootstrap interval excludes 0 in every seed (section 6). Only rules that start in every seed get a verdict.
- **Units:** AURC is exact test AURC × 1000. Percentages are shares of points. "Mean" is over the 3 seeds unless stated.

## Summary

**One measurement explains most of the results.** SPTD flags a test point when a checkpoint predicts something other than the final model's answer. A checkpoint is useful when it does that on the points the final model gets wrong, and not on the ones it gets right. We measure this per checkpoint with two shares (figure `separation.png`):
- **TPR:** among the final model's errors, the share on which the checkpoint disagrees with the final model;
- **FPR:** the same share among the final model's correct predictions.

Their difference, J = TPR − FPR, is how well that checkpoint alone separates errors from correct predictions. Its AUROC as an error detector is (1 + J) / 2.

In all 9 runs, J follows the same pattern:
1. **Low at first.** Early checkpoints disagree with the final model on many points it ends up getting right (high FPR). J reaches 90% of its first-phase maximum (the *onset*) after about 1 epoch on SVHN, 2–4 on CIFAR-10 and 7–8 on CIFAR-100.
2. **High for the rest of the first learning-rate phase.**
3. **Lower after each learning-rate drop.** TPR falls at every drop: fewer of the final model's errors are still predicted differently. The model settles on its final answers, wrong ones included.

What happened, and the explanation found in these runs:

| What happened (task 4.10) | Why, in these runs | Section |
|---|---|---|
| Test AURC is lowest when diverse selection starts early in the first phase, and rises when the start passes a drop | Diverse selection's AURC follows the separation J of the checkpoints it picks (Spearman −0.88 to −1.00 across starts, in all 27 dataset × k × seed cases). SPTD restricted to one epoch's checkpoints gives a staircase on all three datasets: after the first epochs it changes little within a phase, and it is 24–29% worse after the first drop | 1 |
| R6 (start at the first drop) is worse than R0 10% everywhere | It starts exactly where the staircase steps up; worse beyond noise in every case | 1, 5 |
| On CIFAR-100, every rule that uses only predictions starts at epoch 25 or later | The rules' quantities are nearly flat within a phase and move in steps at the drops. On CIFAR-100, no R1–R4 threshold is met by the first-phase level, so the rules start after a drop: 61% of the starts of R1–R5 are within 3 epochs after one (9% by chance) | 2 |
| What keeps CIFAR-100's change rate high | The final model's errors: 77% of the gap with CIFAR-10 at the end of phase 1. Half of all changes on CIFAR-100 are switches from one wrong class to another | 2 |
| R5 ≥ 90% starts in phase 1 on CIFAR-100 when the others don't | Accuracy doesn't see wrong-to-wrong switches, and its right-to-wrong and wrong-to-right changes cancel. So it levels off within phase 1 at 90–93% of its final value, just past the threshold. Starting at epoch 17, it still doesn't beat R0 10% | 2 |
| Rules that start in the first epochs do worse, but not everywhere | R0 0% starts at the first checkpoint, where J is lowest: worse beyond noise at k = 3 and 5 on every dataset. On SVHN, J is near its maximum after one epoch, so rules that start half-way through epoch 0 tie | 2, 5 |
| Diverse selection beats random picks from the 25 epochs after the start | About half of the gap on CIFAR and a third on SVHN: diverse picks stay before the next drop, while the 25-epoch window crosses it. The rest: its picks are spread out, and together they leave fewer points unflagged, with fewer errors among them | 3 |
| SPTD with all checkpoints is at least as good as SR | Beyond test noise only on SVHN, where SPTD ranks as uncertain the errors SR is confident about. Within noise on CIFAR-10 and CIFAR-100 | 4 |
| Choosing a rule's setting on validation works (S2) | Clean validation ranks the starts almost as test does (Spearman 0.90–0.98) | 5 |
| Some rules beat R0 10% in every seed on SVHN | None of these gains exceeds test-sampling noise in every seed: the rules that worked tied with R0 10% | 5, 6 |

**What this means for the question we set out to answer.** The teacher's idea was to detect the end of the initial stage from the training dynamics, for example from how much the last checkpoints still change. In these runs:
- **The initial stage exists, and depends on the dataset.** The initial stage that matters for SPTD ends at J's onset: about epoch 1 on SVHN, 3 on CIFAR-10 and 8 on CIFAR-100.
- **R1–R4 don't measure it.** In the first epochs their quantities fall mainly because FPR falls, which is what SPTD needs. But they keep falling for as long as predictions change, and a growing share of the late change is on the final model's errors: SPTD's signal. In these runs that change falls in steps, at the learning-rate drops.
- **A rule lands in the useful region only when the first-phase level of its quantity already meets its threshold.** That holds for all 16 settings of R1, R2, R4 and R5 on SVHN, 10 of 16 on CIFAR-10, and 1 of 16 on CIFAR-100 (section 2.1).

## 1. Where the useful checkpoints are

### 1.1 How well each checkpoint separates errors from correct predictions

Test, mean over the checkpoints of each epoch and over seeds, in %:

| Epoch | 1 | 3 | 5 | 10 | 20 | 24 | 26 | 49 | 51 | 74 | 76 | 99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 TPR | 66.0 | 61.0 | 57.0 | 51.4 | 46.5 | 44.2 | 38.3 | 34.1 | 28.1 | 24.5 | 21.3 | 13.4 |
| CIFAR-10 FPR | 35.2 | 24.3 | 18.5 | 12.1 | 8.6 | 7.4 | 4.9 | 4.3 | 2.9 | 2.5 | 1.9 | 1.2 |
| CIFAR-10 J | 30.8 | 36.7 | 38.5 | 39.3 | 37.9 | 36.9 | 33.4 | 29.8 | 25.1 | 22.1 | 19.4 | 12.2 |
| CIFAR-100 TPR | 93.2 | 83.2 | 77.6 | 69.3 | 59.7 | 56.2 | 46.5 | 36.0 | 28.7 | 20.8 | 18.7 | 10.3 |
| CIFAR-100 FPR | 80.8 | 55.3 | 44.1 | 29.3 | 19.3 | 17.0 | 11.2 | 8.7 | 6.2 | 4.3 | 3.6 | 2.0 |
| CIFAR-100 J | 12.5 | 27.9 | 33.5 | 39.9 | 40.4 | 39.1 | 35.3 | 27.2 | 22.5 | 16.5 | 15.1 | 8.4 |
| SVHN TPR | 61.0 | 57.2 | 55.9 | 53.6 | 49.3 | 48.5 | 45.9 | 39.0 | 35.5 | 30.9 | 28.4 | 17.2 |
| SVHN FPR | 9.4 | 5.2 | 4.0 | 2.7 | 1.9 | 1.8 | 1.3 | 1.3 | 1.0 | 1.0 | 0.8 | 0.5 |
| SVHN J | 51.5 | 52.0 | 52.0 | 50.9 | 47.4 | 46.6 | 44.6 | 37.6 | 34.5 | 29.9 | 27.6 | 16.7 |

- **J is lowest in epoch 0:** 19–20% on CIFAR-10, 2–3% on CIFAR-100 and 29–34% on SVHN (per seed).
- **FPR falls fast at first, and once it is low, J is close to its maximum.** The onset (per seed) is epoch 1/1/1 on SVHN, 2/3/4 on CIFAR-10 and 8/8/7 on CIFAR-100. J peaks at epochs 2–6, 7–9 and 12–18.
- **TPR falls at every drop, in every run, and by more than FPR in absolute terms.** Across the first drop (epoch 24 → 26), TPR loses 5.9, 9.7 and 2.6 points on CIFAR-10, CIFAR-100 and SVHN, FPR 2.5, 5.8 and 0.5.

### 1.2 SPTD on one epoch at a time: a staircase

To see where the information is without any selection method, SPTD can use only the checkpoints of a single epoch (8 or 11 of them). Its test AURC against the epoch is a staircase on all three datasets (figure `one_epoch_staircase.png`): after the first epochs it changes little within a phase, and it jumps at each drop.

Mean over the last 15 epochs of each phase, and the ratio to phase 1:

| | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---|---|---|---|
| CIFAR-10 | 35.3 | 43.7 (1.24×) | 61.0 (1.73×) | 75.4 (2.14×) |
| CIFAR-100 | 175.8 | 219.6 (1.25×) | 287.3 (1.63×) | 320.5 (1.82×) |
| SVHN | 10.8 | 13.9 (1.29×) | 18.4 (1.70×) | 24.5 (2.27×) |

- **The steps are similar on all three datasets:** 24–29% worse after the first drop, 63–73% worse after the second.
- **The best single epoch is late in phase 1 on CIFAR** (epochs 20–23 on CIFAR-10, 19–22 on CIFAR-100), **and early on SVHN** (epochs 2–6).

### 1.3 The AURC-vs-start curve follows what diverse selection picks

Diverse selection picks checkpoint T−2 plus checkpoints soon after its start: the first pick was within 2 epochs of the start in 84–98% of cases (task 4.10). Across starts 0–60, the test AURC of diverse selection is almost perfectly rank-correlated with the mean J of its picks (T−2 left out): Spearman −0.88 to −1.00 in all 27 combinations of dataset, k and seed.

That accounts for the shape of the curve (figure `start_curve.png`; k = 3, mean over seeds):
- it is worst at start 0, where the picks include the first checkpoints (CIFAR-10: 69.1, against 46.9 at a start of 10);
- it is lowest for starts between the onset and the first drop;
- it rises around each drop (CIFAR-10: 48.0 at a start of 20, 52.9 at 24, 56.5 at 26; 59.9 at 49, 66.2 at 51). The rise begins a few epochs before the drop, when few checkpoints are left before it.

### 1.4 What a learning-rate drop changes

Two things change at each drop, in every run:
- **TPR falls** (table above). Fewer of the final model's errors are still predicted differently.
- **Fewer of the final model's errors change prediction within an epoch.** Share of them whose prediction changes within the epoch, before and after each drop (test, %):

  | Drop at epoch | 25 | 50 | 75 |
  |---|---|---|---|
  | CIFAR-10 | 78 → 61 | 69 → 46 | 48 → 29 |
  | CIFAR-100 | 90 → 71 | 70 → 44 | 37 → 24 |
  | SVHN | 67 → 54 | 65 → 46 | 54 → 34 |

  SPTD on one epoch depends on both: on how many errors each checkpoint flags (TPR), and on how much the epoch's checkpoints differ from each other on them (this fluctuation).

**Suspected, not tested: why the drops matter.**
- **Mechanism:** with a smaller learning rate each SGD step moves the model less, so it stops oscillating on the contested points and commits to its final answers.
- **What supports it:** the runs use method `nntd` (plain cross-entropy with a fixed entropy term), so in the training code the learning-rate schedule is the only thing that changes at epochs 25, 50 and 75. The steps line up with those epochs in all 9 runs.
- **What's missing:** we did not run a different schedule, which is what would show that the drops cause the steps.

### 1.5 What this means

- **The useful region has a start that depends on the dataset** (the onset, epochs 1–8) **and an end that is the same on all three:** the first learning-rate drop (epoch 25).
- **Our expectation was half right.** We expected the useful region to be later or wider on CIFAR-100 (`expectations.md`, low confidence). It begins later (onset 7–8 vs 2–4 on CIFAR-10) but ends at the same epoch, so it is narrower.
- **All runs share one schedule.** With a different one (cosine, constant, other milestones), the end of the useful region could move or disappear. We haven't tested this.

## 2. Why the rules start where they do

### 2.1 The rules' quantities are flat within a phase and move at the drops

Each rule's quantity on validation, mean over the last 5 epochs of each phase, in %:

| Quantity (rule thresholds) | Dataset | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---|---|---|---|---|
| R1: recent change, m = 2 (below 20, 15, 10, 5) | CIFAR-10 | 13.3 | 8.3 | 4.8 | 2.7 |
| | CIFAR-100 | 36.2 | 22.0 | 10.6 | 5.9 |
| | SVHN | 3.9 | 3.1 | 2.2 | 1.5 |
| R2: change rate as a share of its peak (below 50, 25) | CIFAR-10 | 24.8 | 15.5 | 8.9 | 5.0 |
| | CIFAR-100 | 57.2 | 34.4 | 16.7 | 9.2 |
| | SVHN | 10.7 | 8.2 | 6.0 | 4.1 |
| R4: agreement with the final model (at least 70, 80, 90) | CIFAR-10 | 88.4 | 92.7 | 95.3 | 97.2 |
| | CIFAR-100 | 66.6 | 80.5 | 88.8 | 93.6 |
| | SVHN | 95.8 | 96.8 | 97.6 | 98.5 |
| R5: accuracy as a share of its final value (at least 90, 95, 98) | CIFAR-10 | 95.1 | 98.2 | 99.4 | 99.9 |
| | CIFAR-100 | 91.4 | 97.3 | 99.7 | 100.3 |
| | SVHN | 99.5 | 99.8 | 99.9 | 100.0 |

**The phase-1 level tells whether a rule starts in phase 1.** It does when that level meets the threshold.
- **How often:** in 140 of the 144 cases (every run and every setting of R1, R2, R4 and R5).
- **The 4 exceptions:** CIFAR-10 settings whose phase-1 level is within about 2 points of the threshold (R4 ≥ 90%, R2 < 25%, R5 ≥ 95%). There the noisy curve touches the threshold before the phase ends.
- **Settings that start in phase 1 in every seed:** all 16 on SVHN, 10 of 16 on CIFAR-10, and 1 of 16 (R5 ≥ 90%) on CIFAR-100.
- **The rest start after a drop,** usually within a few epochs of one (section 2.2).

Figure `rule_quantity.png` shows R1's case.

### 2.2 So on CIFAR-100 the rules start just after a drop

- **Starts within 3 epochs after a drop:** 28 of 46 (61%) of the starts of R1–R5 on CIFAR-100. On CIFAR-10, 13 of 51 (25%): the low thresholds, like R1 < 10% at epoch 26. On SVHN, 0 of 51. By chance, 9% would.
- **Examples on CIFAR-100:**
  - R4 ≥ 70% starts at epoch 25 in all seeds: agreement is 66.6% at the end of phase 1 and 80.5% in phase 2;
  - R2 < 50% starts at 25–26: 57.2% of the peak, then 34.4%;
  - R1 m = 2 < 15% starts at 51–52: 22.0% in phase 2, then 10.6%.
- **What it costs:** a start just after a drop leaves diverse selection only checkpoints from after it. There, SPTD on one epoch's checkpoints is at least 24–29% worse than late in phase 1 (section 1.2). Every R1–R4 setting on CIFAR-100 that starts in all seeds is worse than R0 10% beyond noise, at every k (section 5).

### 2.3 Why CIFAR-100's quantities sit so far from the thresholds

Task 4.10's hypothesis was that many points keep switching between wrong classes, and it holds. The one-epoch change rate at the end of phase 1 (validation, epochs 20–24), split by the final model's correctness and by kind of change, in % of all points unless noted:

| | CIFAR-10 | CIFAR-100 | SVHN |
|---|---|---|---|
| Change rate | 13.3 | 36.1 | 3.9 |
| Final model's errors (% of points) | 9.9 | 38.2 | 5.0 |
| Change rate among them (% of them) | 42.5 | 56.8 | 32.9 |
| Change rate among its correct predictions (% of them) | 10.1 | 23.3 | 2.4 |
| Right → wrong | 5.3 | 9.0 | 1.5 |
| Wrong → right | 5.5 | 9.3 | 1.6 |
| Wrong → another wrong class | 2.5 | 17.8 | 0.8 |

- **Most of the gap comes from the final model's errors.** The change rate is 22.8 points higher on CIFAR-100 than on CIFAR-10, and 17.5 of those points (77%) come from the final model's errors: CIFAR-100 has four times as many, and each changes more often.
- **Most of the gap is wrong-to-wrong switches:** 15.3 points (67% of the gap). Half of all changes on CIFAR-100 (49%) are of this kind, against 19% on CIFAR-10 and 21% on SVHN.
- **Correct predictions change more too** (23% vs 10%), so not all of the gap is errors.
- **Test agrees:** 22.3 points, 76% from errors, 68% wrong-to-wrong.

**What this means.** The change rate counts every switch, including those of points the final model gets wrong. Those switches are what SPTD's score is built on (TPR, section 1). On CIFAR-100 they alone make up 21.7 of the 36.1 points (60%), more than any R1 threshold. So the change rate can only get low once the final model's errors stop switching. In these runs that happens at the drops, which is also when TPR falls.

### 2.4 Why R5 ≥ 90% is the exception on CIFAR-100

- **Accuracy is blind to most of the churn.** It moves only with the difference between right-to-wrong and wrong-to-right changes, which nearly cancel at the end of phase 1 (9.0 vs 9.3). Switches from one wrong class to another (17.8) don't move it at all. So accuracy levels off in phase 1, although 36% of points change prediction every epoch.
- **Agreement, R4's quantity, counts every disagreement with the final model,** a different wrong class included. At the end of phase 1 it is 66.6% on CIFAR-100, while accuracy is already 91.4% of its final value.
- **Accuracy's level is just past the 90% threshold.** It is 90.1–92.5% of the final value (per seed), so R5 ≥ 90% starts at epoch 17. The 95% and 98% thresholds are above it: R5 ≥ 95% starts at 25, and R5 ≥ 98% at 25–42.
- **The early start isn't a win.** R5 ≥ 90% starts in phase 1 because of where its threshold sits, and it uses labels. Starting at epoch 17, it is still worse than R0 10% at k = 3 and 5 in every seed, within noise, and ties at k = 10. On CIFAR-100 the start curve is lowest around epoch 8 and rises slowly after it (k = 3: 208.1 at a start of 8, 209.9 at 10, 215.1 at 15).

### 2.5 Why some starts vary across seeds

The large seed spreads are where a phase's level sits close to the threshold, so small differences between seeds move the crossing:
- CIFAR-100, R1 m = 2 < 20%: 50/39/50 (phase-2 level 22.0%);
- CIFAR-100, R5 ≥ 98%: 29/25/42 (phase-2 level 97.3%).

R3's spread on CIFAR-10 (9/13/16) has a different cause: Kneedle picks between several bends of the curve, as `expectations.md` predicted.

### 2.6 The opposite failure: starting too early

- **Which rules.**
  - R0 0% starts at the first checkpoint (after one batch), on every dataset.
  - CIFAR-10's R4 ≥ 70% starts at epoch 2.4–2.6, at or before its onset (2–4).
  - On SVHN, R4 ≥ 70% and ≥ 80% start after 6 and 8 checkpoints (epoch 0.5–0.7), and R5 ≥ 90% at epoch 1.1–1.4: at or before its onset (1).
- **How they do against R0 10%** (section 5).
  - R0 0% is worse beyond noise at k = 3 and 5 on every dataset.
  - CIFAR-10's R4 ≥ 70% is worse in every seed at every k, beyond noise at k = 10.
  - SVHN's early starts tie at k = 3 and 5. R5 ≥ 90% is better in every seed at k = 3, within noise.
- **Why the difference.**
  - Diverse selection puts its picks right after the start (figure `picks.png`): mean pick epoch 0.2–3.9 for these rules, against 12.4–13.7 for evenly spaced picks (k = 3 and 5). So the start's J matters.
  - J is lowest at the first checkpoints on every dataset (section 1.1).
  - On SVHN, J is near its maximum after one epoch (51.5% at epoch 1, against a peak of 52–54%), so a start half-way through epoch 0 costs little.
  - On CIFAR-10 at epoch 2, J is 35.0% against a peak of 40–41%, and FPR is still 27.6%.

### 2.7 What the rules measure, and what SPTD needs

- **What R1–R4 measure:** how much the model's predictions still change, or how far they are from the final model's.
- **What SPTD needs:** checkpoints that already agree with the final model on its correct predictions (low FPR) and still disagree on its errors (high TPR).
- **When the two coincide: in the first epochs.** Between epochs 1 and 10, the disagreement with the final model (R4's quantity, here on test) falls by 22.2 points on CIFAR-10 and 41.2 on CIFAR-100. Of those, 20.6 and 32.2 points come from the final model's correct predictions: FPR falling, as SPTD needs.
- **When they come apart:** later, a growing share of what still changes is the final model's errors. The share of the fall in disagreement that comes from errors:

  | | Epochs 1 → 10 | 10 → 24 | 24 → 26 (the first drop) |
  |---|---|---|---|
  | CIFAR-10 | 7% | 15% | 22% |
  | CIFAR-100 | 22% | 39% | 50% |

  A rule whose threshold needs that change to stop waits for a drop, and the drop takes away TPR.

**Directions, not tested:**
- a label-free proxy for the fall in FPR, for example the change rate among points the model is already confident about;
- restricting the rules to the first learning-rate phase, using the schedule.

These are suggested by these results, so they would need new data (such as the Phase 5 runs) to be tested fairly.

## 3. What diverse selection adds over random picks from the same window

### 3.1 Its picks stay before the next drop

Diverse selection starts from T−2 and repeatedly adds the checkpoint farthest from those already chosen (Hamming distance between disagreement vectors). The distance to T−2 falls through training, with a step at each learning-rate drop (validation, % of points):

| Epoch | 10 | 20 | 24 | 26 | 30 | 49 | 51 | 74 | 76 |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 15.6 | 12.0 | 10.8 | 8.2 | 8.0 | 6.9 | 5.3 | 4.6 | 3.8 |
| CIFAR-100 | 42.3 | 33.0 | 30.4 | 23.4 | 21.8 | 18.2 | 14.0 | 10.3 | 9.1 |
| SVHN | 5.0 | 4.2 | 3.8 | 3.2 | 3.1 | 3.0 | 2.5 | 2.3 | 1.9 |

So checkpoints after the next drop are close to T−2 and rarely chosen (figure `picks.png`, for a few rules). Share of picks in a later phase than the start, at k = 3:
- diverse selection: 0.0%, 2.4% and 0.0% on CIFAR-10, CIFAR-100 and SVHN;
- random picks from the 25 epochs after the start: 29.7%, 25.7% and 18.5%.

### 3.2 How much each part contributes

Two controls separate the effects. Both use checkpoint T−2 plus k − 1 picks from the start's phase only, so they never cross the next drop:
- **random to next drop** draws its picks at random;
- **evenly spaced to next drop** spaces them evenly.

The mean gap between the 25-epoch window control and diverse selection, split into parts (% of the gap). About half of it on CIFAR (45–62%) and a third on SVHN (29–38%) is staying before the drop:

| Dataset | k | Gap ×1000 | Staying before the drop | Even spacing instead of random | The rest (diverse vs evenly spaced) |
|---|---|---|---|---|---|
| CIFAR-10 | 3 | 3.69 | 50 | 18 | 32 |
| | 5 | 3.34 | 46 | 32 | 23 |
| | 10 | 1.66 | 62 | 50 | −11 |
| CIFAR-100 | 3 | 12.24 | 47 | 23 | 30 |
| | 5 | 11.78 | 45 | 35 | 20 |
| | 10 | 9.16 | 47 | 35 | 18 |
| SVHN | 3 | 1.27 | 29 | 33 | 37 |
| | 5 | 0.90 | 32 | 46 | 22 |
| | 10 | 0.60 | 38 | 28 | 34 |

The same picture as counts of rules for which diverse selection is better in every seed:

| Control | CIFAR-10 | CIFAR-100 | SVHN |
|---|---|---|---|
| Random in 25 epochs (Phase 4's control) | 15–21 of 23 | 20 of 21 | 15–22 of 23 |
| Random to next drop | 15–19 of 23 | 18–20 of 21 | 15–21 of 23 |
| Evenly spaced to next drop | 7–10 of 23 | 7–15 of 21 | 7–9 of 23 |

### 3.3 What the rest is: picks that flag different points

- **Its picks aren't individually better.** Their mean J is about the same as that of random picks to the next drop (k = 3: CIFAR-10 34.4% vs 35.0%, CIFAR-100 28.2% vs 27.7%, SVHN 48.8% vs 48.5%).
- **Together they flag more points, and the points none of them flags have fewer errors.** That matters because AURC weighs an error by how early it is accepted: an error at confidence rank r (of n points) adds about ln(n/r)/n to it. The unflagged points are accepted first, so their errors weigh most. At k = 3:

  | | Diverse | Evenly spaced to next drop | Random in 25 epochs |
  |---|---|---|---|
  | CIFAR-10: unflagged points (their error rate) | 75.1% (4.6%) | 81.3% (4.9%) | 83.7% (5.2%) |
  | CIFAR-100 | 66.5% (23.1%) | 68.5% (23.8%) | 71.2% (25.0%) |
  | SVHN | 86.1% (1.4%) | 91.1% (1.5%) | 93.6% (1.6%) |

- **Its picks are also earlier on average.** Mean pick epoch at k = 3: 20.7 vs 26.3 for evenly spaced picks on CIFAR-10, 8.5 vs 16.9 on SVHN.

**Suspected, not isolated:** farthest-first puts more picks where the disagreement vectors change fastest, which is early in the phase.

### 3.4 Where diverse selection loses

It is worse than evenly spaced picks in every seed only for starts at epochs 0–5:
- **CIFAR-10:** R0 0%, R0 5%, R2 < 50% and R4 ≥ 70%;
- **SVHN:** R0 0%, R4 ≥ 70%, R4 ≥ 80% and R5 ≥ 90%.

The one other case is CIFAR-100's R1 m = 2 < 10% at k = 10, which starts at epoch 72.

Task 4.10 put these losses down to diverse selection picking near-random checkpoints. That holds only for R0 0%:
- **For R0 0%, the picks' J explains it.** Diverse selection takes the first checkpoints, whose J is low (k = 3: 11.9% vs 19.4% for evenly spaced picks on CIFAR-10, 16.2% vs 23.9% on SVHN).
- **For the other early starts, J doesn't explain it.** The diverse picks' J is within 2.5 points of the evenly spaced picks', and higher in 9 of the 14 cases (SVHN R4 ≥ 70%, k = 3: 49.2% vs 47.0%), yet diverse selection loses in every seed.
- **What these cases share is where the picks fall:** within about 2 epochs of the start (mean pick epoch 0.2–7.1), against a mean pick epoch of 12.4–14.9 for evenly spaced picks.

**Suspected, not isolated:** right after an early start the disagreement vectors still change fast, so farthest-first spends its picks there, on checkpoints that differ mostly on points the final model gets right.

### 3.5 What this changes from Phase 1

Phase 1 (one run, augmented validation) concluded that diversity adds nothing beyond the training phase. With clean validation and 9 runs, both matter:
- **The training phase matters most, and diverse selection keeps to it by itself.** Staying before the drop is 45–62% of its advantage over the 25-epoch window on CIFAR, and 29–38% on SVHN. This part is tied to the step schedule.
- **Within the phase, where the picks go also matters.** At k = 3 and 5:
  - even spacing is another 18–46% of the advantage;
  - what farthest-first adds beyond even spacing is 20–37%. At k = 10 on CIFAR-10 it adds nothing.

## 4. SPTD with all checkpoints against Softmax Response

Exact AURC × 1000 per seed, with the difference (SPTD − SR) and its 95% paired bootstrap interval over test points:

| Dataset | Seed | SPTD, all checkpoints | SR | Difference [95% interval] | AUROC, SPTD / SR |
|---|---|---|---|---|---|
| CIFAR-10 | 42 | 17.98 | 18.68 | −0.70 [−1.52, 0.18] | 0.901 / 0.894 |
| | 43 | 18.82 | 18.62 | 0.20 [−1.14, 1.62] | 0.903 / 0.897 |
| | 44 | 17.69 | 17.95 | −0.26 [−1.55, 1.22] | 0.907 / 0.898 |
| CIFAR-100 | 42 | 144.37 | 146.00 | −1.63 [−3.77, 0.48] | 0.847 / 0.841 |
| | 43 | 147.97 | 148.41 | −0.44 [−2.48, 1.74] | 0.840 / 0.837 |
| | 44 | 147.78 | 148.70 | −0.92 [−2.71, 1.03] | 0.838 / 0.836 |
| SVHN | 42 | 4.93 | 7.41 | −2.48 [−3.42, −1.55] | 0.932 / 0.894 |
| | 43 | 5.09 | 7.47 | −2.38 [−3.42, −1.42] | 0.935 / 0.894 |
| | 44 | 5.20 | 8.05 | −2.85 [−4.02, −1.70] | 0.933 / 0.891 |

- **SVHN:** SPTD is better in every seed, beyond test noise.
- **CIFAR-100:** SPTD is lower in every seed, but every interval includes 0. Task 4.10 counted this as SPTD better; with the intervals, it is within test noise.
- **CIFAR-10:** a tie.

**Where the difference comes from:**
- **SVHN:** SPTD has the lower selective risk at every coverage from 10% to 95%. Its biggest edge is on the errors SR is confident about (SR uncertainty below that of the median point).
  - These are 6–7% of SR's errors on SVHN.
  - SPTD puts them at the 64–67th percentile of uncertainty, SR at the 26–29th. The training dynamics flag errors whose final softmax looks confident.
  - On CIFAR-10 and CIFAR-100 that difference is much smaller (44–50th vs 37–39th, and 41–42nd vs 37–38th).
- **CIFAR-10:** SR has the lower risk up to 50% coverage (at 10%: 0.03% vs 0.28%), SPTD from 75% to 95%.
  - At low coverage the difference is a handful of points. Among the 1,000 test points each score trusts most, SPTD has 1, 4 and 3 errors, SR 1, 0 and 0.
  - SPTD's are errors whose prediction never changed after the first quarter of epoch 0, so no checkpoint flags them.
- **CIFAR-100:** SR also has the lower risk at 10% coverage (0.67% vs 1.20%). From 25% to 95% the two are within 0.6 points of each other.

**Scope.**
- This is a side finding, with 3 seeds. The bootstrap covers test sampling only.
- In direction, it agrees with the paper's claim that SPTD is competitive with SR. The paper's own SR numbers, though, are affected by float32 ties (Phase 1).

## 5. What worked and what didn't, by where the rule starts

The verdicts against R0 10% (diverse selection, test AURC) sort by where each rule starts relative to the onset and the drops. Per seed, with every k, they are in the last table of `deep_analysis.txt`.

| Where the start falls | Rules (start epoch) | Against R0 10% at k = 3 / 5 / 10 | Why (section) |
|---|---|---|---|
| The first checkpoint | R0 0% (0), every dataset | Worse beyond noise at k = 3 and 5 everywhere, and at k = 10 on CIFAR-10 | J is lowest there (1.1, 3.4) |
| Before J has risen, CIFAR-10 | R4 ≥ 70% (2.4–2.6) | Worse at every k; beyond noise at k = 10 | FPR still 28% at epoch 2 (2.6) |
| SVHN, phase 1 | Every R1–R5 setting (0.5–10.7) | Tie, or better within noise, at k = 3 and 5. At k = 10, four settings are worse, within noise | J near its maximum from epoch 1 (2.6) |
| Soon after the onset, CIFAR-10 | R0 5%, R1 < 20%, R2 < 50%, R4 ≥ 80%, R5 ≥ 90% (4.1–9.2) | Tie at k = 3 and 5; worse at k = 10, within noise | Not isolated |
| Mid-phase 1, CIFAR-10 | R1 < 15%, R2 < 25%, R3, R5 ≥ 95% (9.8–18.8), R0 20% | Tie at every k. R1 m = 3 < 15% is worse at k = 3, within noise | The same region as R0 10% (1.3) |
| Phase 1, CIFAR-100 | R0 5% (5); R5 ≥ 90% (17.2–17.8), R0 20% | R0 5% ties. The other two are worse at k = 3 and 5, within noise, and tie at k = 10 | Start curve flat at 5–10, rising slowly after (2.4) |
| Late phase 1, SVHN | R0 20% | Worse; beyond noise at k = 3 and 10 | SVHN's useful region is early; J falls through phase 1 (1.1) |
| Just before the first drop, CIFAR-10 | R4 ≥ 90% (23.4–25.1) | Worse at every k, within noise | Few checkpoints left before the drop; one seed starts after it (1.3) |
| After a drop | R6 and R0 30% everywhere. CIFAR-10: R1 < 10%, R1 < 5%, R5 ≥ 98%. CIFAR-100: every R1–R4 setting, R5 ≥ 95% and ≥ 98% | Worse beyond noise at every k | The staircase (1.2) |

- **What worked: starting between the onset and the late part of phase 1.** Every rule that did tied with R0 10%; none beat it beyond test noise (section 6).
  - R0 10% itself worked in these runs because epoch 10 falls in that window on all three datasets: after the onset (1–8) and well before the first drop.
  - That depends on the schedule: nothing here says 10% would work with another schedule or training length.
- **What didn't: starting after a learning-rate drop, and starting at the first checkpoint.** After a drop is where every R1–R4 setting on CIFAR-100 starts, and the low thresholds on CIFAR-10. Starts a little early or late within phase 1 cost a little, mostly within noise.
- **Choosing a rule's setting on validation worked (S2).** Validation ranks the starts the way test does: Spearman 0.90–0.98 across starts 0–60, in all 27 combinations of dataset, k and seed.
  - At k = 3, the best start on validation is the best start on test in all 3 CIFAR-10 seeds, and within 3 epochs elsewhere.
  - This is what the clean validation set (task 2.2) bought. Phase 1's augmented validation had chosen a 40% start that did worse than random.
- **Diverse selection beat picks spread over the whole run (S6).** Picks over the whole run fall mostly in later phases, where SPTD on one epoch is 1.24–2.27× worse.

## 6. Which rule verdicts exceed test-sampling noise (task 4.8)

`results_vs_expectations.md` calls a rule better (worse) than R0 10% when its test AURC is lower (higher) in all 3 seeds. Here, each seed also gets a 95% paired bootstrap interval for the difference. "Beyond noise" means the interval excludes 0 in every seed, a strict criterion. Counts cover the rules that start in every seed.

| | CIFAR-10 k = 3 / 5 / 10 | CIFAR-100 | SVHN |
|---|---|---|---|
| Better in every seed | 0 / 0 / 0 | 0 / 0 / 0 | 6 / 4 / 0 |
| … beyond noise in every seed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Worse in every seed | 11 / 10 / 16 | 19 / 19 / 17 | 4 / 4 / 8 |
| … beyond noise in every seed | 8 / 8 / 9 | 17 / 17 / 16 | 4 / 3 / 3 |

- **No rule beats R0 10% beyond test noise in every seed, on any dataset or k.** Each of the six SVHN rules that are better in every seed at k = 3 has at least one seed whose interval includes 0. In these runs, the detection rules at best tie with the fixed 10% start.
- **Most "worse" verdicts hold up** (85 of 108), especially on CIFAR-100. The ones that don't are the "within noise" cases of section 5.
- **S5's ranking** (R5 ≥ 95% first by mean rank) shouldn't be read as R5 ≥ 95% being better than R0 10%. It ties on CIFAR-10 and SVHN (better in every seed at k = 5 on SVHN, within noise) and is worse beyond noise on CIFAR-100.

**What the intervals cover:** test-set sampling within one trained model. The 3 seeds cover training randomness.

## 7. Limits of these conclusions

- **One setup.** One architecture (ResNet-18), one optimizer and schedule (SGD, steps at 25, 50 and 75), 100 epochs, 3 seeds, 3 datasets. The staircase and the end of the useful region are tied to the step schedule, and we didn't run another one.
- **J is a summary of single checkpoints.** SPTD combines several checkpoints with weights. The rank correlation shows that J explains how the start curve is ordered; it is not a model of the AURC, and section 3.4 shows cases it doesn't explain.
- **The diagnostics use labels.** They explain results; they can't select checkpoints.
- **The datasets differ in more than difficulty.** For example, SVHN is trained with random crops and rotations, CIFAR with random crops and flips. "More errors and more contested points" is the most direct explanation of CIFAR-100's behaviour in our data, not an isolated cause.
- **Not tested:** whether a label-free rule can track the onset (section 2.7), and whether the learning-rate drops cause the steps (a run with another schedule would show it).

## 8. Predictions for the Phase 5 runs, from this analysis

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
- **What P2 expects:** the rules that start at epochs 0–2 on GTSRB lose to R0 10% at k = 3, because there "diverse selection picks near-random checkpoints". That reading came from task 4.10.
- **What this analysis shows:** the reading holds only for R0 0%, which starts at the first checkpoint. On SVHN, R4 ≥ 70% and ≥ 80% start half-way through epoch 0 and tie with R0 10% at k = 3 and 5, because their picks' J is already near its maximum (section 2.6). So whether P2 holds depends on how fast J rises on GTSRB, not on the start epoch alone.
- **What we do:** P2 stays as written and is checked as written.
