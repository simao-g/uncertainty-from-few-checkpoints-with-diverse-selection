# Results vs expectations, task 5.3: Stanford Cars and Food-101

This document compares the six runs of task 5.3 (Stanford Cars and Food-101; seeds 42–44; 100 epochs) with expectations N1–N8 in `docs/report/expectations_cars_food.md`. Those were committed in 5c8db01 on 2026-12-05 at 02:25 UTC; the first of the six runs finished at 03:55 UTC. The analysis code was committed in df0f7f8 at 22:46 UTC and pushed. The predictions reached the analysis machine at 22:49 UTC, and the scripts wrote their outputs between 22:52 and 23:10 UTC. The expectations are not edited; where we were wrong, this document says so.

- **Numbers,** all in `experiments/analysis/output/`:
  - `check_expectations_cars_food.txt`: N1, N5, N6;
  - `budget_sweep.txt`: N2–N5, N7 (a) and (b), N8; figure `figures/budget_curve.png`;
  - `budget_posthoc.txt`, checks 1–3, 6 and 7: floors, spans of training, flagged errors, N7 (c);
  - `deep_analysis_cars_food.txt` and `cars_food_posthoc.txt`: the diagnostics of section 9 and of the Stanford Cars section, all post hoc.
- **Changes to the code after the results arrived.**
  - `check_expectations.py` stopped with an error on its first run. On Food-101, the rule R4 ≥ 90% fires only at the last checkpoint, in every seed, and so does R2 < 50% of peak on Stanford Cars seed 43. That leaves diverse selection nothing to pick, and no rule did this on the 15 earlier runs. We changed two lines so that H3's statistics on where diverse selection picks skip those rows. No verdict below uses H3.
  - `cars_food_posthoc.py` is new. It prints the checks of section 9 and of the Stanford Cars section, which we chose after seeing the results.
  - Nothing changed for the 15 earlier runs. The five reports of Phases 4–5 are byte-identical. Every row the tables had before is unchanged, and `budget_sweep.txt` and `budget_posthoc.txt` only gained lines, apart from the two header lines of `budget_sweep.txt`. The new rows are the two datasets and the anchored selections that df0f7f8 added.
- **Units:** the ratio of test AURC to that of SPTD with all checkpoints in the same run (1.00 = as good as all checkpoints). Means over the 3 seeds unless stated otherwise.
- **Criteria** (expectations, section 1):
  - **close:** within 10% of all checkpoints in every seed; k\* is the smallest budget where a selection gets there;
  - A is **better (worse)** than B if its AURC is lower (higher) in every seed. **Beyond noise** adds that the 95% paired bootstrap interval of the difference excludes 0 in every seed.
- **A verdict we added after seeing the results: not testable.** The expectations didn't plan for a run that doesn't learn, and Stanford Cars' runs didn't (next section). On Stanford Cars we give the numbers, but count no verdict for any expectation about SPTD's AURC.
- **Scope:** every statement is about these runs. That means ResNet-18 trained from scratch for 100 epochs, learning rate 0.01 halved after epochs 25, 50 and 75, and 3 seeds.

![Test AURC with k checkpoints over that of all checkpoints](../../experiments/analysis/output/figures/budget_curve.png)

## The answer to the starting question

**Can a few diverse checkpoints get SPTD within 10% of all of them? On Food-101, no.**

| Food-101 (T = 1,100) | k = 10 | k = 20 | k = 50 | k\* |
|---|---|---|---|---|
| diverse after R0 10% | 1.31 | 1.24 | 1.19 | not reached by k = 400 (1.11) |
| diverse after R4 ≥ 70% | 1.30 | 1.19 | 1.12 | 100 |
| evenly spaced over the run | 1.25 | **1.13** | **1.06** | 50 |
| evenly spaced after R0 10% | **1.23** | **1.13** | **1.06** | **30** |
| diverse after R0 10% + anchors | 1.29 | 1.23 | 1.18 | not reached |
| diverse after R4 ≥ 70% + anchors | 1.25 | 1.16 | 1.10 | 100 |
| SR (one forward pass) | 1.00 / 1.03 / 1.06 per seed | | | |

- **No selection of 20 or fewer gets within 10%.** With 50, only evenly spaced picks do: after the 10% start from k = 30, over the whole run from k = 50.
- **From k = 10 on, evenly spaced picks do better than diverse ones.** They beat diverse after R0 10% beyond noise (B3, B4), and one of the two evenly spaced selections has the lowest mean ratio of all six at every k from 10 to 50. Diverse selection does better only at k = 3 and 5, where every selection is at 1.38 or more. Food-101 is the first of our datasets where the best selection at k = 10, 20 and 50 is not a diverse one.
- **SR is as good or better.** With one forward pass, SR is within 6% of SPTD with all checkpoints. Every selection of 20 or fewer is worse than it, beyond noise.
- **Our answer before the runs was "yes on both".** On Food-101 it is no. Section 5 of the expectations said what that would mean: "CIFAR-100's result doesn't carry over. Then either the explanation in report section 8 is incomplete, or the change of model and augmentation matters." Section 9 below finds, post hoc, that the explanation is incomplete. The model and augmentation may matter too.
- **Stanford Cars can't answer the question.** Its final model is wrong on 95–96% of the test points.

## Summary

| Expectation | Food-101 | Stanford Cars |
|---|---|---|
| N1. Accuracy below the paper's | confirmed | confirmed |
| N1. Accuracy in the predicted range | confirmed (65–80%) | refuted (25–65% expected; 3.6–5.0% observed) |
| N2. The 10% start loses nothing | confirmed | not testable |
| N2. Why: after epoch 10, at least 98% of the errors are flagged | confirmed | refuted |
| N3. Diverse after R0 10% within 10% with k ≤ 20 | **refuted** | not testable |
| N3. Mechanism: at k = 10, at least 95% of the errors are flagged | confirmed | refuted |
| N3. Evenly spaced over the run needs more checkpoints | refuted | not testable |
| N4. Diverse beats evenly spaced after R0 10% at every k ≤ 20 | refuted | not testable |
| N4. Diverse beats evenly spaced over the run at every k ≤ 20 | refuted | not testable |
| N5. R4 ≥ 70% starts at epoch 25 or later (Stanford Cars: 50 or later) | confirmed | refuted |
| N5. Diverse after R4 ≥ 70% worse than after R0 10% at every k ≤ 20 | refuted | not testable |
| N5. R4 ≥ 70%'s floor above 1.05 | refuted | not testable |
| N6. Section 8.8's rules within 25% of the best start (Food-101: yes; Stanford Cars: no) | confirmed | not testable |
| N7 (a). The anchors cost at most 5% | confirmed | not testable |
| N7 (b). Gains where the start loses information | confirmed (only its "no change" side could be tested) | not testable |
| N7 (c). The start matters less (the main test) | refuted | not testable |
| N8. No selection beats SR at k ≤ 20 | confirmed | no prediction |
| **Total** | **10 confirmed, 7 refuted** | **1 confirmed, 4 refuted, 11 not testable** |

**What we got right on Food-101:**
- its accuracy;
- that cutting the first 10% of training costs nothing, and that the checkpoints after it, and 10 diverse ones, flag nearly every error;
- where the label-free rule starts;
- that section 8.8's two rules land near the best start;
- that SR, with one forward pass, is at least as good as any small budget;
- that the anchors cost nothing.

**What we got wrong on Food-101:**
- **The starting question:** a few diverse checkpoints don't get close (N3).
- **Diversity at small budgets:** it pays only at k ≤ 5, and costs from k = 10 (N4).
- **The later, label-free start:** it doesn't cost; it helps from k = 15 (N5).
- **The anchors:** they don't make the start matter less, because on Food-101 the start hardly matters (N7 c).

**The common thread (section 9, post hoc):** we extrapolated from CIFAR-100, where the checkpoints that separate errors best are in the first learning-rate phase, which is also where diverse selection picks. On Food-101, diverse selection still picks the first phase. But there the model is still leaving a start in which it puts most images in one class, and the checkpoints that separate errors best come later.

## What Stanford Cars shows

All of this section is post hoc (`cars_food_posthoc.txt`, checks 1–3, unless noted).

- **The model didn't learn in 100 epochs.** Test accuracy is 5.0%, 3.6% and 3.9% (seeds 42, 43, 44); chance is 0.5%. It was rising slowly: 1.0% at epoch 25, 1.5% at epoch 50, 4.1% at epoch 100 (means over seeds).
- **It never left the state it started in, with almost every prediction in one class.**
  - At checkpoint 1, after 51 SGD steps, every validation image is in one class. At epoch 100, 92% of the validation images (mean over seeds) and 90–92% of the test images are still in that same class.
  - The model learned something: the 8–10% of test images it puts elsewhere are 37–43% right. Those in its one class are 0.4–0.6% right.
  - It is confident while wrong: its mean top softmax probability is 0.76–0.79.
- **It isn't a mismatch between the data splits.** Validation accuracy (3.7–4.5%) matches test accuracy, and both are above chance (`check_expectations_cars_food.txt`).
- **Other datasets start the same way, and leave.** After 51 steps, CIFAR-100, SVHN and Food-101 also put 97–100% of their validation images in one class. SVHN leaves that state within its first epoch, CIFAR-100 by epoch 5, and Food-101 only by epoch 20–25, after 10,660–13,325 SGD steps at learning rate 0.01. Stanford Cars gets 1,450 steps at that rate before the first drop, and 5,800 in all.
- **A likely cause, not tested: the code's entropy term.**
  - The released code adds 0.01 times the summed entropy of each mini-batch's predictions to every method's training loss (`docs/reproducibility_notes.md`). With batches of 128, next to a mean cross-entropy, that is 1.28 times the mean entropy. Minimizing it makes predictions confident, whatever class they pick.
  - Take a model that can't tell the 196 classes apart. Cross-entropy alone is lowest when it spreads the probability evenly (5.28), and higher when it puts 90% on one class (7.54). With the entropy term, the one-class prediction has the lower loss: 8.63 against 12.03 (check 3).
  - Stanford Cars' final models are in that state. Their test cross-entropy (5.16–5.72) is about that of an even spread (5.28), but with the entropy term their loss is 56–59% of an even spread's (6.70–7.13 against 12.03).
  - The same comparison holds for Food-101 and CIFAR-100, which left the state anyway. We don't know why Stanford Cars didn't; it has 37 training images per class and the fewest SGD steps. A run without the term (`--beta-entropy 0`) would test this.
- **The paper reports 77.6% after 400 epochs** with the settings we used. Our runs are its first 100 epochs, on 90% of the training images; its other 300 epochs run at learning rates of 0.000625 and below. The paper doesn't mention pretraining, nor an entropy term for SPTD. The released code has a `--pretrained` option, which we didn't use. This is a reproduction gap to report (Appendix A).
- **With a final model this wrong, SPTD's score turns upside down.**
  - The checkpoints put mostly the same images in the same class as the final model, so 76–87% of the images in its one class get score 0. In all, 69–81% of the test points are at score 0, and 99.3–99.6% of them are errors.
  - The images the final model takes out of that class never get score 0, and the tenth of points that SPTD scores highest (the most uncertain) is 24–29% right, against 3.6–5.0% overall.
  - So SPTD's AUROC is 0.09–0.13: it ranks errors as more certain than correct predictions. SR's is 0.48–0.51 (`deep_analysis_cars_food.txt`, Q5).
- **Why the AURC-based expectations can't be tested.** SPTD with all checkpoints has an AURC of 0.989–0.994. Since no AURC exceeds 1, no score of any kind can be more than 0.6–1.1% worse.
  - So "within 10%" (N3) and "within 5%" (N2) can't fail.
  - The paired comparisons (N4, N5, N7) differ by at most 1%, between variants of a score that ranks errors as more certain than correct predictions.
- **What we can read on Stanford Cars:** the accuracy (N1), where the rules start (N5, N6), and how many errors the checkpoints flag (N2, N3). The one-class state shapes all of them.

## N1. Accuracy

| Expected | Observed | Verdict |
|---|---|---|
| Both below the paper's accuracy at full coverage (Food-101 81.1% after 200 epochs, Stanford Cars 77.6% after 400) | Food-101 73.87 / 73.81 / 74.61%; Stanford Cars 4.99 / 3.57 / 3.88% | confirmed on both |
| Food-101 at 65–80% (medium) | 73.8–74.6% | confirmed |
| Stanford Cars at 25–65% (low) | 3.6–5.0% | refuted |

- **Both are below the four datasets where a few checkpoints weren't enough (89–96%),** as N1 said.
- **On Food-101, validation accuracy is 4.8–5.7 points below test accuracy** (68.1–69.1%). That is expected: its training labels are noisy by design, validation is drawn from the training images, and its test labels were cleaned (expectations, section 1).

## N2. The 10% start loses nothing

| Expected | Observed | Verdict |
|---|---|---|
| SPTD with all checkpoints from epoch 10 on within 5% of all checkpoints, in every seed | Food-101: 0.997 / 1.000 / 1.000; differences × 1000: −0.19 [−0.63, +0.13], +0.00 [−0.03, +0.03], −0.03 [−0.09, +0.01]. Stanford Cars: 1.000 / 1.000 / 0.999, but no score can be more than 1.1% worse | Food-101: confirmed (a tie). Stanford Cars: not testable |
| Why: after epoch 10 the checkpoints still flag at least 98% of the final model's test errors | Food-101: 100.0% in every seed. Stanford Cars: 22% (17–26% per seed) | Food-101: confirmed. Stanford Cars: refuted |

On Food-101, every start we measured up to epoch 47 costs at most 2.1%: starts at epochs 0–25, and R4 ≥ 70%'s starts at epochs 43–47 (`budget_posthoc.txt`, check 1).

## N3. A few diverse checkpoints get within 10% of all of them (the starting question)

| Expected | Observed | Verdict |
|---|---|---|
| Diverse after R0 10%: k\* ≤ 20 on both (medium on Food-101, low on Stanford Cars) | Food-101: not reached by k = 400; mean ratio 1.24 at k = 20, 1.19 at k = 50, 1.11 at k = 400 (worst seed 1.11) | Food-101: **refuted** |
| Mechanism: at k = 10 its checkpoints flag at least 95% of the final model's test errors | Food-101: 99.4%. Stanford Cars: 18.4% | Food-101: confirmed, but the result didn't follow (section 9). Stanford Cars: refuted |
| Evenly spaced picks over the run need more checkpoints than diverse selection, or don't get there (medium) | Food-101: k\* = 50 (within 10% on average from k = 30) | Food-101: refuted |

On Stanford Cars, every selection is at 1.00 from k = 3; not testable.

## N4. Diversity pays at small budgets

Food-101, cell = mean ratio of diverse after R0 10% over that of the other selection. Below 1, diverse is better on average; `<` better in every seed, `>` worse in every seed, `=` neither; `*` beyond noise.

| Against | k = 3 | 5 | 10 | 15 | 20 | 50 | 400 | Verdict |
|---|---|---|---|---|---|---|---|---|
| evenly spaced after R0 10% (B4) | 0.98 < | 1.00 = | 1.06 >\* | 1.08 >\* | 1.10 >\* | 1.12 >\* | 1.10 >\* | refuted: better only at k = 3, within noise |
| evenly spaced over the run (B3) | 0.80 <\* | 0.95 <\* | 1.04 >\* | 1.08 >\* | 1.10 >\* | 1.13 >\* | 1.10 >\* | refuted: better at k = 3 and 5, worse from k = 10 |

- **On the five earlier datasets, diverse after R0 10% beat evenly spaced picks after the same start** in every seed at every k ≤ 50 on the four other than GTSRB, 28 of 28 cells (B4; expectations, N4). Food-101 reverses this from k = 10.
- **On Stanford Cars, the differences are at most 1%;** not testable.

## N5. The label-free rule starts late, and costs

| Expected | Observed | Verdict |
|---|---|---|
| R4 ≥ 70% starts at epoch 25 or later in every seed (medium) | Food-101: epochs 42.8 / 47.5 / 44.6 | Food-101: confirmed |
| On Stanford Cars, at epoch 50 or later (low) | epochs 0.5 / 0.0 / 0.5 | Stanford Cars: refuted |
| Diverse after R4 ≥ 70% worse than diverse after R0 10% in every seed at every k ≤ 20 | Food-101, ratio R4 / R0 at k = 3, 5, 10, 15, 20: 1.02 =, 1.02 >, 0.99 =, 0.97 <\*, 0.96 <\* (0.93 <\* at k = 400) | Food-101: refuted |
| The floor of R4 ≥ 70% above 1.05 (low) | Food-101: 1.010 / 1.021 / 1.012 | Food-101: refuted |

- **On Food-101, the late start is worse in every seed only at k = 5, within noise.** From k = 15 it is better beyond noise, by 3–7%. After it, the checkpoints still flag 98.9% of the final model's errors (`budget_posthoc.txt`, check 6).
- **On Stanford Cars, R4 ≥ 70% fires at the start.** At checkpoint 1 the model already puts every validation image in the class where the final model puts 92% of them, so the two agree on 91–93% of the validation images (`cars_food_posthoc.txt`, check 2). The rule measures agreement with a model that didn't learn.

## N6. Section 8.8's rules on new data

Diverse selection after the rule, in % above the lowest point of the AURC-vs-start curve (whole-epoch starts 0–60, means over seeds), at k = 3 / 5 / 10:

| Expected | Observed | Verdict |
|---|---|---|
| Food-101: both within 25% | R5 ≥ 90% of final: 7.0 / 6.8 / 3.5%; R4 ≥ 70%: 4.8 / 5.1 / 2.3% | confirmed |
| Stanford Cars: no. Both start after epoch 50, and land more than 25% above the best start at k = 3 | R5 ≥ 90% starts at epochs 81 / 70 / 74, after epoch 50 as expected; R4 ≥ 70% at 0–0.5 (N5). Distances −0.5% to 1.5% | not testable |

On Food-101, the two rules start at epochs 43–49, about 20 epochs after the lowest point of the curve (epochs 24–26 at k = 3–10). But the curve is flat there: every start from epoch 10 to 44 is within 5% of the lowest point at k = 3, 5 and 10 (`start_curve_summary.csv`).

## N7. Keeping the anchors helps, and makes the start matter less

| Expected | Observed (Food-101) | Verdict |
|---|---|---|
| (a) At k = 10, 20 and 50, the anchored version never more than 5% worse (mean over seeds) | largest ratio anchored / plain: 0.993 after R0 10%, 0.985 after R4 ≥ 70% | confirmed |
| (b) Floor above 1.10 in every seed: anchored better in every seed. Below 1.05: within 5%. In between: no prediction | both floors below 1.05 (0.997–1.000; 1.010–1.021). Ratios at k = 20 and 50: 0.99 and 0.99 after R0 10%; 0.97 and 0.99 after R4 ≥ 70% | confirmed, on the "no change" side only |
| (c) Along the start curve at k = 10 and 20: the worst start at least 10% lower with the anchors, the best at most 2% higher | k = 10: worst 1.353 → 1.316 (−2.8%), best 1.267 → 1.214 (−4.2%). k = 20: worst 1.257 → 1.244 (−1.1%), best 1.186 → 1.134 (−4.4%) | **refuted** |

- **(c) failed because Food-101's start curve is nearly flat, so the anchors had little to recover.**
  - At k = 10 the curve without them runs from 1.27 to 1.35 over starts 0–60; on CIFAR-100 it runs from 1.11 to 1.77.
  - The expectations assumed that "the curve includes late starts, with high floors, in every run". On Food-101, every floor we measured is at most 1.021: starts at epochs 0–25, and R4 ≥ 70%'s at 43–47.
- **The anchors did no harm, and helped a little.** After R4 ≥ 70% they are better in every seed, beyond noise, at every k from 5 to 400, by 1–5%. They also lower the lowest point of the start curve by 4%.
- **On the 15 earlier runs, where the anchors were chosen,** the worst start fell by 19–65% (`budget_posthoc.txt`, check 7). Section 5 of the expectations said what a failed (c) means: keeping the first checkpoints stays an observation on the runs where it was found.
- **On Stanford Cars,** every ratio is within 0.1% of 1; not testable.

## N8. SR

| Expected | Observed | Verdict |
|---|---|---|
| Food-101: no selection beats SR in every seed at k ≤ 20, as on CIFAR-100 | none does; all six are worse beyond noise at every k ≤ 20. The best of them is 1.60 times SR's AURC at k = 3 and 1.10 at k = 20 | confirmed |
| Stanford Cars: no prediction | SR's AURC is 0.92–0.94 times that of SPTD with all checkpoints; every selection is worse than SR, beyond noise, at every k | — |

- **With more checkpoints,** evenly spaced picks tie SR from k = 100, and diverse after R4 ≥ 70% from k = 200.
- **SPTD with all checkpoints against SR, on Food-101:** lower in every seed, beyond noise in two of the three. Differences × 1000: −0.02 [−1.49, +1.54], −2.33 [−3.46, −1.11], −4.06 [−5.31, −2.78]. AUROC 0.881–0.887 against SR's 0.868–0.874. On CIFAR-100, SPTD was lower in every seed, within noise.

## 9. Why diverse selection falls short on Food-101 (post hoc)

These checks use diagnostics defined for the five earlier datasets (`deep_analysis_cars_food.txt`, `budget_sweep.txt` section 9, `budget_posthoc.txt` checks 1–3), and one we added after seeing the results: the share of validation predictions in the most frequent class (`cars_food_posthoc.txt`, check 1). Reading them this way came after seeing the results.

**The start is not the problem.** On Food-101, every floor we measured is at most 1.021 (check 1). So nearly all of diverse selection's gap is the cost of keeping only k checkpoints: 1.31, 1.24 and 1.19 at k = 10, 20 and 50, over a floor of 1.00 (check 2). Evenly spaced picks after the same start pay less: 1.23, 1.13 and 1.06.

**Diverse selection picks the first learning-rate phase, on both datasets.** It starts from checkpoint T − 2 and adds, one at a time, the checkpoint whose disagreements with the final model, over the validation points, differ most from those of the checkpoints already picked. After the 10% start, those are mostly in the first phase, up to epoch 24, where predictions change fastest. Within one epoch, 63–71% of CIFAR-100's test points change prediction at epochs 10–20, and 78–87% of Food-101's.

**On CIFAR-100 that is where the useful checkpoints are; on Food-101 it isn't.**

| | CIFAR-100 | Food-101 |
|---|---|---|
| SPTD with all checkpoints of epochs 10–24 (and T − 2), ratio to all checkpoints | **1.00** | 1.29 |
| The same with epochs 25–99 | 1.07 | **1.01** |
| SPTD on one epoch's checkpoints, AURC × 1000, mean over the last 15 epochs of phases 1 / 2 / 3 / 4 | **175.8** / 219.6 / 287.3 / 320.5 | 117.4 / **99.0** / 105.7 / 120.5 |
| Best single epoch, per seed | 19, 22, 21 | 49, 48, 45 |
| J of one checkpoint (test): how well its disagreement with the final model separates errors from correct points | 39–41% at epochs 10, 15, 20 and 24; 27% at epoch 49, 8% at 99 | 22% at epoch 10, 38% at 24; 39–42% from epoch 25 to 74; 33–36% after |
| Diverse after R0 10%, share of picks in phases 1 / 2 / 3 / 4, at k = 10 | 90 / 0 / 0 / 10% | 67 / 23 / 0 / 10% |
| The same at k = 20 | 95 / 0 / 0 / 5% | 80 / 15 / 0 / 5% |
| Diverse after R0 10% at k = 20, ratio to all checkpoints | 1.05 | 1.24 |

The phase-4 share is checkpoint T − 2, which diverse selection always takes.

**Why Food-101's first phase is different: the model is still leaving its one-class start.**
- At checkpoint 1, after 51 SGD steps, CIFAR-100 and Food-101 both put 97–100% of their validation images in one class.
- CIFAR-100 leaves that state by epoch 5, before the 10% start: at epoch 10, 2.5% of its validation images are in its most frequent class. Food-101 is still leaving it then: 55% (50–60% per seed) at epoch 10, 28% at 15, 10% at 20, 5% at 25.
- Food-101 also learns later. At epoch 10 it has 29% of its final test accuracy, against CIFAR-100's 79%.
- A checkpoint that puts half the images in one class disagrees with the final model on most of them, whether the final model is right or wrong. So Food-101's first-phase checkpoints flag many correct points, and they are the farthest from the final model, which is what diverse selection looks for.

**Flagging the errors is not enough.**
- The report's explanation of CIFAR-100's success (section 8) rests on its errors: 10 diverse checkpoints flag 96% of them, and few points are left tied at score 0.
- On Food-101, 10 diverse checkpoints flag even more (99.4%), and leave fewer points at score 0 (10.7%, against CIFAR-100's 26.9%). Evenly spaced picks after the same start flag fewer (98.2%) and leave more at score 0 (18.4%), yet do better: 1.23 against 1.31 (`budget_sweep.txt`, section 9).
- What differs is the correct points. From epoch 10 to 24, one Food-101 checkpoint flags from 70% down to 37% of the points the final model gets right, against 29% down to 17% on CIFAR-100. So its disagreements separate errors from correct predictions less well.

**What it means.**
- Diverse selection finds the checkpoints whose disagreements with the final model differ most. On CIFAR-100, those also separate errors best. On Food-101, they are partly checkpoints still leaving the one-class start.
- Both readings in section 5 of the expectations hold in part. The explanation of report section 8 is incomplete: it counts the errors the picks flag, not the correct points they flag too. And these runs can't tell why Food-101 leaves its one-class start so slowly: the data, the larger model and stronger augmentation, or the entropy term (Stanford Cars section).
- Food-101's lowest start (epochs 24–26 at k = 3–10) is where it has left the one-class state. It is also the first learning-rate drop, and these runs can't separate the two.

**A later start helps, but not enough.** Diverse after R4 ≥ 70% (start at epochs 43–47) beats diverse after R0 10% from k = 15 (N5). The lowest point of the start curve at k = 20 is at epoch 41, at 1.19 (`budget_posthoc.txt`, check 7). Neither reaches evenly spaced after R0 10% (1.13 at k = 20).

## 10. What changes in the report

- **The answer** (abstract, sections 1, 7.1 and 9.1). Of the six datasets whose runs trained, a few diverse checkpoints got SPTD within 10% of all of them only on CIFAR-100. On Food-101, evenly spaced picks did better from k = 10.
- **Tables and figures:** Food-101, and Stanford Cars where it says something, in Tables 3, 6, 7, 11–13, 15 and 17. Figures 1–6, which the scripts now draw with both datasets.
- **The explanation** (section 8): section 9's findings, marked post hoc: the one-class start, and the correct points the picks flag. Report section 8.8's rules held up on Food-101 (N6).
- **Limits** (section 9.2): Stanford Cars didn't train. The model and augmentation of the two new datasets differ from the other five.
- **Appendix A:** Problem 7 (Stanford Cars' validation split); Stanford Cars' one-class state and the entropy term, as an observation; the gap between our Stanford Cars accuracy and the paper's.
