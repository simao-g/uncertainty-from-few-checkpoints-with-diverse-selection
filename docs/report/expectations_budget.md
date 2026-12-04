# Expectations for the budget sweep: how many diverse checkpoints does SPTD need? (task 7.1)

*Written on 2026-12-04, before any subset of more than 10 checkpoints was scored on these runs (only SPTD with all of them was); the sweep's script doesn't exist yet. Once committed, this document is not edited: the verdicts go in `results_vs_expectations_budget.md` (task 7.3).*

**The question.** This is the project's starting question. Can SPTD with a few checkpoints chosen for diversity get results close to SPTD with all of them? At test time it would then need k + 1 forward passes per input instead of T (600–1,100 here), and k + 1 stored models instead of T. So far the study compared k = 3, 5 and 10 only.

**What counts as a few.** The goal is very few checkpoints: 20 or fewer, and 50 at most, which is 2–8% of T here. The grid goes on to 400 only to show where the curves meet all checkpoints. A selection that gets close to all checkpoints only at 100–400 checkpoints, between a tenth and two thirds of the run, does not answer the question with a yes.

**What selection still costs.** Choosing the checkpoints needs every checkpoint's validation predictions, recorded during training, and so do rules R1–R5. The saving comes after training.

## 1. Design, fixed before the results

- **Runs:** the 15 runs of Phases 4 and 5 (CIFAR-10, CIFAR-100, SVHN, FashionMNIST and GTSRB; seeds 42–44). Stanford Cars and Food-101 get the same sweep later, with expectations of their own.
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

## 2. What we know before the sweep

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

**Phase 1, the only evidence above k = 10.** On the old seed-42 CIFAR-10 run of Phase 1, evenly spaced checkpoints over the run scored 2.16 times all checkpoints at k = 10, 1.79 at 20, 1.27 at 50, 1.21 at 100, 1.08 at 200 and 1.03 at 400 (`notebooks/diverse_checkpoint_selection.ipynb`, section 8i). They needed about 200 of the 800 checkpoints to come within 10%.

**The paper** reports "favorable coverage/error trade-offs between 25 and 50 checkpoints" and that "even sub-sampling 10 intermediate models is sufficient for SOTA selective classification" (Sec. 4.1, Fig. 6). It varies how often checkpoints are taken, so its checkpoints are evenly spaced, like selection 3.

**What SPTD with all checkpoints rests on, on GTSRB.** With κ = 3, the second half of training holds 94% of SPTD's weight, and the first 10% of checkpoints 0.01%. On GTSRB, single checkpoints separate errors best in epochs 0–4 (test J of 18–38%, against a median of 5–7% per seed after epoch 10), and those epochs hold 0.0006% of the weight. Yet SPTD with all checkpoints has a test AURC of 4.1 (×1000), while 10 diverse picks after epoch 10 score 31.6, not far from a random ranking (whose AURC is about the test error, 37–43). Two explanations fit:
- the many late checkpoints, each weak, rank well together;
- the first epochs do most of the ranking. AURC depends only on the order of the scores, so even a weight of 0.0006% orders the points that no late checkpoint flags. With equal weights on epochs 0–4 alone, SPTD scores 4.2–5.3 (report section 8.7), close to the 3.7–4.4 of all checkpoints.

The sweep tells them apart (B7).

**Ties.** k checkpoints give at most 2^k distinct scores. At k = 3, diverse selection after R0 10% leaves 72, 45, 93, 89 and 99% of test points at score 0 (CIFAR-10, CIFAR-100, SVHN, FashionMNIST, GTSRB), against 5.6, 0.0, 7.7, 55.1 and 24.1% for all checkpoints.

## 3. Expectations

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

## 4. What would change the story

- **If diverse selection gets within 10% of all checkpoints with 20 or fewer on most datasets (50 at most),** the answer to the starting question is yes, and it becomes the report's headline. We expect this only on CIFAR-100, and on GTSRB from the R4 ≥ 70% start with up to 50 (B2).
- **If it takes 100–400, about as many as evenly spaced picks,** diversity pays off only at small budgets, where no selection gets close to all checkpoints. Then the answer is no: a few checkpoints don't replace all of them, and SR is the cheap alternative except on SVHN.
- **If evenly spaced picks overtake diverse selection at large k,** farthest-first's preference for early checkpoints (the farthest from T − 2) works against SPTD's weights, which favour late ones.
- **If the start stops mattering at large k, GTSRB included,** detecting the initial stage matters only for small budgets.
- **If B7 holds on GTSRB,** SPTD's ranking there comes from the first epochs, whose weight is almost zero. A selection must then keep them, as R4 ≥ 70% does, and choosing checkpoints for their weight would be the wrong idea.

## 5. Where each expectation is checked

- `experiments/analysis/budget_sweep.py`, written after this document is committed (task 7.2). It writes `output/budget_sweep.csv` (one row per run, selection and k), `output/budget_sweep.txt` (the numbers behind B1–B7) and `output/figures/budget_curve.png` (test AURC over that of all checkpoints against k, log scale, with SR as a reference line).
- Verdicts: `docs/report/results_vs_expectations_budget.md` (task 7.3).
