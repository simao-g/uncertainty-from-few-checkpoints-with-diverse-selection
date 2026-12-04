# Results vs expectations, Phase 7: how many diverse checkpoints SPTD needs (tasks 7.3–7.4)

This document compares the budget sweep on the 15 runs (CIFAR-10, CIFAR-100, SVHN, FashionMNIST and GTSRB; seeds 42–44) with expectations B1–B7 in `docs/report/expectations_budget.md`. They were committed in 55fe113 on 2026-12-04 at 11:45 UTC, before the sweep's script was written. The sweep wrote its tables at 11:56 UTC. The expectations are not edited; where we were wrong, this document says so.

- **Numbers:** `experiments/analysis/budget_sweep.py` prints them to `output/budget_sweep.txt` (tables: `budget_sweep.csv`, `budget_bootstrap.csv`; figure: `output/figures/budget_curve.png`). The post hoc checks, marked in section 9, are printed by `budget_posthoc.py` to `output/budget_posthoc.txt` (table: `budget_floor.csv`).
- **Same method as the rest of the study:** the sweep reproduces the 210 matching rows of `results.csv`. These are the four selections at k = 3, 5 and 10, with the same picks, and the two references, all with AURC equal to within 10⁻¹². The script stops if any row differs.
- **Units:** the ratio of test AURC to that of SPTD with all checkpoints in the same run (1.00 = as good as all checkpoints). Means over the 3 seeds unless stated otherwise.
- **Criteria** (fixed in `expectations_budget.md`):
  - **close to all checkpoints:** within 10% in every seed. **k\*** is the smallest budget of the grid where a selection gets there;
  - **a few:** 20 checkpoints or fewer, 50 at most, out of T = 600–1,100;
  - A is **better (worse)** than B if its AURC is lower (higher) in every seed; otherwise they **tie**. **Beyond noise** adds that the 95% paired bootstrap interval of the difference excludes 0 in every seed.
- **Scope:** every statement is about these runs: ResNet-18, 100 epochs, learning rate 0.01 halved after epochs 25, 50 and 75, 3 seeds. None is a claim about diverse selection or SPTD in general.

![Test AURC with k checkpoints over that of all checkpoints](../../experiments/analysis/output/figures/budget_curve.png)

## The answer to the starting question

**Can a few diverse checkpoints get SPTD close to all of them? In these runs, only on CIFAR-100.**
- **CIFAR-100:** 15 of the 800 checkpoints, chosen by diversity after the 10% start, come within 8% of all checkpoints in every seed. At test time that is 16 forward passes per input (with the final model) instead of 800. Choosing the 15 still needs every checkpoint's validation predictions, recorded during training.
- **The other four datasets:** no selection of 50 or fewer gets within 10% in every seed, or on average. Only one seed does: GTSRB seed 44, from k = 15.

| Dataset | T | Best at k = 20 | Best at k = 50 | First k within 10% (any selection) | SR (1 forward pass) |
|---|---|---|---|---|---|
| CIFAR-10 | 800 | 1.42 (diverse after R0 10%) | 1.23 (diverse after R0 10%) | 200 | 1.01 |
| CIFAR-100 | 800 | 1.05 (diverse after R0 10%) | 1.01 (diverse after R0 10%) | 15 | 1.01 |
| SVHN | 1,100 | 1.54 (diverse after R4 ≥ 70%) | 1.26 (diverse after R4 ≥ 70%) | 400 | 1.51 |
| FashionMNIST | 900 | 1.42 (diverse after R4 ≥ 70%) | 1.16 (diverse after R4 ≥ 70%) | 200 | 1.10 |
| GTSRB | 600 | 1.17 (diverse after R4 ≥ 70%) | 1.13 (diverse after R4 ≥ 70%) | not reached by 400 | 0.62 |

- **Diversity is the best of the four ways we tried to use a small budget.** At every k ≤ 50, the selection with the lowest mean ratio on each dataset is a diverse one.
- **But SR, with one forward pass, is as good or better at k ≤ 50 on four of the five datasets.** Only on SVHN do 50 diverse checkpoints beat it in every seed (beyond noise from k = 100 or 200).
- **Why it falls short (section 9, post hoc):** the gap has two parts.
  - **The start sets a floor.** SPTD with all checkpoints after the start is about as good as any selection after it gets: in these runs, none got more than 3% below it. Cutting the first 10% of training makes SPTD 15–23% worse on SVHN and FashionMNIST, and 6.3–6.8 times worse on GTSRB.
  - **Keeping only k checkpoints after the start** costs the rest. At k = 20, after the 10% start, it costs a factor of 1.04 on CIFAR-100 and 1.34–1.37 on CIFAR-10, SVHN and FashionMNIST.

## Summary

Counted from the verdicts in sections 1–7:

| Expectation | Confirmed | Partly | Refuted |
|---|---|---|---|
| B1. More checkpoints help | 1 | 1 | 0 |
| B2. How many it takes (14 predicted cells, and our answer before the sweep) | 10 | 1 | 4 |
| B3. Diverse selection against evenly spaced picks over the run | 0 | 3 | 0 |
| B4. Diversity at the same start | 1 | 0 | 0 |
| B5. The start and the budget | 1 | 1 | 0 |
| B6. Against SR | 3 | 2 | 0 |
| B7. Skipping the first 10% at full budget | 1 | 2 | 0 |
| **Total** | **17** | **10** | **4** |

**What we got right:** the answer ("mostly no"), the ranking of the selections at small k, the role of SR, and GTSRB's dependence on its first epochs.

**What we got wrong:** we expected the start to matter less as k grows.
- It matters more on SVHN and FashionMNIST, and as much on GTSRB (B5).
- Three of the four refuted cells of B2 come from that. The fourth went the other way (section 2).
- Our explanation, post hoc: the first checkpoints carry information that SPTD uses even though their weight is almost 0 (B7, section 9).

## 1. B1: more checkpoints help

| Expected | Observed | Verdict |
|---|---|---|
| For every selection on every dataset, lower at k = 400 than at k = 10 (high; medium after the 10% start on GTSRB) | Lower for all 20 curves. After the 10% start on GTSRB, only from 7.67 to 6.64 (diverse) and from 7.78 to 6.55 (evenly spaced) | Confirmed |
| Lower at each budget than at the one before (medium) | 176 of 180 steps. The four exceptions are the last step, 200 → 400, for the two diverse selections on CIFAR-100 (+1.1% each) and FashionMNIST (+0.4% and +1.4%). All four are within 2% of their start's floor at k = 200 and 400 (section 9.1) | Partly |

## 2. B2: how many checkpoints it takes

k\* = the smallest budget within 10% of all checkpoints in every seed. In every case where it was reached, the curve stayed within 10% at every larger budget.

| Dataset | Diverse after R0 10%: expected → observed | Diverse after R4 ≥ 70% | Evenly spaced over the run |
|---|---|---|---|
| CIFAR-10 | 100–200 → **200** ✓ | not reached → **200** ✗ | 200 → **200** ✓ |
| CIFAR-100 | 15–20 → **15** ✓ | 50–100 → **100** ✓ | 30–50 → **30** ✓ |
| SVHN | 200–400 → **not reached** ✗ | 400 → **400** ✓ | 400 → **400** ✓ |
| FashionMNIST | 200–400 → **not reached** ✗ | 200–400 → **200** ✓ | not reached → **not reached** ✓ |
| GTSRB | above 50 → **not reached** ✓ | 20–50 → **not reached** ✗ | no prediction → not reached |

- **10 of 14 predicted cells confirmed, 4 refuted.**
- **Three misses are curves that stopped above 1.10:**
  - diverse after R0 10% stops at 1.17 on SVHN (1.23 in the worst seed) and at 1.18 on FashionMNIST;
  - diverse after R4 ≥ 70% stops at 1.11 on GTSRB (1.21 in seed 43).

  We extrapolated the pace from k = 5 to 10, which assumed every curve heads to 1.00. Each one stops at about the floor its start sets (section 9.1).
- **The fourth miss went the other way.** On CIFAR-10, diverse after R4 ≥ 70% gets there at k = 200 (1.05 in the worst seed), where we predicted it wouldn't by 400.
  - Its pace picked up. Per doubling of k, its excess over all checkpoints shrank by a factor of 0.73 from k = 5 to 10 (the pace we extrapolated), 0.76 from 10 to 20, 0.46 from 50 to 100, and 0.26 from 100 to 200.
  - Meanwhile its picks moved later in training: the median pick is at epoch 3.8 at k = 20, 5.5 at 50, 9.0 at 100 and 16.0 at 200.
- **Our answer before the sweep** ("mostly no; with 20 or fewer, only CIFAR-100; with up to 50, also GTSRB from the R4 ≥ 70% start; elsewhere 100–400, about as many as evenly spaced picks"): **partly**.
  - Right on the answer and on CIFAR-100.
  - Wrong on GTSRB at k ≤ 50 (1.13, 1.21 in the worst seed).
  - Wrong on diverse selection after the 10% start on SVHN and FashionMNIST, which never gets there.

## 3. B3: diverse selection against evenly spaced picks over the run

Cells: mean ratio of diverse after R0 10% over that of evenly spaced picks over the run. **<** better in every seed, **>** worse in every seed, **=** tie, **\*** beyond noise.

| k | 3 | 5 | 10 | 15 | 20 | 30 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 0.65<\* | 0.75<\* | 0.82<\* | 0.88<\* | 0.94< | 0.93< | 0.98= | 1.05> | 1.01= | 1.03> |
| CIFAR-100 | 0.70<\* | 0.80<\* | 0.87<\* | 0.91<\* | 0.91<\* | 0.95<\* | 0.96<\* | 0.96<\* | 0.97<\* | 0.99< |
| SVHN | 0.60<\* | 0.70<\* | 0.77<\* | 0.83<\* | 0.86<\* | 0.93< | 0.93< | 1.03> | 1.05> | 1.13> |
| FashionMNIST | 0.59<\* | 0.59<\* | 0.59<\* | 0.59<\* | 0.61<\* | 0.66<\* | 0.74<\* | 0.79<\* | 0.92< | 1.03= |
| GTSRB | 0.93<\* | 0.94<\* | 0.97< | 0.99= | 1.04> | 1.16>\* | 1.49>\* | 2.25>\* | 3.62>\* | 5.79>\* |

| Expected | Observed | Verdict |
|---|---|---|
| Diverse better in every seed at every k ≤ 50 on CIFAR-10, CIFAR-100, SVHN and FashionMNIST (medium) | 27 of 28 cells, 23 beyond noise. The exception is a tie on CIFAR-10 at k = 50 (0.98) | Partly |
| Its advantage shrinks with k on CIFAR-10, CIFAR-100 and SVHN; within 5% at k = 200 (low) | It shrinks on all three, and reverses on CIFAR-10 (worse in every seed at k = 100 and 400) and SVHN (worse from k = 100). At k = 200 it is within 5% on CIFAR-10 (0.7%) and CIFAR-100 (2.7%), not on SVHN (5.5% worse) | Partly |
| Where both reach k\*, diverse needs no more checkpoints | Where both get there, yes: 200 and 200 on CIFAR-10, 15 against 30 on CIFAR-100. But on SVHN only evenly spaced picks get there (at 400), which goes against what this expectation meant | Partly |

**On GTSRB** (no prediction), evenly spaced picks overtake diverse selection from k = 20, and beyond noise from k = 30.
- Their picks include checkpoints of the first 10 epochs, which the 10% start cuts, and which hold most of GTSRB's ranking (sections 7 and 9.5).
- The more picks, the more of them fall there.

## 4. B4: diversity at the same start

| Expected | Observed | Verdict |
|---|---|---|
| Diverse after R0 10% better than evenly spaced after R0 10% in every seed at every k ≤ 50, on the four datasets other than GTSRB (medium) | 28 of 28 cells, 27 beyond noise. The advantage is 8–18% on CIFAR-10, 6–12% on CIFAR-100, 12–18% on SVHN and 20–44% on FashionMNIST. It continues at k = 100–400: never worse, and one tie | Confirmed |

**On GTSRB** (no prediction), the two stay within 3% of each other at every k. Both start after the epochs that matter there.

## 5. B5: the start and the budget

Cells: mean ratio of diverse after R4 ≥ 70% over that of diverse after R0 10%, with the same symbols.

| k | 3 | 5 | 10 | 15 | 20 | 30 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 1.04> | 1.10> | 1.17>\* | 1.19>\* | 1.21>\* | 1.18>\* | 1.13>\* | 1.01= | 1.00= | 0.97< |
| CIFAR-100 | 1.14>\* | 1.16>\* | 1.16>\* | 1.15>\* | 1.14>\* | 1.12>\* | 1.11>\* | 1.08>\* | 1.07>\* | 1.07>\* |
| SVHN | 0.95= | 1.02= | 1.03> | 0.99< | 0.97< | 0.96< | 0.91< | 0.88<\* | 0.89<\* | 0.88<\* |
| FashionMNIST | 0.89< | 0.88< | 0.92< | 0.92< | 0.90< | 0.89< | 0.89< | 0.90< | 0.84<\* | 0.84<\* |
| GTSRB | 0.41<\* | 0.29<\* | 0.19<\* | 0.16<\* | 0.16<\* | 0.15<\* | 0.16<\* | 0.16<\* | 0.16<\* | 0.17<\* |

| Expected | Observed | Verdict |
|---|---|---|
| On GTSRB, R4 ≥ 70% better than R0 10% in every seed at every k ≤ 50 (high), and at 100–400 (medium) | Better beyond noise at all 10 budgets, by 59–85% | Confirmed |
| On the other four, the gap between the starts smaller at k = 400 than at k = 10 (medium) | As expected on the CIFARs: R4 ≥ 70% goes from 17% worse to 3% better on CIFAR-10, and from 16% to 7% worse on CIFAR-100. The opposite on SVHN, from 3% worse to 12% better, and on FashionMNIST, from 8% to 16% better, beyond noise at the largest budgets | Partly: confirmed on the CIFARs, refuted on SVHN and FashionMNIST |

**The gap on CIFAR-10 in between** (no prediction): it peaked at 21% at k = 20, then closed by k = 100.

**The start matters more at large k on SVHN and FashionMNIST.** R4 ≥ 70% starts in epoch 0 there. The 10% start's floor (1.19 and 1.18) stays at every budget (section 9.1).

## 6. B6: against SR

SR's test AURC per seed, as a ratio to all checkpoints: 0.99–1.04 (CIFAR-10), 1.003–1.011 (CIFAR-100), 1.47–1.55 (SVHN), 1.07–1.14 (FashionMNIST), 0.59–0.64 (GTSRB). Full tables: sections 7a–7d of `budget_sweep.txt`.

| Expected | Observed | Verdict |
|---|---|---|
| GTSRB: no selection beats SR in every seed at any k (high) | Every selection is worse beyond noise at every k. The closest is 1.8 times SR (diverse after R4 ≥ 70% at k = 400) | Confirmed |
| CIFAR-10: none beats SR in every seed at any k (medium) | None does. The closest are ties: diverse after R4 ≥ 70% at k = 400 (0.99), and evenly spaced picks over the run at 200–400 | Confirmed |
| CIFAR-100: none beats SR in every seed at k ≤ 50 (medium); no prediction above | None does at k ≤ 50; diverse after R0 10% ties with SR at k = 50 (1.00). Above 50, it is better in every seed at k = 200 (0.98–0.99, against SR's 1.003–1.011) and 400, not beyond noise | Confirmed |
| SVHN: diverse after R0 10% beats SR in every seed at k ≥ 50 (medium); about level at k = 20 | Better in every seed at 50 and 100, and beyond noise at 200 and 400. But at k = 20 it is worse in every seed, by 0.4–9% (not beyond noise), so not level by our criterion. It is level at k = 30 | Partly |
| FashionMNIST: no selection beats SR in every seed at k ≤ 100 (medium); diverse after R0 10% does at k = 400 (low) | None does at k ≤ 100; diverse after R4 ≥ 70% ties at 50 and 100. At k = 400, diverse after R0 10% is worse in every seed (1.15–1.20, against SR's 1.07–1.14): it stays at its floor (section 9.1). Diverse after R4 ≥ 70% beats SR beyond noise at 200 and 400 | Partly |

## 7. B7: skipping the first 10% at full budget

SPTD with all checkpoints from the 10% start on, as a ratio to all checkpoints, per seed:

| Dataset | Ratio per seed | Verdict against all checkpoints | Test errors with a nonzero score: all → after the start | Test points at score 0: all → after the start |
|---|---|---|---|---|
| CIFAR-10 | 1.051 / 1.029 / 1.022 | worse in every seed, not beyond noise | 99.8% → 98.1% | 5.6% → 41.9% |
| CIFAR-100 | 1.002 / 1.010 / 1.006 | worse in every seed, not beyond noise | 100.0% → 99.5% | 0.0% → 12.2% |
| SVHN | 1.227 / 1.183 / 1.151 | worse beyond noise | 99.5% → 91.8% | 7.7% → 77.3% |
| FashionMNIST | 1.203 / 1.151 / 1.198 | worse beyond noise | 96.9% → 93.0% | 55.1% → 69.1% |
| GTSRB | 6.813 / 6.484 / 6.276 | worse beyond noise | 99.3% → 35.0% | 24.1% → 97.2% |

| Expected | Observed | Verdict |
|---|---|---|
| Within 5% of all checkpoints on CIFAR-10, CIFAR-100, SVHN and FashionMNIST: the cut checkpoints only order points the later ones score alike (low) | Yes on CIFAR-10 (3.4% on average, 5.1% in seed 42) and CIFAR-100 (0.6%). No on SVHN (15–23%) or FashionMNIST (15–20%), beyond noise | Partly |
| More than 10% worse on GTSRB, because the first epochs, not the late checkpoints together, do most of the ranking (low) | 6.3–6.8 times worse. After epoch 10, only 35% of the test errors get a nonzero score, against 99.3% with all checkpoints | Confirmed |
| If so: diverse after R0 10% never gets within 10%; evenly spaced picks over the run improve sharply once they include epochs 1–5, to less than half their k = 10 ratio (7.92) by k = 50 | Diverse after R0 10% never gets within 10%: its best mean is 6.64, at k = 400. Evenly spaced picks improve slowly up to k = 20 (7.12), then faster: 6.34 at k = 30, 4.84 at 50, 3.16 at 100, 1.15 at 400. At k = 50 that is 0.61 of their k = 10 ratio, not below half; they get below half only at k = 100 (0.40) | Partly |

**B7 tells apart the two explanations in section 2 of the expectations, as planned.** On GTSRB, it is the second: the first epochs do most of the ranking. All 539 checkpoints after epoch 10 together give 6.5 times the AURC of all checkpoints, so the late checkpoints don't rank well even together.

## 8. Which of the pre-registered stories happened

Section 4 of `expectations_budget.md` said what each outcome would mean (paraphrased here):

**1. Within 10% with 20 or fewer (50 at most) on most datasets → the answer is yes.**
- Didn't happen. It happened only on CIFAR-100, as expected.
- We also expected it on GTSRB from the R4 ≥ 70% start with up to 50; there it didn't happen (1.13 at k = 50).

**2. It takes 100–400, about as many as evenly spaced picks → diversity pays off only at small budgets, where no selection gets close to all checkpoints. The answer is no, and SR is the cheap alternative except on SVHN.**
- This is what happened, with two differences:
  - after the 10% start, diverse selection never gets within 10% on SVHN and FashionMNIST, at any budget;
  - from the R4 ≥ 70% start, it gets there with fewer checkpoints than evenly spaced picks on FashionMNIST (200, against never).

**3. Evenly spaced picks overtake diverse selection at large k → farthest-first's preference for early checkpoints works against SPTD's weights, which favour late ones.**
- It happened on CIFAR-10 (at k = 100 and 400), SVHN (k ≥ 100) and GTSRB (k ≥ 20).
- On CIFAR-10, the post hoc checks fit this explanation (section 9.3):
  - after the 10% start, farthest-first keeps picking from epochs 10–24 up to k = 100;
  - the later epochs, which carry most of SPTD's weight, hold the rest of the ranking.
- On GTSRB the reason is different: evenly spaced picks reach the first 10 epochs, which the 10% start cuts.

**4. The start stops mattering at large k, GTSRB included → detecting the initial stage matters only for small budgets.**
- The opposite happened on SVHN and FashionMNIST, where the gap between the starts grew with k.
- On GTSRB, R4 ≥ 70% stayed 81–85% better from k = 10 on (B5).

**5. B7 holds on GTSRB → SPTD's ranking there comes from the first epochs. A selection must then keep them, and choosing checkpoints for their weight would be the wrong idea.**
- B7 holds on GTSRB.
- The post hoc checks go further:
  - on GTSRB, what matters reaches down to checkpoint 1, recorded after 51 training batches;
  - a smaller version of the effect appears on SVHN and FashionMNIST (section 9).

## 9. Why: what the sweep shows (post hoc checks marked)

### 9.1 The start sets a floor that no budget removes (post hoc)

The floor of a start s is SPTD with all checkpoints from checkpoint s on, as a ratio to all checkpoints (mean of 3 seeds; `budget_posthoc.txt`, section 1).
- No selection after s can use what s cuts.
- The floor isn't a strict bound: a subset can beat the whole set. In these runs, no selection got more than 2.7% below the floor of its start (CIFAR-100, k = 200, seed 44).
- Starting at checkpoint 1 changes nothing, since checkpoint 0 has weight 0.

| Start | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|
| checkpoint 2 | 1.00 | 1.00 | 1.01 | 1.02 | 1.11 |
| epoch 1 | 1.00 | 1.00 | 1.07 | 1.05 | 1.57 |
| epoch 2 | 1.01 | 1.00 | 1.11 | 1.08 | 2.51 |
| epoch 5 | 1.01 | 1.00 | 1.13 | 1.10 | 5.92 |
| epoch 10 (R0 10%) | 1.03 | 1.01 | 1.19 | 1.18 | 6.52 |
| epoch 25 | 1.21 | 1.07 | 1.41 | 3.13 | 6.85 |
| R4 ≥ 70%'s start | 1.01 (epoch 2.4–2.6) | 1.07 (epoch 25) | 1.04 (checkpoint 6) | 1.00 (checkpoint 1) | 1.11 (checkpoint 2) |

- **The floors fall into three groups.**
  - On the CIFARs, the first 10 epochs add almost nothing to the full-budget ranking.
  - On SVHN and FashionMNIST, every epoch cut costs a little, from the first checkpoints on.
  - On GTSRB, cutting the first epoch alone makes SPTD's AURC 57% worse, and cutting the first five makes it 5.9 times worse.
- **Each diverse curve flattens at its floor.** At k = 400, both diverse selections are within 2% of their floor on every dataset; after the 10% start on FashionMNIST, already at k = 100 (1.18).

### 9.2 At small budgets: the floor times the cost of keeping only k (post hoc)

The ratio at k splits into the start's floor times the selection's ratio to that floor (`budget_posthoc.txt`, section 2; means over seeds, so the products are approximate):

| Dataset | After R0 10%: k = 20 | k = 50 | After R4 ≥ 70%: k = 20 | k = 50 |
|---|---|---|---|---|
| CIFAR-10 | 1.42 = 1.03 × 1.37 | 1.23 = 1.03 × 1.19 | 1.72 = 1.01 × 1.70 | 1.39 = 1.01 × 1.38 |
| CIFAR-100 | 1.05 = 1.01 × 1.04 | 1.01 = 1.01 × 1.00 | 1.20 = 1.07 × 1.12 | 1.12 = 1.07 × 1.04 |
| SVHN | 1.59 = 1.19 × 1.34 | 1.38 = 1.19 × 1.16 | 1.54 = 1.04 × 1.49 | 1.26 = 1.04 × 1.21 |
| FashionMNIST | 1.59 = 1.18 × 1.34 | 1.30 = 1.18 × 1.10 | 1.42 = 1.00 × 1.42 | 1.16 = 1.00 × 1.16 |
| GTSRB | 7.44 = 6.52 × 1.14 | 7.21 = 6.52 × 1.11 | 1.17 = 1.11 × 1.06 | 1.13 = 1.11 × 1.02 |

- **Where R4 ≥ 70% starts earlier than the 10% start, its floor is lower.**
  - On CIFAR-10, SVHN and FashionMNIST it pays for that in the second factor: at k = 20, 1.70 against 1.37, 1.49 against 1.34, and 1.42 against 1.34.
  - Farthest-first spends many of its first picks right after the start. On CIFAR-10 at k = 20, R4 ≥ 70%'s median pick is at epoch 3.8, against 13.2 after the 10% start.
- **Which start wins this trade depends on the dataset** (B5):
  - the 10% start on CIFAR-10, up to k = 50;
  - R4 ≥ 70% on FashionMNIST;
  - on SVHN the two are within 5% up to k = 30, and R4 ≥ 70% is better from k = 50.
- **On GTSRB and CIFAR-100 there is no trade.** On GTSRB, R4 ≥ 70% is lower in both factors. On CIFAR-100 it starts later, at epoch 25, and is higher in both.
- **Even with no floor, 20 checkpoints aren't enough on most datasets.** The second factor alone is 1.34–1.70 at k = 20 on CIFAR-10, SVHN and FashionMNIST, with either start. Only on CIFAR-100 and GTSRB is it under 1.15.

### 9.3 Where diverse picks go, and why evenly spaced picks catch up (post hoc)

**Where the picks go.** After the 10% start, farthest-first keeps picking from the rest of the first learning-rate phase, epochs 10–24, up to k = 100 (`budget_sweep.txt`, section 9).
- Share of picks there at k = 50 and 100: 98–99% on CIFAR-10 and FashionMNIST, 96% on CIFAR-100, 87–91% on SVHN.
- It always takes the candidate farthest from those it has. So, on validation, the remaining checkpoints of epochs 10–24 stay farther from those already picked than any later checkpoint does.
- On GTSRB the share is 74–81%, but most picks there are ties taken in order (section 11).

SPTD with all checkpoints of one span of training scores as follows (`budget_posthoc.txt`, section 3):

| Span | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|
| Epochs 10–24 and T − 2 (where diverse picks go) | 1.16 | 1.00 | 1.26 | 1.17 | 7.29 |
| Epochs 25–99 | 1.21 | 1.07 | 1.41 | 3.13 | 6.85 |
| Epochs 0–9 and T − 2 | 1.46 | 1.17 | 1.13 | 1.14 | 1.03 |
| Diverse after R0 10% at k = 100, for comparison | 1.17 | 1.00 | 1.28 | 1.18 | 7.11 |

- **At k = 100, diverse selection is about as good as all checkpoints of its span.** It scores 1.17 against 1.16 on CIFAR-10, 1.28 against 1.26 on SVHN, and 1.00 on both on CIFAR-100.
  - It improves further only as its picks leave the span: at k = 200, 26–47% of them are after epoch 24 on the four datasets other than GTSRB.
  - On CIFAR-10 it then drops from 1.17 to 1.04.
- **On CIFAR-10, the later epochs hold what is missing.**
  - Epochs 25–99 alone do worse than epochs 10–24 (1.21 against 1.16), but all checkpoints from epoch 10 on give 1.03.
  - Evenly spaced picks over the run spread over all four learning-rate phases, and they overtake diverse selection at k = 100.
- **SVHN is similar, but all checkpoints from epoch 10 on still give 1.19.** The rest is in epochs 0–9. Of the four selections, only evenly spaced picks over the run and the R4 ≥ 70% start reach those epochs (section 9.1).
- **On CIFAR-100, epochs 10–24 hold the whole ranking** (1.00), so staying there costs nothing.
- **On FashionMNIST, epochs 25–99 are of little use alone** (3.13). Evenly spaced picks only tie with diverse selection at k = 400.
- **On GTSRB, the first 10 epochs hold the whole ranking.** Epochs 0–9 alone give 1.03.

### 9.4 Why diverse selection wins at small budgets: fewer and purer ties

These diagnostics were listed in the expectations (section 1), with no prediction attached. The share of errors flagged was listed only for B7; it is shown here for all four datasets.

At k = 10, compare diverse selection after R0 10% with evenly spaced picks over the run (`budget_sweep.txt`, section 9):
- it leaves fewer test points at score 0;
- those points have a lower error rate;
- it gives a nonzero score to more of the errors.

| At k = 10 | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST |
|---|---|---|---|---|
| Points at score 0 (their error rate): diverse | 56.9% (1.7%) | 26.9% (6.0%) | 87.6% (0.8%) | 80.2% (2.2%) |
| Same, evenly spaced over the run | 73.8% (3.0%) | 42.9% (11.7%) | 91.9% (1.1%) | 90.5% (4.3%) |
| Errors with a nonzero score: diverse / evenly spaced | 90.6% / 79.2% | 95.7% / 86.6% | 82.9% / 75.2% | 78.1% / 51.5% |

- **At small k, ties decide much of the ranking.**
  - The score has at most 2^k values, and 27–92% of the test points share the lowest, 0.
  - Exact AURC counts a tie as a random order, so the errors in it cost at every coverage it spans.
  - Farthest-first picks the checkpoints that disagree most with T − 2 on validation (at k = 10, 90% of them in the first learning-rate phase). On test, they flag more points, and more of the errors.
- **As k grows, what matters is the part of training the picks cover** (sections 9.1 and 9.3).
  - At k = 400, diverse selection after R0 10% leaves 77%, 69% and 97% of test points at score 0 on SVHN, FashionMNIST and GTSRB.
  - That is within 0.4 points of all checkpoints after the 10% start: more picks can't flag what no checkpoint after the start flags.

### 9.5 GTSRB: SPTD's ranking comes from the first checkpoints (post hoc)

**Why weights near 0 can matter.**
- SPTD's weights grow with the cube of t. On GTSRB, all flags of the first 10 epochs together weigh less than one flag at any checkpoint from epoch 24.5 on.
- So they can only reorder points whose flags from epoch 24.5 on are the same, above all the points that no later checkpoint flags.
- After epoch 10, 97% of GTSRB's test points are never flagged, and they hold 65% of the errors (section 7).
- With all checkpoints, those points are ordered by their flags in the first 10 epochs alone. That is where single checkpoints separate errors best: test J of 18–38% in epochs 0–4, against a median of 5–7% per seed after epoch 10 (`expectations_budget.md`, section 2).

**Checkpoint 1.**
- On GTSRB, R4 ≥ 70% starts at checkpoint 2. It misses checkpoint 1, recorded after 51 training batches, with weight 5 · 10⁻⁹.
- Dropping that checkpoint alone costs 3–20%: the floor at checkpoint 2 is 1.03–1.20 per seed.
- Adding it back to R4 ≥ 70%'s picks removes the stall (`budget_posthoc.txt`, section 4):

| Seed | k = 20: picks → with checkpoint 1 | k = 50 | k = 400 |
|---|---|---|---|
| 42 | 1.205 → 1.123 | 1.113 → 1.029 | 1.092 → 1.008 |
| 43 | 1.230 → 1.031 | 1.214 → 1.015 | 1.205 → 1.006 |
| 44 | 1.065 → 1.031 | 1.053 → 1.019 | 1.038 → 1.004 |

So with 51 checkpoints that include checkpoint 1, GTSRB comes within 3% of all 600 in every seed. This is a post hoc observation on these three runs, not a tested method.

### 9.6 What "the initial stage" turned out to be (post hoc)

- **The study began by treating the initial stage as something to skip.** From epoch 0, diverse selection spends a pick on checkpoint 0, the farthest from T − 2 (report sections 3 and 8.4). At small k, skipping still pays on the CIFARs (section 9.2).
- **At full budget, the first checkpoints are not noise.**
  - Their flags order points that later checkpoints score alike, above all those that no later checkpoint flags.
  - Cutting the first 10 epochs makes SPTD 15–23% worse on SVHN and FashionMNIST, and 6.3–6.8 times worse on GTSRB (section 7).
- **So diverse selection needs two things that pull apart:** a start late enough not to spend its few picks on the first checkpoints, and the first checkpoints themselves.
  - With one start for both, the better of the two we tried depends on the dataset:
    - the 10% start on the CIFARs, up to k = 50;
    - R4 ≥ 70%, which starts in epoch 0, on FashionMNIST and GTSRB;
    - on SVHN, the two are within 5% up to k = 30, and R4 ≥ 70% is better from k = 50.
  - Section 9.5 suggests a third option: keep the first checkpoints whatever the start. It has not been tested.

## 10. What changes in the story

- **The report's answer** (task 6.5): in these runs, a few diverse checkpoints get SPTD within 10% of all of them only on CIFAR-100 (15 of 800).
  - Elsewhere, the best selection of 50 leaves SPTD 13–26% worse than all checkpoints.
  - SR, with one forward pass, is as good or better at k ≤ 50 on four of the five datasets.
  - Diverse selection is the best of the four selections we tried at every k ≤ 50. This extends what `results.csv` showed at k ≤ 10.
- **The 10% start, the study's reference, sets a floor on three datasets,** at any budget:
  - about 1.15–1.23 times all checkpoints on SVHN and FashionMNIST, and 6.3–6.8 on GTSRB.
  - Phases 4–5 compared starts at k ≤ 10 only, where the floor was hidden behind the cost of keeping few checkpoints.
- **The label-free start R4 ≥ 70%** was one of the two label-free rules that held up best over the five datasets at k ≤ 10 (report section 8.8).
  - It is the better of the two starts at k ≥ 50 on SVHN, FashionMNIST and GTSRB, because it starts in epoch 0 there. The difference is beyond noise at the largest budgets.
  - On CIFAR-100 it starts at epoch 25, and its floor (1.07) keeps it above 1.05 at every budget.
- **For Stanford Cars and Food-101** (task 5.3), these findings become predictions to test on new runs:
  - the floor of the 10% start;
  - whether diverse selection from epoch 0 does better at k ≤ 50;
  - whether keeping the first checkpoints closes the gap (section 9.5).

## 11. Limits

- **Post hoc checks.** Sections 9.1–9.3, 9.5 and 9.6 were chosen after seeing the results. They explain these results; they don't test anything. Only new runs can test them (section 10).
- **Scope.**
  - One architecture, one schedule and 100 epochs.
  - FashionMNIST and GTSRB are trained without augmentation, which may make their first epochs more informative.
  - The floors depend on what the first checkpoints look like, so they may differ with another schedule, warmup or learning rate.
- **GTSRB's validation set leaks.**
  - After epoch 10, GTSRB's 539 candidates have only 10, 90 and 20 distinct validation disagreement vectors (seeds 42, 43, 44).
  - So farthest-first soon runs out of distinct candidates and takes the rest in order, as the expectations anticipated. At k = 400, 393–398 of the 399 gaps between its picks after the 10% start are a single checkpoint.
  - This affects both diverse selections on GTSRB at large k.
- **"Evenly spaced over the run" includes checkpoint 0,** whose weight is 0, so it uses k − 1 checkpoints that count. This matters only at the smallest budgets.
- **The bootstrap measures test-set noise for each trained model.** Training randomness is what the 3 seeds are for.
- **The metric is AURC.** The paper reports selective accuracy at fixed coverages; we didn't check whether the budget picture differs at a particular coverage.
