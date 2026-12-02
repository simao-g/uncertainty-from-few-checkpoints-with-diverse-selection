# Expectations for rules R0–R6, written before the results (task 4.1)

**Status:** draft, written on 2026-12-02, before anyone ran the analysis on the new cluster runs or looked at their numbers. Once reviewed, it is committed (task 4.2), and the commit date is the evidence that these expectations were not fitted to the results. They are not edited afterwards. Results are compared with them in task 4.10, and anything we got wrong stays here as written.

**What we had seen when writing this:** only the old CIFAR-10 seed-42 run from Phase 1. Its validation images were augmented (Problem 5 in `docs/reproducibility_notes.md`), so its validation curves are noisier than the new runs' will be. Its *test* predictions are clean and recorded 8 times per epoch, as the new runs' validation predictions are, so we use them as a stand-in for a clean CIFAR-10 validation curve (section 1). Expectations for CIFAR-100 and SVHN rely on reasoning only, so they are less confident.

**Setup the expectations refer to:** ResNet-18, 100 epochs of SGD, learning rate 0.01 halved after epochs 25, 50 and 75, 3 seeds per dataset, rules computed on validation, AURC on test (exact AURC, `docs/report/metrics.md`). Epochs are counted from 0. "Start" means the first epoch from which diverse selection may pick checkpoints.

## How expectations are judged

So the verdicts can't be bent afterwards, these criteria are fixed now:

- **Where a rule starts:** *confirmed* if the start is inside the stated range for all 3 seeds, *partly* for 2 of 3, *refuted* otherwise. A direction ("later on CIFAR-100 than on CIFAR-10") is confirmed if it holds for the mean over seeds and for at least 2 of the 3 seed pairs.
- **"A is better than B":** the mean test AURC over the 3 seeds is lower for A, *and* A is lower in all 3 seeds. A lower mean in only 2 of 3 seeds counts as *partly*. Otherwise we call it a tie.
- **Confidence** (high, medium, low) records how sure we were before the results, so the comparison also shows where our reasoning was weak.

## 1. Evidence from the old run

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

**Why this happens (from Phase 1's ties analysis, section 8c of the notebook):**
- SPTD's score counts how often a checkpoint disagrees with the final model.
- Checkpoints from late training agree with the final model on almost every point, so with few of them most test points get the same score, 0, and can't be ranked.
- Checkpoints from the first epoch or two disagree almost everywhere, close to random, so they don't rank points either.
- Useful checkpoints are in between: they disagree with the final model on the hard points but not the easy ones.

## 2. Main hypotheses

These are the expectations we consider most important; the per-rule ones in section 4 follow from them.

**H1. Where diverse selection starts matters more than which rule chose it** (confidence: high).
- On every dataset, the AURC-vs-start curve (task 4.4) will have the shape seen above: bad at start 0, a minimum early in the first learning-rate phase (epochs 0–24), and a step up each time the start passes a learning-rate drop.
- A rule's test AURC will be explained by where its start lands on that curve: rules with similar starts will score about the same, whatever they measure.

**H2. The first learning-rate drop marks the end of the useful region, not its start** (confidence: high for CIFAR-10, medium for the others).
- So any rule that starts at or after epoch 25 will do worse than R0 at 10% on CIFAR-10. That includes R6, which was meant as an oracle-like reference.

**H3. Diverse selection ≈ the earliest checkpoints after the start** (confidence: high).
- For every rule that triggers, diverse selection's picks will be the second-to-last checkpoint plus k − 1 checkpoints within 25 epochs after the start.
- Consequence: diverse selection will beat random and evenly spaced picks spread over *all* checkpoints after the same start (task 4.7), because those put most picks in late training.
- Diverse selection will roughly tie with random picks from a *short window right after the start*. Testing this needs a control the pipeline doesn't have yet: the second-to-last checkpoint plus k − 1 random picks within the first 25 epochs after the start.
- If both hold, diversity's contribution is mainly "pick early checkpoints", in line with Phase 1.

**H4. Rules that use only predictions (R1–R4) can do as well as R5, which uses labels** (confidence: medium).
- All of them follow the same underlying curve (the model settling), and the useful region is wide (about 3–20 epochs on CIFAR-10), so landing in it doesn't need labels.

**H5. No rule will clearly beat R0 at 10% on CIFAR-10** (confidence: medium).
- 10% (epoch 10) is already inside the good region there.
- The case for detection rules is that they adapt to the dataset, so their advantage, if any, should show on CIFAR-100 or SVHN, where a fixed 10% may land in the wrong place.

## 3. Expectations per dataset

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

## 4. Expectations per rule

The start ranges for CIFAR-10 come from the clean curves in section 1, with a margin for seeds and for validation being half the size of test (5,000 vs 10,000 images). The ranges for CIFAR-100 and SVHN are reasoned guesses.

### R0, fixed fraction (0, 5, 10, 20, 30%)

- **Start:** epochs 0, 5, 10, 20, 30 on every dataset, by definition.
- **Performance on CIFAR-10:**
  - 0% is clearly worst, because it uses near-random checkpoints (confidence: high);
  - 5% and 10% are best, 20% slightly worse (confidence: high);
  - 30% is worse than 20%, because the start is past the first drop (H2; confidence: high).
- **Performance across datasets:** the best fraction will differ between datasets. It will be lower on SVHN than on CIFAR-100 (confidence: low).
- **Why it matters:** R0 at 10% is the baseline every other rule must beat. If the best fraction changes across datasets, that is the case for detecting the start instead of fixing it.

### R1, recent change (m = 2 or 3 epochs; below 5, 10, 15 or 20%)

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

### R2, relative change (below 50% or 25% of the peak)

- **Start on CIFAR-10:** below 50% at epochs 2–8; below 25% at epochs 14–30 (confidence: medium).
  - The peak is in the first epoch, so 50% of it is reached very early.
  - On the old run's clean test curve: epoch 4 and epoch 17.
  - On its augmented validation curve: epoch 15, and never.
- **Start across datasets:** the start epochs will vary less across datasets than R1's (confidence: low). This is the point of a relative threshold: each run is compared with its own peak.
- **Performance on CIFAR-10:** both settings about tie with R0 at 10% (confidence: medium). Below 25% could slip past epoch 25 for some seeds, which would hurt it.
- **Why:** if R2's starts vary less across datasets than R1's, but its performance is no better, that supports H1: the start's position matters, not how it is computed.

### R3, knee of the change-rate curve

- **Start on CIFAR-10:** epochs 10–30, the least stable across seeds of all rules; the starts for the 3 seeds may differ by more than 5 epochs (confidence: medium).
  - The curve has several bends: the early fall, and a step at each learning-rate drop. Which bend Kneedle picks depends on small differences between seeds.
  - Old run: epoch 15 on the clean test curve, epoch 27 on the augmented validation curve.
- **Start on CIFAR-100 and SVHN:** inside the first 30 epochs (confidence: low).
- **Performance on CIFAR-10:** ties with R0 at 10% when it picks the early bend, worse when it picks the step at epoch 25. Averaged over seeds, slightly worse than R0 at 10% (confidence: low).
- **Why:** R3 needs no setting, which is attractive, but a curve with several bends makes the knee ambiguous.

### R4, agreement with the final model (at least 70, 80 or 90%)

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

### R5, validation accuracy (at least 90, 95 or 98% of its final value)

**Start:**

| Setting | CIFAR-10 | CIFAR-100 | SVHN |
|---|---|---|---|
| at least 90% | epochs 5–12 | later than CIFAR-10 | earlier than CIFAR-10 |
| at least 95% | epochs 14–22 | later than CIFAR-10 | earlier than CIFAR-10 |
| at least 98% | epochs 24–30, near the first drop | | |

- **Performance on CIFAR-10:** at least 90% ties with R0 at 10%; at least 95% ties or is slightly worse; at least 98% is worse (confidence: medium).
- **Why:** R5 is relative to the final value, so it adapts to each dataset's accuracy. It uses labels, though, so it is a comparison point, not a candidate method. If R1–R4 match it, labels aren't needed (H4).

### R6, the first learning-rate drop (epoch 25)

- **Start:** epoch 25 on every dataset, by definition.
- **Performance:** worse than R0 at 10% on CIFAR-10 for every k (confidence: high, from section 1: at k = 3, start 25 gives 0.056 against 0.044–0.049 for starts 5–10). On CIFAR-100 and SVHN, also worse than R0 at 10% (confidence: medium).
- **Why:** we included R6 as an oracle-like reference, thinking the drop would mark the end of the initial stage. The old run suggests the opposite (H2): the most useful checkpoints come *before* the drop. If this holds, the report says so directly. The schedule still matters, but as the end of the useful region, so an oracle based on it would be "pick checkpoints before the first drop", not "start at the drop".

## 5. Expectations about the study as a whole

| # | Expectation | Confidence |
|---|---|---|
| S1 | Differences between rules shrink as k grows. On CIFAR-10, the gap between the best and worst start within the first 30 epochs is about 0.02 at k = 3 and under 0.01 at k = 10 (old run: 0.044–0.063 against 0.030–0.037) | high |
| S2 | For a given rule, the setting chosen on validation (task 4.6) has a test AURC within 10% of that rule's best setting on test, in at least two thirds of (dataset, k) cases. Clean validation should now track test, unlike in Phase 1, where augmented validation chose a 40% start that did worse than random | medium |
| S3 | The starts of the rules that use only predictions (R1–R4) vary across seeds by at most 3 epochs for a given dataset and setting, except R3 | medium |
| S4 | Rules that agree on the start agree on the AURC: for each dataset and k, test AURC is mostly explained by the start epoch alone, with no rule doing clearly better than another rule with a similar start (H1) | high |
| S5 | The best rule overall (lowest mean rank across the 3 datasets) is R4 at 80% or R2 at 50%. R0 at 10% is close behind, and the gap to it is a tie by the criteria above on at least one dataset | low |
| S6 | Diverse selection beats evenly spaced selection over the whole run on every dataset at k = 3, as in Phase 1 | high |

## 6. What would change the story

- **H1 and H2 fail** (for example, a late start works well on CIFAR-100): the useful region depends on the dataset in a way our CIFAR-10 evidence didn't show. The adaptive rules then matter more than we expect.
- **H3 fails** (diverse selection clearly beats random picks right after the same start): diversity does contribute beyond picking early checkpoints. That would be a stronger result for the method than Phase 1 suggested.
- **Several rules beat R0 at 10% on all datasets:** detecting the start is worth it even where a fixed fraction looked fine.

Each of these is reported as found. The conclusions are limited to this setup: these datasets, ResNet-18, 100 epochs, this learning-rate schedule, 3 seeds.

## 7. Where each expectation is checked

| Expectations | Pipeline output | Task |
|---|---|---|
| Where each rule starts, across seeds | `rule_starts.csv`, `starts_summary.csv` | 4.3 |
| H1, H2, S1, S4 | AURC-vs-start curve (to be added to the pipeline) | 4.4 |
| Performance per rule, S5, S6 | `results.csv`, `summary.csv` (method `diverse`) | 4.5 |
| S2 | method `diverse, setting chosen on validation` | 4.6 |
| H3 | methods `random after start`, `uniform after start`, the checkpoints column, plus the new "first 25 epochs after the start" control | 4.7 |
| Reference rows (SR, all checkpoints) | `summary.csv` | 4.5 |
| Dataset dynamics (section 3) | `curves.csv` | 4.9 |
