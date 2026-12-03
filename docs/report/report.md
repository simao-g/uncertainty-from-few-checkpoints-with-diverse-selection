# Which checkpoints should SPTD keep? Diverse selection after a detected initial stage

*Advanced Topics in Machine Learning, MSc in Artificial Intelligence. Group project report, draft of 2026-12-03.*

> **For the group, not part of the report text.** First full draft of Phase 6 (tasks 6.1–6.3), condensed from the working documents in this folder. Every number comes from a file in `experiments/analysis/output/`, listed in Appendix B. Before submitting:
> - add the authors, and check the course's format and length limits. If it must be shorter, the easiest cuts are Table 6 (to an appendix), section 8.7 and section 10;
> - check the quotes, section numbers and table numbers of the paper against the PDF. They come from the arXiv v4 HTML version;
> - when the Stanford Cars and Food-101 runs are done, write and commit their expectations *before* running the analysis, as `expectations_phase5.md` did. Section 8.8's finding is the obvious thing for them to test. Then rerun the scripts of Appendix B and add the two datasets to the tables.
>
> This document replaces the drafts `limitation.md`, `setup.md` and `metrics.md`, which stay as earlier versions.

## Abstract

Selective Prediction via Training Dynamics (SPTD; Rabanser et al., 2025) scores a prediction by how often the checkpoints saved during training disagree with the final model. Scoring takes a forward pass through every stored checkpoint, and the paper doesn't say which to keep when only a few can be. We reproduce SPTD and study farthest-first ("diverse") selection of k = 3, 5 or 10 checkpoints on validation predictions, after an initial stage of training detected from the training dynamics instead of fixed by hand. We compare 23 settings of seven detection rules on 15 ResNet-18 runs (CIFAR-10, CIFAR-100, SVHN, FashionMNIST and GTSRB, 3 seeds each), against expectations committed before the results. In these runs, where selection starts changes the test AURC by a factor of 1.4–2.0 at k = 3. Useful checkpoints disagree with the final model on its errors but not on its correct predictions. They fill the first learning-rate phase on CIFAR and SVHN, roughly its first 10 epochs on FashionMNIST, and only the first one or two epochs on GTSRB. The label-free rules measure something else, when the validation predictions settle (236 of 240 cases): on CIFAR-100 they start too late and all lose to a fixed 10% start, while on GTSRB most beat it beyond test noise. The fixed 10% start lands 90–408% above the best start on GTSRB. Diverse selection beats random picks from the same part of training on all five datasets, though evenly spaced picks from the same phase come close on CIFAR and SVHN. Of the label-free rules, low thresholds on agreement with the final model stay closest to the best start over all five datasets, an exploratory finding for new datasets to test.

## 1. Introduction

A selective classifier may abstain. It predicts when it is confident enough and rejects the rest, trading coverage for a lower error rate on what it accepts (Geifman & El-Yaniv, 2017). *Selective Prediction via Training Dynamics* (SPTD; Rabanser et al., 2025) gets this confidence from the training run itself. It keeps the checkpoints of training, and scores a test point by how often, and how late, they predict something other than the final model. It needs no change to the model or the loss, and the paper finds it competitive with methods that do.

The price is paid at test time. Scoring one point takes a forward pass through every stored checkpoint, so inference time and storage grow with their number T (the paper's Table 2), and the paper's CIFAR-10 setup stores T = 1600 (Table 3). The paper studies how many checkpoints are needed: "favorable coverage/error trade-offs between 25 and 50 checkpoints", and "even sub-sampling 10 intermediate models is sufficient" (Sec. 4.1). It doesn't say which ones to keep; the released code keeps every n-th. In a first run of our own, the choice mattered a lot with three checkpoints, and a choice based on diversity worked only if it skipped an initial stage of training. The paper mentions an "initial burn-in phase" (Sec. 3.3.2) but doesn't say where it ends. Our prototype skipped a fixed 10% of training, a value we had picked with the test set in view.

This project takes that one gap and studies it in depth:

> **Research question.** How should the end of the initial stage be detected, from the training dynamics alone, so that diverse checkpoint selection works without a hand-tuned warmup fraction? And does diversity add anything beyond picking checkpoints from the right part of training?

We compare seven rules for the end of the initial stage, with 23 settings in all:
- a fixed fraction of training, the baseline;
- four label-free rules, which measure how much the validation predictions still change or how close they are to the final model's;
- validation accuracy, which needs labels;
- the first learning-rate drop, which needs the schedule.

Diverse selection then picks k = 3, 5 or 10 checkpoints after each rule's start. We wrote down what we expected before seeing the results and committed it to the repository. We then compared the results with it, and analysed what worked, what didn't, and why. The results come from 15 runs: ResNet-18 trained for 100 epochs on CIFAR-10, CIFAR-100, SVHN, FashionMNIST and GTSRB, 3 seeds each. Every conclusion describes these runs, not SPTD or diverse selection in general.

In these runs:
- **Where selection starts matters most.** Moving the start changes the test AURC of three diverse checkpoints by a factor of 1.4–2.0.
- **One diagnostic explains where the useful checkpoints are.** A checkpoint helps SPTD when it disagrees with the final model on the model's errors but not on its correct predictions. Such checkpoints fill the first learning-rate phase on CIFAR-10, CIFAR-100 and SVHN, roughly its first 10 epochs on FashionMNIST, and only the first one or two epochs on GTSRB.
- **The label-free rules measure something else:** when the validation predictions settle, in 236 of 240 cases. On CIFAR-100 that is too late, and every one of them loses to the fixed 10% start beyond test noise. On GTSRB it is the right time, and 17–19 of 22 rules beat the fixed start beyond test noise.
- **A fixed fraction is fragile.** Skipping 10% of training works on four datasets, but lands 90–408% above the best start on GTSRB.
- **Diversity adds something beyond the training phase.** Diverse selection beats random picks from the same part of training on all five datasets, which reverses the conclusion of our first, single-run look. Evenly spaced picks from the same learning-rate phase come close on CIFAR and SVHN.

Section 2 introduces SPTD and our reproduction, section 3 the limitation, section 4 the method, section 5 the setup and section 6 our expectations. Section 7 gives the results and section 8 explains them. Section 9 answers the research question and states the limits of this study.

## 2. Background

### 2.1 Selective classification and how we measure it

A selective classifier pairs a classifier $f$ with an uncertainty score $s(x)$. It predicts $f(x)$ when $s(x) \le \tau$ and abstains otherwise. On a test set of $n$ points, the *coverage* is the share of points accepted, and the *selective risk* the error rate among them. If the points are sorted from the lowest score to the highest, accepting the first $m$ gives coverage $m/n$ and risk $r(m)$. We summarise the whole risk–coverage curve by its area (AURC; Geifman et al., 2019):

$$\mathrm{AURC} = \frac{1}{n} \sum_{m=1}^{n} r(m).$$

Lower is better. A random ranking has an expected AURC equal to the error rate. No threshold can separate points with equal scores, so we count each tied group as ordered at random: it contributes its average error rate. We compute AURC exactly from the ranking, unlike the released code (section 10), and report it × 1000.

A difference between two methods on the same run gets a 95% interval from a paired bootstrap over test points (1,000 resamples). It covers test-set sampling; the 3 seeds cover training randomness.

### 2.2 SPTD

Training stores checkpoints $f_0, \dots, f_{T-1}$, where $f_{T-1}$ is the final model. For a test point $x$, let $a_t(x) = \mathbb{1}[f_t(x) \neq f_{T-1}(x)]$. SPTD's score is

$$s(x) = \sum_{t} v_t \, a_t(x), \qquad v_t = \left(\frac{t}{T-1}\right)^{\kappa},$$

so late disagreement weighs more. The paper calls the exponent $k$. We write $\kappa$, and keep $k$ for the number of checkpoints kept. The released code uses κ = 3 by default, as we do; the paper uses κ = 2 for CIFAR-10. On our first run, κ = 1, 2 and 3 gave the same AURC to within 0.0003.

Keeping only a subset $S$ of the checkpoints means summing over $S$. It costs $|S| + 1$ forward passes per test point, the final model's included. Two properties of the score matter below:
- **Ties.** With $k$ binary flags the score takes at most $2^k$ values. Checkpoints late in training agree with the final model on almost every point, so with only those most points tie at a score of 0 and can't be ranked.
- **Checkpoint 0 never counts.** Its weight is $(0/(T-1))^\kappa = 0$, in the released code as in ours. A subset that includes it uses $k - 1$ checkpoints in effect.

### 2.3 Reproducing SPTD

The released code didn't run as published. We found and fixed six problems (Appendix A):
- default hyperparameters that diverge (learning rate 0.1 and weight decay $5 \cdot 10^{-4}$, instead of the paper's $10^{-2}$ and $10^{-4}$);
- a $\log 0$ in an entropy term, which turns the loss into NaN;
- a shape error in the validation predictions;
- results silently reused from earlier runs with other settings;
- validation images augmented like training images;
- dependencies that no longer install.

With these fixes, our first CIFAR-10 run (seed 42, 100 epochs instead of the paper's 200) reached 89.6% test accuracy, against 92.9% in the paper's Table 1.

The code also adds an entropy-minimisation term to the loss of every method, SPTD's included: 0.01 times the summed entropy of the mini-batch's predictions. The paper mentions entropy regularisation only for one of its baselines. We kept the code's default.

## 3. The limitation: which checkpoints, and from when

Table 1 repeats our first observation on the 15 runs of this study (section 5). With three checkpoints, SPTD's AURC depends on which three.

**Table 1.** SPTD with three checkpoints chosen in different ways, against all checkpoints and against Softmax Response (SR, the final model's confidence). Test AURC × 1000, mean over 3 seeds. In brackets: the share of test points with a score of 0 (first and fourth rows), or the best start epoch.

| | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|
| Last 3 epochs | 81.5 (95%) | 331.6 (89%) | 27.6 (97%) | 76.5 (99%) | 35.5 (99%) |
| Evenly spaced over the run* | 71.8 | 298.6 | 24.6 | 76.2 | 36.5 |
| Random over the run | 55.9 | 244.4 | 17.6 | 59.7 | 34.3 |
| Diverse, after 10% of training | 46.9 (72%) | 209.9 (45%) | 14.8 (93%) | 44.7 (89%) | 33.9 (99%) |
| Diverse, best start (epoch) | 46.0 (7) | 208.1 (8) | 13.2 (2) | 40.9 (2) | 17.8 (1) |
| SPTD, all checkpoints (T = 600–1,100) | 18.2 | 146.7 | 5.1 | 13.1 | 4.1 |
| SR (one forward pass) | 18.4 | 147.7 | 7.6 | 14.4 | 2.5 |
| *A random ranking* | *105* | *375* | *41* | *81* | *40* |

\* Includes checkpoint 0, whose weight is 0, so it uses two checkpoints in effect.

- **The last epochs are the worst choice.** Their checkpoints almost never disagree with the final model, so 89–99% of the test points tie at a score of 0. On GTSRB, SPTD with them ranks the points only a little better than a random ranking (35.5 against 40).
- **Earlier checkpoints are much better.** Three checkpoints from early training (diverse selection after epoch 10) cut the AURC on CIFAR-10 by 42% (46.9 against 81.5). Fewer points tie, and the tied points have fewer errors among them: 4.0% against 8.1%.
- **Where to start depends on the dataset.** The best start is between epochs 1 and 8. On GTSRB it gives about half the AURC of a start at epoch 10 (17.8 against 33.9).
- **No small subset matches SR.** Even with k = 10, the best rule's diverse selection stays 1.1–2.4 times above SR's AURC. In these runs, SPTD with a handful of checkpoints is no substitute for SR. Our question is how to choose checkpoints within SPTD, and what the choice reveals about where its information is.

Diverse selection (section 4.1) prefers the checkpoints least like the final model, which are the earliest ones. Started at epoch 0, it picks checkpoint 0, taken after a single SGD step, and does much worse: 69.1 against 46.9 from epoch 10 on CIFAR-10 at k = 3. So it needs a start, the end of an *initial stage*. On our first run, the 10% start was chosen with the test set in view. Choosing it on validation picked 40%, which did worse than random picks, though that run's validation images were augmented (Appendix A, problem 5). Hence the research question: detect the end of the initial stage from the training dynamics instead of fixing it.

## 4. Method

### 4.1 Diverse selection

Given a start checkpoint $b$, the candidates are $b, \dots, T-2$; $T-1$ is the final model. Each checkpoint $t$ is described by its disagreement flags on the validation set, $(a_t(x_1), \dots, a_t(x_{n_{\text{val}}}))$. Two checkpoints are as far apart as the number of validation points on which their flags differ (Hamming distance).

Selection is farthest-first (Gonzalez, 1985). It starts from $T-2$, then repeatedly adds the candidate whose distance to the nearest chosen checkpoint is largest, until it has $k$. The aim is checkpoints that flag different points, so that $k$ binary flags split the test set into more groups. Selection uses validation predictions only, and the chosen checkpoints are then scored on test. Validation and test predictions are recorded at the same checkpoints.

### 4.2 Rules for the end of the initial stage

Each rule returns the start $b$, from validation data alone (Table 2). The *change rate* at a checkpoint is the share of validation points whose predicted class differs from the checkpoint one epoch earlier.

**Table 2.** The rules and their settings, 23 in all. R1–R4 need no labels, like diverse selection itself.

| Rule | The initial stage ends at the first checkpoint where… | Settings |
|---|---|---|
| R0 fixed fraction (baseline) | a fixed share of training has passed | 0, 5, **10**, 20, 30% |
| R1 recent change | the change rate, averaged over the last m epochs, falls below a threshold | m = 2, 3; 5, 10, 15, 20% |
| R2 relative change | the change rate (3-epoch mean) falls below a fraction of its peak | 25, 50% |
| R3 knee | the change-rate curve stops falling quickly (Kneedle; Satopää et al., 2011) | none |
| R4 agreement with the final model | the share of validation points predicted as the final model does reaches a threshold | 70, 80, 90% |
| R5 validation accuracy (uses labels) | validation accuracy reaches a fraction of its final value | 90, 95, 98% |
| R6 learning-rate schedule (needs it) | the first learning-rate drop (epoch 25) | none |

- **R0 at 10%** is our prototype's choice, and the reference every rule is compared with.
- **R1** is the teacher's suggestion in its most direct form: do the last checkpoints still change a lot?
- **R2 and R3** adapt the threshold to each run.
- **R4** measures the quantity SPTD's score is built on, disagreement with the final model.
- **R5** uses labels, so it is a comparison point. **R6** knows the schedule, so it is a reference.

SPTD's score needs the final model, so it is computed after training. The rules are too: they read the stored validation predictions.

### 4.3 Controls

To separate *where* the picks are from *how* they are chosen, each rule's start also gets controls with the same budget. Each keeps checkpoint $T-2$, as diverse selection always does, plus $k-1$ others:
- **random after the start:** drawn from all later checkpoints;
- **evenly spaced after the start:** spaced from the start to $T-2$;
- **random in 25 epochs after the start (the *window control*):** drawn from the 25 epochs after the start, where nearly all of diverse selection's picks fall;
- **random, or evenly spaced, to the next drop:** drawn from the start's own learning-rate phase.

Random controls are averaged over 100 draws. Baselines over the whole run (the last $k$ epochs, evenly spaced or random picks), SPTD with all checkpoints, and SR complete the comparison. We compute SR as the sum of the probabilities of the classes other than the predicted one. That is the same quantity as $1 - \max_y p(y \mid x)$, without the float32 cancellation that makes many points tie in the released code (section 10).

### 4.4 Diagnostics

The analysis in section 8 uses diagnostics that look at labels. They explain results; none of them could be used to select checkpoints.
- **Separation $J$.** For checkpoint $t$:
  - TPR is the share of the final model's errors on which $t$ disagrees with the final model;
  - FPR is the same share among the final model's correct predictions;
  - $J = \text{TPR} - \text{FPR}$ is how well that checkpoint alone separates errors from correct predictions. Its AUROC as an error detector is $(1 + J)/2$.

  The *onset* is the first epoch at which $J$ reaches 90% of its maximum over the first learning-rate phase.
- **SPTD on one epoch.** SPTD with only the checkpoints of a single epoch (6–11 of them) shows where the information is, without any selection.
- **The AURC-vs-start curve.** Diverse selection started at each epoch from 0 to 60. Every rule's start is a point on it.
- **Plateau check.** Each rule's quantity is averaged over the last 5 epochs of each learning-rate phase. The check predicts that a rule starts in the first phase exactly when that phase's level meets its threshold.

## 5. Experimental setup

**Table 3.** Datasets and runs. Every run is a ResNet-18 trained with SGD (learning rate 0.01, momentum 0.9, weight decay $10^{-4}$, batch size 128) for 100 epochs, with the learning rate halved after epochs 25, 50 and 75; seeds 42, 43 and 44.

| Dataset | Images (classes) | Train / validation / test | Augmentation | Checkpoints per epoch (T) | Test accuracy, 3 seeds |
|---|---|---|---|---|---|
| CIFAR-10 | 32×32 colour (10) | 45,000 / 5,000 / 10,000 | crop, flip | 8 (800) | 89.3–89.6% |
| CIFAR-100 | 32×32 colour (100) | 45,000 / 5,000 / 10,000 | crop, flip | 8 (800) | 62.4–62.6% |
| SVHN | 32×32 colour digits (10) | 65,931 / 7,326 / 26,032 | crop, rotation | 11 (1,100) | 95.8–96.0% |
| FashionMNIST | 28×28 greyscale (10) | 54,000 / 6,000 / 10,000 | none | 9 (900) | 91.7–92.2% |
| GTSRB | traffic signs at 32×32 (43) | 35,288 / 3,921 / 12,630 | none | 6 (600) | 95.7–96.3% |

- **Splits and checkpoints.** The validation set is a random 10% of each training set. Predictions on validation and test are recorded every 50 mini-batches. We changed the code to record validation at the same checkpoints as test (originally once per epoch) and without augmentation (Appendix A).
- **The two datasets of the second phase differ in more than the images.**
  - FashionMNIST and GTSRB were trained without augmentation, and FashionMNIST's first convolution is adapted to one channel (7×7, stride 2).
  - GTSRB's images come from a Zenodo copy, converted losslessly, because the official server was down.
  - GTSRB's validation set leaks. Its training images come in tracks of about 30 frames of the same sign, and the code splits images at random, so every validation image has near-duplicates in training. The test set comes from separate tracks. We kept the split, so validation is 99.5–99.7% accurate against 95.7–96.3% on test.
- **Budgets and verdicts.** We keep k = 3, 5 and 10 checkpoints. The verdict criteria were fixed before the results:
  - a rule is *better* (*worse*) than R0 10% if its test AURC is lower (higher) in all 3 seeds, and a tie otherwise;
  - *beyond noise* adds that the 95% paired bootstrap interval of the difference excludes 0 in every seed;
  - a rule gets a verdict only if it starts in every seed.

## 6. Expectations, written before the results

The study had two rounds of runs, each with expectations committed to the repository before its results were analysed:
- **Phase 4: CIFAR-10, CIFAR-100 and SVHN.** Hypotheses H1–H5 and expectations for each rule, written when we had seen only our first CIFAR-10 run (commit 2723cd5, 2026-12-02 at 12:49 UTC). The analysis of the nine runs was committed later (f628949).
- **Phase 5: FashionMNIST and GTSRB.** Expectations P1–P5, written from the Phase 4 results (commit f628949, 2026-12-03 at 00:27 UTC), and predictions M1–M6 from the Phase 4 analysis (f1eff22, 21:19 UTC). The six runs were copied back from the cluster at 21:57 UTC.

Neither set was edited afterwards; the verdicts are in separate documents (Appendix B). Table 4 lists the main expectations.

**Table 4.** The main expectations, how confident we were before the results, and the verdict.

| | Expectation (short) | Confidence | Verdict |
|---|---|---|---|
| H1 | The AURC-vs-start curve is worst at start 0, lowest early in the first phase, and steps up at each drop; rules with similar starts score alike | high | partly: the shape is confirmed; the second half was true by construction, so not a real test |
| H2 | The first drop ends the useful region; starting there (R6) is worse than R0 10% | high on CIFAR-10, medium elsewhere | confirmed: R6 is worse in every seed, on every dataset and k |
| H3 | Diverse selection picks the earliest checkpoints after the start, and ties with random picks from the same window | high | partly: it picks there, but it beats the window control for most rules |
| H4 | Label-free rules do as well as R5, which uses labels | medium | partly: not on CIFAR-100 |
| H5 | No rule clearly beats R0 10% on CIFAR-10; gains, if any, on CIFAR-100 or SVHN | medium | partly: none on CIFAR-10, and on CIFAR-100 every rule other than R0 is worse at k = 3 and 5 |
| P1 | FashionMNIST and GTSRB behave like SVHN: no label-free rule starts after epoch 25 | medium | partly: on FashionMNIST, R1 < 5% waits for the drop |
| P2 | On GTSRB, the rules that start at epochs 0–2 lose to R0 10% | medium | refuted: they win beyond noise |
| P3 | The curve is lowest for a start between epochs 1 and 15, and R6 is worse than R0 10% | medium | partly: on GTSRB the curve is lowest at start 0 at k = 5 and 10, and has no step at the drop |
| P4 | Diverse selection beats the window control, except for starts at epochs 0–5 | medium | partly: it wins for early starts too |
| P5 | SPTD with all checkpoints is at least as good as SR | low | partly: yes on FashionMNIST, no on GTSRB |
| M1 | SPTD on one epoch steps up at the first drop | low | partly: on FashionMNIST; on GTSRB by only 0–2% |
| M2 | J's onset is at epoch 3 or earlier | medium | confirmed |
| M3 | Diverse selection's AURC follows its picks' J (Spearman −0.8 or lower) | medium | partly: fails in one GTSRB seed |
| M4 | The first phase's level of a rule's quantity tells whether the rule starts in that phase, in at least 90% of cases | high | confirmed: 96 of 96 cases |
| M5 | Under 10% of diverse picks cross the next drop at k = 3 | medium | confirmed |
| M6 | No rule beats R0 10% beyond noise | medium | refuted: 17–19 of 22 rules do on GTSRB |

Over all verdicts, Phase 4 had 36 expectations confirmed, 18 partly and 6 refuted; Phase 5 had 30, 9 and 9. The same pattern holds in both phases:
- **Where the rules start, we predicted well:** 30 confirmed, 7 partly, none refuted. Two of the Phase 5 ones (R0 and R6) were true by definition.
- **How well they do, we predicted badly:** 10 confirmed, 6 partly, 7 refuted.

Predicting how well a rule does requires knowing where the useful checkpoints are, which is what section 8 is about.

## 7. Results

### 7.1 Where selection starts matters most

Figure 1 is the central result: diverse selection's test AURC against the epoch it starts from, with each rule's start marked.

![Test AURC of diverse selection against its start epoch, five datasets](../../experiments/analysis/output/figures/start_curve.png)

**Figure 1.** Test AURC of diverse selection (k = 3) against the epoch it starts from. Line: mean of 3 seeds; band: minimum to maximum. Each dot is a rule at its mean start: blue if better than R0 10% in every seed, red if worse in every seed, grey otherwise.

**Table 5.** The same curve at some start epochs (k = 3, test AURC × 1000, mean over seeds).

| Start epoch | 0 | 1 | 2 | 5 | 10 | 20 | 24 | 25 | 30 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 69.1 | 50.8 | 49.4 | 48.5 | 46.9 | 48.0 | 52.9 | 54.4 | 56.0 | 64.8 | 68.4 |
| CIFAR-100 | 246.6 | 231.5 | 215.3 | 211.3 | 209.9 | 214.8 | 221.8 | 232.9 | 250.7 | 282.2 | 299.0 |
| SVHN | 22.7 | 15.0 | 13.2 | 14.3 | 14.8 | 16.3 | 16.7 | 17.8 | 18.1 | 21.0 | 22.6 |
| FashionMNIST | 48.7 | 43.2 | 40.9 | 43.4 | 44.7 | 48.0 | 52.6 | 59.0 | 66.4 | 74.7 | 75.4 |
| GTSRB | 20.8 | 17.8 | 19.5 | 31.9 | 33.9 | 34.8 | 35.3 | 35.2 | 35.5 | 35.7 | 35.7 |

- **Three shapes.**
  - On CIFAR-10, CIFAR-100 and SVHN, the curve is worst at start 0, low through most of the first learning-rate phase, and steps up each time the start passes a drop (H1, H2).
  - On FashionMNIST it is lowest at epoch 2, rises through the first phase, and jumps at the drop.
  - On GTSRB it is lowest at epoch 1 and flat from about epoch 8, with no step at the drop.
- **How much the start matters.** Between the best and the worst start in epochs 0–60, the AURC changes by a factor of 1.4–2.0 at k = 3, 1.5–3.0 at k = 5 and 1.6–5.5 at k = 10.
- **On FashionMNIST and GTSRB, more checkpoints help an early start much more than a late one.** On GTSRB, going from k = 3 to k = 10 lowers the AURC from 20.8 to 6.2 from start 0, but only from 35.5 to 33.4 from start 30. Over starts 0–30, the gap between the best and the worst start shrinks as k grows on the Phase 4 datasets, as we expected (S1), but grows on these two (Q3, refuted).
- **R0 10% is close to the best start on four datasets:** within 1–12% at k = 3. On GTSRB it is 90% above it.

### 7.2 Where the rules start, and how they do

**Table 6.** Each rule's start epoch (whole epochs, mean over seeds) → diverse selection's test AURC at k = 3 (× 1000), with the verdict against R0 10%:
- ++ (−−) better (worse) beyond test noise in every seed;
- \+ (−) better (worse) in every seed by sign only;
- = otherwise.

The verdicts at k = 5 and 10 are in `report_tables.txt` (Appendix B).

| Rule | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB |
|---|---|---|---|---|---|
| R0 0% | 0 → 69.1 −− | 0 → 246.6 −− | 0 → 22.7 −− | 0 → 48.7 − | 0 → 20.8 ++ |
| R0 5% | 5 → 48.5 = | 5 → 211.3 = | 5 → 14.3 = | 5 → 43.4 + | 5 → 31.9 = |
| **R0 10%** | 10 → 46.9 | 10 → 209.9 | 10 → 14.8 | 10 → 44.7 | 10 → 33.9 |
| R0 20% | 20 → 48.0 = | 20 → 214.8 − | 20 → 16.3 −− | 20 → 48.0 − | 20 → 34.8 − |
| R0 30% | 30 → 56.0 −− | 30 → 250.7 −− | 30 → 18.1 −− | 30 → 66.4 −− | 30 → 35.5 −− |
| R1 m = 2, < 5% | 52.0 → 67.5 −− | one seed only (94) | 7.3 → 14.8 = | 25.7 → 62.8 −− | 2.0 → 22.0 ++ |
| R1 m = 2, < 10% | 26.0 → 57.1 −− | 72.0 → 312.6 −− | 3.0 → 13.9 + | 2.0 → 41.3 + | 2.0 → 21.7 ++ |
| R1 m = 2, < 15% | 11.3 → 48.4 = | 51.3 → 294.2 −− | 2.0 → 13.5 + | 2.0 → 41.8 + | 2.0 → 21.7 ++ |
| R1 m = 2, < 20% | 6.7 → 46.0 = | 46.3 → 278.8 −− | 2.0 → 14.0 = | 2.0 → 40.9 + | 2.0 → 20.4 ++ |
| R1 m = 3, < 5% | 53.0 → 68.5 −− | never | 8.3 → 15.1 = | 26.0 → 63.0 −− | 3.0 → 27.0 ++ |
| R1 m = 3, < 10% | 26.0 → 57.1 −− | 73.3 → 312.8 −− | 3.7 → 15.0 = | 3.0 → 43.1 + | 3.0 → 26.8 ++ |
| R1 m = 3, < 15% | 12.7 → 48.7 − | 52.0 → 294.9 −− | 3.0 → 14.2 + | 3.0 → 43.2 + | 3.0 → 26.8 ++ |
| R1 m = 3, < 20% | 7.0 → 45.9 = | 50.3 → 290.4 −− | 3.0 → 14.2 + | 3.0 → 43.2 + | 3.0 → 26.8 ++ |
| R2 < 25% of peak | 14.0 → 47.7 = | 52.0 → 294.9 −− | 3.7 → 15.0 = | 3.0 → 43.1 + | 3.0 → 26.8 ++ |
| R2 < 50% of peak | 4.0 → 48.7 = | 25.3 → 241.0 −− | 3.0 → 14.2 + | 3.0 → 43.2 + | 3.0 → 26.8 ++ |
| R3 knee | 12.7 → 47.7 = | 28.0 → 249.9 −− | 7.7 → 14.6 = | 4.7 → 43.1 + | 4.7 → 31.5 = |
| R4 ≥ 70% | 2.0 → 48.8 − | 25.0 → 238.6 −− | 0.0 → 14.1 = | 0.0 → 39.6 + | 0.0 → 13.9 ++ |
| R4 ≥ 80% | 6.0 → 47.1 = | 39.0 → 257.0 −− | 0.0 → 14.5 = | 0.0 → 40.1 + | 0.0 → 14.9 ++ |
| R4 ≥ 90% | 23.7 → 52.4 − | 74.7 → 317.2 −− | 1.7 → 14.4 = | 1.0 → 41.4 + | 0.0 → 15.6 ++ |
| R5 ≥ 90% of final | 7.7 → 46.7 = | 17.0 → 214.5 − | 1.0 → 14.3 + | 0.0 → 40.5 + | 0.0 → 15.6 ++ |
| R5 ≥ 95% of final | 16.7 → 47.2 = | 25.0 → 238.6 −− | 2.0 → 13.9 = | 0.3 → 42.0 + | 0.0 → 15.7 ++ |
| R5 ≥ 98% of final | 25.0 → 56.5 −− | 32.0 → 254.0 −− | 5.7 → 14.8 = | 2.7 → 42.1 + | 1.0 → 17.3 ++ |
| R6 first drop | 25 → 54.4 −− | 25 → 232.9 −− | 25 → 17.8 −− | 25 → 59.0 −− | 25 → 35.2 − |

**Table 7.** Rules better or worse than R0 10% in every seed, at k = 3 / 5 / 10, out of the rules that start in every seed. In brackets: how many of them beyond noise.

| Dataset (rules compared) | Better | Worse |
|---|---|---|
| CIFAR-10 (22) | 0 / 0 / 0 (0 / 0 / 0) | 11 / 10 / 16 (8 / 8 / 9) |
| CIFAR-100 (20) | 0 / 0 / 0 (0 / 0 / 0) | 19 / 19 / 17 (17 / 17 / 16) |
| SVHN (22) | 6 / 4 / 0 (0 / 0 / 0) | 4 / 4 / 8 (4 / 3 / 3) |
| FashionMNIST (22) | 16 / 16 / 15 (0 / 8 / 3) | 6 / 4 / 5 (4 / 4 / 4) |
| GTSRB (22) | 17 / 19 / 19 (17 / 19 / 18) | 3 / 3 / 3 (1 / 0 / 2) |

- **On the Phase 4 datasets, no rule beats R0 10% beyond noise.**
  - On CIFAR-10 and SVHN, every rule that starts between epochs 1 and 17 ties with it, or differs only within noise. At k = 3, the rules worse beyond noise are those that start at the first checkpoint or at the first drop or later, plus R0 20% on SVHN.
  - On CIFAR-100, every label-free rule starts at epoch 25 or later, and every one is worse beyond noise, at every k.
- **On the Phase 5 datasets, most rules beat it.**
  - On GTSRB, 17–19 of 22 rules do, beyond noise, at each k.
  - On FashionMNIST, every rule that starts in epochs 0–5 except R0 0% (16 rules) is better in every seed at k = 3, by 3–11%. They are better beyond noise only at k = 5 (8 rules) and k = 10 (3).
- **The best fixed fraction depends on the dataset:** 5–20% on the Phase 4 datasets, depending on k, 5% on FashionMNIST, and 0% on GTSRB.
- **Choosing a rule's setting on validation works, except where validation leaks.**
  - For each rule, the setting with the lowest validation AURC lands within 10% of that rule's best setting on test in all 45 Phase 4 cases, 15 of 15 on FashionMNIST, and 13 of 15 on GTSRB.
  - Validation ranks the start epochs as test does: Spearman 0.90–0.98 on the Phase 4 datasets, 0.97–0.99 on FashionMNIST.
  - On GTSRB, where validation leaks, the correlation is −0.14 to 0.61.

### 7.3 Diversity, against picks from the same part of training

**Table 8.** Number of rules for which diverse selection is better than a control with the same start in every seed, at k = 3 / 5 / 10. Last column: the share of its advantage over the window control that comes from staying before the next drop (section 8.6).

| Dataset (rules) | vs random in 25 epochs | vs random after the start | vs evenly spaced after the start | Share from staying before the drop |
|---|---|---|---|---|
| CIFAR-10 (23) | 21 / 20 / 15 | 22 / 22 / 22 | 21 / 21 / 20 | 50 / 46 / 62% |
| CIFAR-100 (21) | 20 / 20 / 20 | 21 / 21 / 21 | 17 / 18 / 19 | 47 / 45 / 47% |
| SVHN (23) | 22 / 20 / 15 | 22 / 22 / 23 | 16 / 19 / 19 | 29 / 32 / 38% |
| FashionMNIST (23) | 22 / 22 / 21 | 23 / 23 / 23 | 23 / 23 / 23 | 26 / 28 / 31% |
| GTSRB (23) | 22 / 21 / 22 | 22 / 20 / 21 | 19 / 20 / 20 | 3 / 3 / 2% |

- **Diverse selection beats random picks from the same 25-epoch window** for 15–22 of the 23 rules (20 of 21 on CIFAR-100). We expected a tie (H3), from our first run, whose validation images were augmented.
- **Where it loses to the window control in every seed,** the start is at epoch 5 or earlier: 0–4 rules per dataset and k. Most are R0 0%, whose picks include checkpoint 0. On GTSRB it never loses.
- **Against picks over the whole run:**
  - Diverse selection after R0 10% beats evenly spaced picks over the run in every seed, on every dataset, at every k (S6, Q1). That baseline includes checkpoint 0, though, so it uses one checkpoint fewer in effect.
  - Against random picks over the whole run, which almost never include checkpoint 0, diverse selection still wins in every seed on the four other datasets at every k.
  - On GTSRB, against random picks, it ties at k = 3 and loses at k = 5 and 10. There, epoch 10 is already past the useful checkpoints (section 8.1), and random picks sometimes land in the first epochs.

### 7.4 SPTD with all checkpoints, against SR

**Table 9.** SPTD with all checkpoints against SR: test AURC × 1000 (mean over seeds), and the difference per seed with its 95% paired bootstrap interval.

| Dataset | SPTD | SR | SPTD − SR, per seed [95% interval] | Verdict |
|---|---|---|---|---|
| CIFAR-10 | 18.2 | 18.4 | −0.70 [−1.52, 0.18]; +0.20 [−1.14, 1.62]; −0.26 [−1.55, 1.22] | tie |
| CIFAR-100 | 146.7 | 147.7 | −1.63 [−3.77, 0.48]; −0.44 [−2.48, 1.74]; −0.92 [−2.71, 1.03] | SPTD lower in every seed, within noise |
| SVHN | 5.1 | 7.6 | −2.48 [−3.42, −1.55]; −2.38 [−3.42, −1.42]; −2.85 [−4.02, −1.70] | SPTD better beyond noise |
| FashionMNIST | 13.1 | 14.4 | −0.95 [−1.97, −0.02]; −1.81 [−3.22, −0.38]; −1.23 [−2.34, −0.10] | SPTD better beyond noise |
| GTSRB | 4.1 | 2.5 | +1.67 [0.39, 2.78]; +1.35 [0.12, 2.50]; +1.74 [0.71, 2.79] | SR better beyond noise |

With all its checkpoints, SPTD is better than SR beyond noise on two datasets, ties on two, and is worse on GTSRB. In these runs it is competitive with SR, as the paper reports, but not uniformly better.

## 8. Analysis: what worked, what didn't, and why

### 8.1 What makes a checkpoint useful

A checkpoint helps SPTD when it disagrees with the final model on the model's errors (high TPR) but not on its correct predictions (low FPR), that is, when its separation $J$ is high. Figure 2 shows both rates through training, and Table 10 gives $J$ and SPTD on one epoch's checkpoints.

![TPR and FPR of each checkpoint through training, five datasets](../../experiments/analysis/output/figures/separation.png)

**Figure 2.** For each checkpoint, the share of the final model's errors (TPR, coloured) and of its correct predictions (FPR, grey) on which it disagrees with the final model. Test, mean of 3 seeds.

**Table 10.** Separation $J$ (%) and test AURC × 1000 of SPTD using one epoch's checkpoints only. Test, mean over the epoch's checkpoints and over seeds. A random ranking would score 105, 375, 41, 81 and 40.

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

**How J evolves.**
- **J rises fast at first.** The first checkpoints disagree with the final model almost everywhere, on its correct predictions too, so FPR is high. FPR then falls fast. $J$ reaches its onset (90% of its first-phase maximum) at epochs 0–1 on FashionMNIST and GTSRB, 1 on SVHN, 2–4 on CIFAR-10 and 7–8 on CIFAR-100.
- **How long it stays high depends on the dataset.**
  - On CIFAR-10, CIFAR-100 and SVHN, $J$ stays near its peak until the first drop. TPR then falls at every drop: fewer of the final model's errors are still predicted differently.
  - On FashionMNIST, $J$ falls slowly through the first phase (36.0% at epoch 1, 23.2% at 24), then sharply at the drop (14.1%).
  - On GTSRB it collapses within a few epochs: 37.7% at epoch 1, 9.5% at epoch 10. From epoch 10 on, the checkpoints disagree with the final model on only 6–10% of its errors: they make the same mistakes.
- **SPTD on one epoch follows J** (Figure 3).
  - Over the last 15 epochs of the second phase it is 1.24–1.29 times worse than over those of the first on the Phase 4 datasets, and 2.23 times worse on FashionMNIST.
  - On GTSRB the ratio is 1.01. There is no step because the signal is gone before the drop: from about epoch 8 on, SPTD on one epoch's checkpoints scores 33–35, closer to a random ranking (40) than to its level in epoch 0 (8.5).

![SPTD on one epoch's checkpoints, relative to its first-phase level](../../experiments/analysis/output/figures/one_epoch_staircase.png)

**Figure 3.** Test AURC of SPTD on one epoch's checkpoints, divided by its mean over epochs 10–24 (mean of 3 seeds). It steps up at the learning-rate drops, except on GTSRB.

**Why the learning-rate drops matter (suspected, not tested).** With a smaller learning rate, each SGD step moves the model less, so it stops oscillating on contested points and commits to its final answers, wrong ones included. On CIFAR-10, the share of the final model's errors whose prediction changes within an epoch falls from 78% to 61% at the first drop. In the training code, nothing but the learning-rate schedule is tied to epochs 25, 50 and 75, and on the four datasets with steps, the steps line up with those epochs. Only a run with another schedule would show that the drops cause them, and we didn't do one.

**Why FashionMNIST and GTSRB settle early (likely, not isolated).** Both were trained without data augmentation, unlike CIFAR and SVHN. On GTSRB, validation, whose images have near-duplicates in training, is 99% accurate from epoch 1.5–2.5, so the model fits its training images within two or three epochs. We didn't train either dataset with augmentation, so these runs can't separate the effect of the dataset from that of augmentation.

### 8.2 The AURC-vs-start curve follows what diverse selection picks

Diverse selection takes checkpoint $T-2$ plus checkpoints soon after its start: in Phase 4, its first pick was within 2 epochs of the start in 84–98% of cases. So its AURC should follow the separation of those picks. Across starts 0–60, the AURC is rank-correlated with the mean $J$ of the picks ($T-2$ left out):
- −0.88 to −1.00 in all 27 combinations of dataset, k and seed of Phase 4;
- −0.97 to −0.99 on FashionMNIST;
- −0.85 to −0.93 on GTSRB, except in seed 43 (−0.37 to −0.69).

The GTSRB exception is not a failure of the explanation. Over starts 0–10, the correlation is −0.88 to −0.99 in every seed and at every k. Beyond epoch 10, neither quantity moves much: within a seed, the AURC varies by 1.3–3.6 and $J$ by 1.6–5.3 points. Their ranking there is noise, and in seed 43 it drags down the correlation over 0–60.

So the curve is lowest where the picks' $J$ is highest: between the onset and the first drop on CIFAR and SVHN, and in the first epochs on FashionMNIST and GTSRB.

### 8.3 What the rules measure: when the validation predictions settle

![R1's quantity on validation through training, with the thresholds and where R1 starts](../../experiments/analysis/output/figures/rule_quantity.png)

**Figure 4.** R1's quantity (the one-epoch change rate on validation, averaged over the last 2 epochs) through training, log scale. Dots: where R1 starts, for each threshold and seed.

**The rules' quantities are nearly flat within a learning-rate phase, and move in steps at the drops** (Figure 4). So a rule starts in the first phase exactly when the first phase's level of its quantity meets its threshold:
- this holds in 236 of 240 cases: every run and every setting of R1, R2, R4 and R5 (M4);
- the 4 exceptions are CIFAR-10 settings whose first-phase level is within about 2 points of the threshold.

The settings that start in the first phase in every seed are:
- all 16 on SVHN and GTSRB;
- 14 of 16 on FashionMNIST;
- 10 of 16 on CIFAR-10;
- 1 of 16 on CIFAR-100.

The others wait for a drop, and start just after one: 61% of R1–R5's starts on CIFAR-100 fall within 3 epochs after a drop, against 9% by chance.

**Why CIFAR-100's quantities sit so far from the thresholds.** At the end of the first phase (validation, epochs 20–24):
- 36.1% of CIFAR-100's validation points change prediction from one epoch to the next, against 13.3% on CIFAR-10;
- 77% of that gap comes from the points the final model gets wrong. CIFAR-100 has four times as many, and each changes more often;
- half of all its changes are switches from one wrong class to another, against 19% on CIFAR-10.

These switches on the final model's errors are exactly SPTD's signal (high TPR). So the change rate can fall below the thresholds only when SPTD's signal fades, which in these runs happens at the drops.

**Why R5 ≥ 90% is the exception on CIFAR-100.** Accuracy doesn't see switches between wrong classes, and its right-to-wrong and wrong-to-right changes nearly cancel. So it levels off in the first phase at 90–93% of its final value, just past the threshold, and R5 ≥ 90% starts at epoch 17. Even so, it is worse than R0 10% in every seed at k = 3 and 5, within noise.

**FashionMNIST shows the same mechanism in a mild form.**
- R1 < 5% waits for the drop (epochs 25–26), because R1's quantity levels off at 6.3–6.5% at the end of the first phase.
- 72–77% of those late changes are on T-shirts, pullovers, coats and shirts, which are 40–41% of the points.
- Unlike on CIFAR-100, they go mostly between the right class and a wrong one. Only the strictest threshold is affected.

### 8.4 One mechanism, opposite outcomes

The label-free rules start when the validation predictions settle. Whether that is a good start depends on when the useful checkpoints end:
- **CIFAR-100: settling comes long after them.** The useful checkpoints run from $J$'s onset (epoch 7–8) to epoch 24, and the rules start at epochs 25–75. Every label-free rule loses to R0 10%.
- **GTSRB: settling comes right at them.** Validation settles within the first epochs, and every label-free rule starts by epoch 5, while the useful checkpoints are in epochs 0–2. Most rules beat R0 10% beyond noise, and each epoch of delay costs a lot (k = 3, against 33.9 for R0 10%):
  - R4 ≥ 70% starts in epoch 0 and scores 13.9;
  - R1 with m = 2 starts at epochs 2.3–2.7 and scores 20.4–22.0;
  - R1 with m = 3 and R2 start at 3.3–3.7 and score 26.8–27.0;
  - R3 starts at 4.3–5.5 and scores 31.5.
- **FashionMNIST:** every label-free rule but R1 < 5% starts by epoch 5. The curve is lowest at epoch 2 and rises slowly through the first phase, so the early rules are better than R0 10% in every seed, mostly within noise.
- **CIFAR-10 and SVHN:** the useful region is wide (onset to epoch 25), and most rules and R0 10% land inside it. They tie.

This also explains when a fixed fraction works. Epoch 10 falls inside the useful region of four datasets, but GTSRB's useful checkpoints are over by then. The rules adapt to the dataset, but to the wrong event: settling, not the end of the useful checkpoints. When the two coincide they help; when settling comes too late, they hurt.

### 8.5 Starting too early costs only at the very first checkpoints

From Phase 4 we expected an early start to hurt everywhere (P2): diverse selection would pick near-random checkpoints. On FashionMNIST and GTSRB, R4 ≥ 70% starts one or two checkpoints into training and is among the best rules. What costs is the very first checkpoint:
- **Checkpoint 0 is useless twice over.** It is taken after one SGD step, so it is near random (1–13% test accuracy) and separates nothing ($J$ between −2% and 3%). On top of that, its weight in SPTD's score is 0.
- **R0 0% wastes a pick on it.** From R0 0%, and from start 0 on the curve, diverse selection picks checkpoint 0 in 93% of cases, because it is the farthest from $T-2$. On GTSRB, R0 0% keeps checkpoints 0, 1–2 and $T-2$ and scores 20.8. R4 ≥ 70% keeps checkpoints 2 and 3 (70–91% accurate on validation) and $T-2$ and scores 13.9. On FashionMNIST the two score 48.7 and 39.6.
- **Early starts cost more where $J$ rises slowly.** On CIFAR-10, R4 ≥ 70% starts at epoch 2.4–2.6, at or before $J$'s onset (FPR is still 28% at epoch 2). It is worse than R0 10% in every seed at every k, and beyond noise at k = 10. On SVHN, where $J$ is near its maximum after one epoch, the rules that start half-way through epoch 0 tie with R0 10% at k = 3 and 5, and are worse within noise at k = 10.

So the part of the initial stage that has to be skipped is short: the first checkpoint or two on FashionMNIST and GTSRB, about one epoch on SVHN, 2–4 epochs on CIFAR-10 and 7–8 on CIFAR-100.

### 8.6 What diversity adds

![Where diverse selection picks, for some rules](../../experiments/analysis/output/figures/picks.png)

**Figure 5.** Where diverse selection's picks fall after some rules' starts (k = 5, seed 42; checkpoint $T-2$, picked every time, not drawn).

**Diverse selection stays before the next drop by itself.** Farthest-first starts from $T-2$. After each drop the checkpoints are closer to it, so they are rarely chosen (Figure 5). At k = 3, the share of picks in a later learning-rate phase than the start is:
- for diverse selection: 0.0% on CIFAR-10, 2.4% on CIFAR-100, 0.0% on SVHN and FashionMNIST, and 2.2% on GTSRB;
- for the window control: 29.7%, 25.7%, 18.5%, 12.5% and 14.1%.

**That explains part of its advantage.** We split the gap to the window control in three, with the controls of section 4.3:
- staying before the drop: 45–62% of it on CIFAR, 29–38% on SVHN, 26–31% on FashionMNIST and 2–3% on GTSRB, where the curve has no step at the drop (Table 8);
- even spacing instead of random picks within the phase;
- what farthest-first adds beyond even spacing.

**Evenly spaced picks within the start's phase come close on CIFAR and SVHN.** Diverse selection beats them in every seed for only 7–10 of 23 rules on CIFAR-10, 7–15 of 21 on CIFAR-100 and 7–9 of 23 on SVHN, depending on k. On FashionMNIST and GTSRB it beats them for 17–21 of 23.

**The rest comes from where the picks go within the phase.** Diverse picks are not individually better: on the Phase 4 datasets, their mean $J$ is within one point of that of random picks to the next drop. But together they flag more points, and the points none of them flags have fewer errors. This matters because the unflagged points are accepted first, and AURC weighs an error by how early it is accepted: an error at rank $r$ of $n$ adds about $\ln(n/r)/n$. At k = 3, mean over rules:

| | Diverse | Evenly spaced to the next drop | Random in 25 epochs |
|---|---|---|---|
| CIFAR-10: unflagged points (their error rate) | 75.1% (4.6%) | 81.3% (4.9%) | 83.7% (5.2%) |
| CIFAR-100 | 66.5% (23.1%) | 68.5% (23.8%) | 71.2% (25.0%) |
| SVHN | 86.1% (1.4%) | 91.1% (1.5%) | 93.6% (1.6%) |

**On FashionMNIST and GTSRB its preference for early checkpoints helps directly.** There the earliest checkpoints after the first few are the most useful.
- At k = 3, diverse picks have $J$ = 30.4% on FashionMNIST and 25.5% on GTSRB, against 24.1% and 9.6% for the window control.
- On GTSRB, the window control's picks give a score of 0 to 98.2% of the test points.

The same preference costs when the first checkpoints after the start are poor, as from start 0, where most of its losses to the window control are (section 7.3).

**What this changes from our first look.** Phase 1 concluded that diversity adds nothing beyond the training phase. That came from one run whose validation images were augmented, and it doesn't hold here.

### 8.7 SPTD with all checkpoints against SR

- **On SVHN, SPTD flags errors that SR is confident about.** Take SR's most confident errors (below the median point's uncertainty), 6–7% of its errors. SPTD places them at the 64th–67th percentile of uncertainty, SR at the 26th–29th. The training dynamics flag errors whose final softmax looks confident.
- **On GTSRB, SR separates errors better.** Its AUROC is 0.97 against 0.94, and at 50% coverage its selective risk is 0.04% against 0.20%.
- **One explanation, ruled out.** SPTD's weights give epochs 0–4, where GTSRB's useful checkpoints are, under 0.001% of the total weight. But with equal weights, SPTD with all checkpoints gets worse (4.1–5.1 against 3.7–4.4), and with equal weights on epochs 0–4 only, also worse (4.2–5.3). This check was added after seeing the results. We have not found why SR does better on GTSRB, and report it as observed.

### 8.8 Which rules hold up on all five datasets (exploratory)

This analysis was not planned. We did it after seeing the Phase 5 results, and it uses test results, so it describes these 15 runs and can't pick a rule for new ones. For each rule, Table 11 gives how far diverse selection after it lands above the lowest point of its dataset's AURC-vs-start curve, in % of that point, from means over seeds. A rule that starts part-way through epoch 0 can land below the curve, which only has whole-epoch starts; hence the negative values.

**Table 11.** Distance from the best start (%), at k = 3 per dataset, and the worst over the five datasets at each k.

| Rule | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB | Worst, k = 3 | k = 5 | k = 10 |
|---|---|---|---|---|---|---|---|---|
| R5 ≥ 90% of final | 1.7 | 3.1 | 8.1 | −0.9 | −12.5 | **8.1** | **14.3** | **8.6** |
| R4 ≥ 70% | 6.1 | 14.7 | 6.6 | −3.2 | −21.9 | 14.7 | 16.9 | 23.7 |
| R5 ≥ 95% of final | 2.7 | 14.7 | 5.2 | 2.8 | −11.7 | 14.7 | 16.9 | 16.2 |
| R4 ≥ 80% | 2.6 | 23.5 | 9.6 | −2.1 | −16.1 | 23.5 | 24.7 | 22.0 |
| R1 m = 2, < 20% | 0.1 | 34.0 | 5.8 | 0.0 | 14.7 | 34.0 | 40.2 | 122.1 |
| R2 < 50% of peak | 5.9 | 15.9 | 7.3 | 5.6 | 50.4 | 50.4 | 94.6 | 231.3 |
| R3 knee | 3.8 | 20.1 | 10.5 | 5.4 | 76.8 | 76.8 | 155.2 | 359.9 |
| R0 0% | 50.2 | 18.5 | 71.6 | 19.1 | 16.5 | 71.6 | 51.7 | 45.1 |
| R0 10% | 2.0 | 0.9 | 12.1 | 9.3 | 90.5 | 90.5 | 182.4 | 408.4 |
| R6 first drop | 18.3 | 11.9 | 34.2 | 44.2 | 97.3 | 97.3 | 195.0 | 440.2 |

- **R5 ≥ 90% of the final validation accuracy** stays within 15% of the best start on every dataset at every k. It uses labels.
- **Of the label-free rules, R4 ≥ 70% and ≥ 80% hold up best.** Both stay within 25% of the best start on every dataset at every k. Every other label-free rule lands at least 34% above it on some dataset at k = 3.
- **No fixed fraction works on all five.** R0 10% is within 12% on four datasets at k = 3, but 90–408% above on GTSRB. R0 0%, the best fraction on GTSRB, is 50–72% above on CIFAR-10 and SVHN.
- **Why these rules hold up.** Their thresholds are low enough to be met in the first learning-rate phase on four datasets, before the useful checkpoints end. On CIFAR-100 only R5 ≥ 90%'s is (epoch 17), because accuracy doesn't see switches between wrong classes (section 8.3). R4 ≥ 70% and ≥ 80% start at epochs 25 and 39 there, which gives their worst cases, except R4 ≥ 70%'s at k = 10: CIFAR-10, where it starts at or before $J$'s onset (section 8.5).
- **What this doesn't show.** These two rules were picked out after seeing all five datasets, and the five share one architecture and one schedule. Whether they hold up elsewhere is a prediction to test on new datasets, not a result.

## 9. Discussion

### 9.1 Answer to the research question

In these 15 runs:
1. **The initial stage that matters for SPTD ends at about $J$'s onset,** once checkpoints have mostly stopped disagreeing with the final model on its correct predictions. It is short and depends on the dataset: the first checkpoint or two on FashionMNIST and GTSRB, about one epoch on SVHN, 2–4 epochs on CIFAR-10 and 7–8 on CIFAR-100.
2. **Only the first checkpoints are too early, but every start after the useful checkpoints is too late.** The useful checkpoints end by the first learning-rate drop on four datasets, and around epoch 8 on GTSRB. Starting at epoch 60 costs 1.4–2.0 times the best start's AURC at k = 3 and 1.6–5.4 times at k = 10; starting at epoch 0 costs 1.2–1.7 times at k = 3 and at most 1.5 times at k = 10.
3. **Detecting the start from how stable the validation predictions are (R1–R4) measures settling, not the onset.** It works when settling comes before the useful checkpoints end: GTSRB, FashionMNIST, SVHN, and CIFAR-10 for most settings. It fails when settling comes later (CIFAR-100). A fixed fraction fails in the opposite case (GTSRB).
4. **Over all five datasets (exploratory),** low thresholds on agreement with the final model (R4 ≥ 70% or 80%) come closest to the best start without labels: within 25% everywhere. They are a candidate, to be tested on new datasets.
5. **Diversity adds something beyond the training phase:**
   - about half of its advantage over random picks from the same window on CIFAR, a third on SVHN and a quarter to a third on FashionMNIST comes from staying before the next drop;
   - the rest comes from picks that, together, leave fewer errors unflagged. Evenly spaced picks within the same phase come close on CIFAR and SVHN, but not on FashionMNIST and GTSRB, where the earliest checkpoints are the most useful.

The practical value is limited. At k ≤ 10, even the best rule's diverse selection stays 1.1–2.4 times above SR's AURC on every dataset. Choosing checkpoints well narrows SPTD's gap at small budgets, but doesn't close it.

### 9.2 Limits of this study

- **One setup.** One architecture (ResNet-18), one optimiser and step schedule, 100 epochs instead of the paper's 200, and 3 seeds per dataset. The end of the useful region is tied to the step schedule in four datasets, and we ran no other schedule.
- **Augmentation is confounded with the dataset.** FashionMNIST and GTSRB were trained without augmentation, so the differences between the two phases may come from that, not from the datasets.
- **GTSRB's validation set leaks,** and its images come from a third-party copy. Its validation predictions settle within the first epochs, so every rule starts by epoch 5, and validation no longer ranks the start epochs as test does. The early starts didn't hurt here, because the useful checkpoints happen to be early too, but they would have if those had come later.
- **The diagnostics use labels.** They explain results; they can't select checkpoints.
- **$J$ summarises single checkpoints.** SPTD combines several, with weights. $J$ explains how the start curve is ordered, but it is not a model of the AURC. Some cases it doesn't explain: diverse selection against evenly spaced picks for some early starts.
- **Some analyses were added after seeing the results:** section 8.8, and the checks marked as such in section 8. They describe these runs.
- **The verdict criteria are strict, with 3 seeds.** "Better in every seed" and "beyond noise in every seed" make ties likely. The bootstrap covers test sampling only.
- **Two of our expectations couldn't have failed.** Half of H1, and S4, were true by construction: two rules with the same start give the same picks. We should have seen this when writing them.
- **The evenly spaced whole-run baseline includes checkpoint 0.** That checkpoint has weight 0, so the baseline uses one checkpoint fewer than its budget. We noticed this while writing this report. Against random whole-run picks, the conclusion holds except on GTSRB (section 7.3).
- **Selection happens after training.** Diverse selection, R4 and R5 need the final model, and R2 and R3 the whole run's change-rate curve, so the candidate checkpoints must be kept until training ends. The saving is at inference ($k + 1$ forward passes instead of $T$) and in long-term storage.

## 10. Side findings

- **Softmax Response in float32 ties many points.** The released code computes SR's score as $1 - \max_y p$ in float32. On our first run, the top probability was exactly 1.0 for 57.1% of the test points, so they tie at 0 and no coverage below 57% can be chosen. Summing the other probabilities gives the same quantity without ties: an exact AURC of 0.0175 instead of 0.0198. The paper's Table 1 shows a plateau that fits this, with SR's accuracy on CIFAR-10 flat at 98.5–98.7% from 70% coverage down to 10%. We haven't confirmed how the paper computed SR.
- **The released code's AURC is an approximation.** It uses 100,000 thresholds spaced evenly between 0 and the highest score, so scores closer together than 1/100,000 of the maximum can fall into the same step and count as tied. For SPTD's scores this doesn't matter (within 0.0002), but for the stable SR score it does: 0.0213 instead of the exact 0.0175. We use the exact AURC throughout.
- **The weighting exponent barely matters.** On our first run, κ = 1, 2 and 3 gave the same AURC to within 0.0003, for every subset we studied.
- **The entropy term** that the code adds to every method's loss (section 2.3) is not in the paper's description of SPTD.

## 11. Conclusion and future work

SPTD's information is not spread evenly over training. In our runs, it sits in checkpoints that already agree with the final model on its correct predictions but not on its errors. Those come early: from a dataset-dependent onset until the first learning-rate drop on CIFAR and SVHN, fading through the first phase on FashionMNIST, and only in the first epochs on GTSRB. The rules we built to detect the end of the initial stage measure something related but different: when the predictions settle. That made them fail on CIFAR-100 and succeed on GTSRB, through the same mechanism. A fixed warmup fraction works only while the useful region is wide enough to contain it. Diverse selection does more than find the right phase, contrary to our first conclusion, though evenly spaced picks within that phase come close on CIFAR and SVHN.

Next steps:
- **Test the exploratory finding on new data.** Two more datasets, Stanford Cars and Food-101, are planned. Before analysing them, we will commit the prediction that R4 ≥ 70% and R5 ≥ 90% land within 25% of the best start on both.
- **A label-free proxy for the onset.** For example, the change rate among points the model is already confident about, which would track the fall in FPR rather than the end of all change.
- **Another learning-rate schedule** (cosine or constant), to test whether the drops cause the steps.
- **FashionMNIST and GTSRB with augmentation,** to separate the dataset from the training recipe.

## References

- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS*.
- Geifman, Y., Uziel, G., & El-Yaniv, R. (2019). Bias-reduced uncertainty estimation for deep neural classifiers. *ICLR*.
- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science*, 38, 293–306.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images.* Technical report, University of Toronto.
- Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B., & Ng, A. Y. (2011). Reading digits in natural images with unsupervised feature learning. *NIPS Workshop on Deep Learning and Unsupervised Feature Learning*.
- Rabanser, S., et al. (2025). Selective prediction via training dynamics. *Transactions on Machine Learning Research*. arXiv:2205.13532.
- Satopää, V., Albrecht, J., Irwin, D., & Raghavan, B. (2011). Finding a "Kneedle" in a haystack: detecting knee points in system behavior. *ICDCS Workshops*.
- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*, 32, 323–332.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv:1708.07747.

## Appendix A. Reproducibility audit of the released code

The full notes, in Portuguese, are in `docs/reproducibility_notes.md`. Every change to the authors' code is listed there.

**Table 12.** Problems found in the released code, and what we did.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Training is stable at first (62% accuracy after 3 epochs), then diverges: the loss becomes NaN and accuracy falls to chance | The code's defaults (learning rate 0.1, weight decay $5 \cdot 10^{-4}$) differ from the paper's ($10^{-2}$ and $10^{-4}$, Sec. 4.1) | Pass the paper's values |
| 2 | NaN loss even with the entropy term's weight set to 0 | $\log 0$ when a softmax probability underflows to 0, and $0 \cdot (-\infty)$ = NaN | $\log(p + 10^{-12})$ |
| 3 | A crash when the validation predictions are concatenated | Validation was recorded once per epoch, as 1-D tensors, while test was recorded every 50 mini-batches | First `stack` instead of `cat`; later, validation is recorded at the same checkpoints as test, so both have $T$ checkpoints |
| 4 | A new 100-epoch run "finishes" in seconds, at 10% accuracy | The results folder ignored the training settings, so an earlier, failed run's model was silently reloaded | Folder names include every training setting and a results version; each run saves its `config.json` |
| 5 | Settings chosen on validation don't carry over to test | Validation images were augmented like training images (random crops and flips) | Validation uses the test transform |
| 6 | `import wandb` fails in a fresh environment | Unpinned dependencies (`sentry-sdk` 2.x, new `setuptools`) | Pin `sentry-sdk<2` and `setuptools<70`. On the cluster's H100 GPUs, use the CUDA 11.8 build of the same PyTorch |

We also save the true labels and the final model's softmax outputs, used for SR.

## Appendix B. Where the numbers come from

All scripts are in `experiments/analysis/` and are run from the repository root, in this order: `run_pipeline.py`, `deep_analysis.py`, `check_expectations.py`, `phase5_posthoc.py`, `report_tables.py`, `deep_figures.py`. Their outputs are in `experiments/analysis/output/`.

**Table 13.** Sources of the numbers in this report.

| In this report | Script | Output file | Working document with the details |
|---|---|---|---|
| Tables 1, 3, 5–10; section 8.5 (checkpoint 0) | `report_tables.py` | `report_tables.txt` | — |
| Section 6 and Table 4, Phase 4 | `check_expectations.py` | `check_expectations.txt` | `expectations.md`, `results_vs_expectations.md` |
| Section 6 and Table 4, Phase 5 | `check_expectations.py` | `check_expectations_phase5.txt` | `expectations_phase5.md`, `results_vs_expectations_phase5.md` |
| Section 8 diagnostics | `deep_analysis.py` | `deep_analysis.txt`, `deep_analysis_phase5.txt`, `deep/*.csv` | `deep_analysis.md`; section 7 of `results_vs_expectations_phase5.md` |
| Post hoc checks in sections 8.4 and 8.7 | `phase5_posthoc.py` | `phase5_posthoc.txt` | `results_vs_expectations_phase5.md`, section 7 |
| Table 11 | `check_expectations.py` (`rule_regret`) | end of `check_expectations_phase5.txt` | `results_vs_expectations_phase5.md`, section 8 |
| Figures 1–5 | `deep_figures.py` | `figures/` | — |
| Sections 2.2, 3 (our first run) and 10 | `sanity_checks.py` | printed | `notebooks/diverse_checkpoint_selection.ipynb`; `docs/next_steps.md`, section 1 |

`notebooks/results.ipynb` shows most of these tables, read from the same outputs; the tables of ties and of checkpoint 0 are only in `report_tables.txt`.
