# Can a few diverse checkpoints replace all of them? Checkpoint selection for SPTD, and where it should start

*Advanced Topics in Machine Learning, MSc in Artificial Intelligence. Group project report, draft of 2026-12-06.*

> **For the group, not part of the report text.** Third draft (2026-12-06), with Food-101 and Stanford Cars (task 5.3) added to every section; the second (task 6.5) re-centered the report on the starting question. This text is also the notebook `submission/report.ipynb`, which runs the analysis on the recorded predictions and computes every table and figure in the cell under its caption. After editing this file, rebuild the notebook with `experiments/analysis/build_notebook.py` (the submission README says how). Every number comes from a file in `experiments/analysis/output/`, listed in Appendix B. Before submitting:
> - add the authors, and check the course's format and length limits. If it must be shorter, the easiest cuts are Appendix C, section 8.8 and section 10, then Tables 14 and 15;
> - check the quotes, section numbers and table numbers of the paper against the PDF. They come from the arXiv v4 HTML version;
> - section 2.4, the literature review (2026-12-05): check what it says of each paper against the paper's full text; it was written from their abstracts, and from the full text for VoG, forgetting events and data maps. How the papers were found and chosen is in `literature_search.md`.
>
> This document replaces the drafts `limitation.md`, `setup.md` and `metrics.md`, which stay as earlier versions.

## Abstract

Selective Prediction via Training Dynamics (SPTD; Rabanser et al., 2025) scores a prediction by how often the checkpoints saved during training disagree with the final model. Scoring one input takes a forward pass through every stored checkpoint: 200–1,100 in our runs. We ask how close a few checkpoints chosen for diversity (farthest-first on validation predictions; 20 or fewer, 50 at most) get SPTD to its result with all of them, and what that selection needs to work. We study 21 ResNet-18 runs on seven image datasets (CIFAR-10, CIFAR-100, SVHN, FashionMNIST, GTSRB, Food-101 and Stanford Cars, 3 seeds each), against expectations committed before each of four rounds of results. In these runs, the answer is mostly no. Only on CIFAR-100 do a few diverse checkpoints come within 10% of the test AURC of all of them: 15 of 800, in every seed. On CIFAR-10, SVHN, FashionMNIST and GTSRB, the best of four selections with 50 checkpoints stays 13–26% above all checkpoints. On Food-101, which we expected to behave like CIFAR-100, only evenly spaced checkpoints get within 10%, with 30 or 50, and they beat diverse ones from 10 checkpoints on. Stanford Cars' runs didn't train (4% test accuracy), so they can't answer the question. Softmax Response, with one forward pass, does as well as or better than every selection of 50 or fewer on five of the six datasets that trained. On the other five, diverse selection is the best of the four selections at every budget up to 50. With three checkpoints, it works best after a short initial stage: started at epoch 0, it usually spends a pick on checkpoint 0, which is near random and has no weight in the score. But where it starts also sets a floor that no budget removes. Without the first 10% of training, even all the remaining checkpoints are 15–23% worse on SVHN and FashionMNIST, and 6.3–6.8 times worse on GTSRB, where checkpoints with almost no weight in SPTD's score carry most of its ranking. On Food-101, diverse selection picks checkpoints from the first 20 epochs, while the model is still leaving an early state with most images in one class; they disagree with the final model on its correct predictions as well as on its errors. Rules that detect the start from the training dynamics measure when the validation predictions settle (236 of 240 cases on the first five datasets), which is too late on CIFAR-100 and at the right time on GTSRB.

## 1. Introduction

A selective classifier may abstain. It predicts when it is confident enough and rejects the rest, trading coverage for a lower error rate on what it accepts (Geifman & El-Yaniv, 2017). *Selective Prediction via Training Dynamics* (SPTD; Rabanser et al., 2025) gets this confidence from the training run itself. It keeps the checkpoints of training, and scores a test point by how often, and how late, they predict something other than the final model. It needs no change to the model or the loss, and the paper finds it competitive with methods that do.

The price is paid at test time. Scoring one point takes a forward pass through every stored checkpoint, so inference time and storage grow with their number T (the paper's Table 2), and the paper's CIFAR-10 setup stores T = 1600 (Table 3). The paper studies how many checkpoints are needed: "favorable coverage/error trade-offs between 25 and 50 checkpoints", and "even sub-sampling 10 intermediate models is sufficient" (Sec. 4.1). It varies how often checkpoints are taken, so they stay evenly spaced, and it doesn't say which ones to keep; the released code keeps every n-th. In a first run of our own, the choice mattered a lot with three checkpoints, and a choice based on diversity worked only if it skipped an initial stage of training. The paper mentions an "initial burn-in phase" (Sec. 3.3.2) but doesn't say where it ends. Our prototype skipped a fixed 10% of training, a value we had picked with the test set in view.

This project takes that one gap and studies it in depth:

> **Research question.** How close can a few checkpoints chosen for diversity, 20 or fewer and 50 at most out of T = 200–1,100, get SPTD to its result with all of them, and how many does it take? Diverse selection works only after an initial stage of training, so the question has a second part: what does selection need to work? Can the end of that stage be detected from the training dynamics, instead of a hand-tuned fraction, and does diversity add anything beyond picking the right part of training?

We compare four ways to spend a budget of k = 3 to 50 checkpoints, and up to 400 to see where the curves meet all checkpoints: diverse selection from two starts, and evenly spaced picks over the run or from the same start. The references are SPTD with all checkpoints and Softmax Response (SR), the final model's confidence, which needs one forward pass. For the start, we compare seven rules, with 23 settings in all, at k = 3, 5 and 10:
- a fixed fraction of training, the baseline;
- four label-free rules, which measure how much the validation predictions still change or how close they are to the final model's;
- validation accuracy, which needs labels;
- the first learning-rate drop, which needs the schedule.

Selection doesn't make training cheaper. Choosing the checkpoints, like rules R1–R5, needs every checkpoint's validation predictions, recorded during training. The saving is at test time: k + 1 forward passes per input and k + 1 stored models, the final model's included, instead of T.

We wrote down what we expected before seeing the results, in four rounds, and committed each to the repository. We then compared the results with it, and analysed what worked, what didn't, and why. The results come from 21 runs: ResNet-18 trained for 100 epochs on CIFAR-10, CIFAR-100, SVHN, FashionMNIST, GTSRB, Food-101 and Stanford Cars, 3 seeds each. Stanford Cars' runs didn't train, so most results cover the other 18. Every conclusion describes these runs, not SPTD or diverse selection in general.

In these runs:
- **A few diverse checkpoints get close to all of them only on CIFAR-100.** There, 15 of the 800 come within 8% of all of them in every seed. On CIFAR-10, SVHN, FashionMNIST and GTSRB, no selection of 50 or fewer gets within 10% (Figure 1). On Food-101, only evenly spaced picks do, with 30 or 50. SR, with one forward pass, does as well as or better than every selection of 50 or fewer on five of the six datasets that trained.
- **On the first five datasets, diversity is the best way we found to spend a small budget.** There, at every k ≤ 50, the best of the four selections is a diverse one. Diverse selection also beats random picks from the same part of training on all five, which reverses the conclusion of our first, single-run look. Evenly spaced picks from the same learning-rate phase come close on CIFAR and SVHN. On Food-101, evenly spaced picks beat diverse ones from k = 10.
- **Where selection starts sets a floor.** Without the first 10% of training, even all the remaining checkpoints are 15–23% worse on SVHN and FashionMNIST, and 6.3–6.8 times worse on GTSRB. On GTSRB, the checkpoints of the first epochs, with almost no weight in SPTD's score, carry most of the ranking. On the CIFARs and Food-101, the floor is at most 3%.
- **At small budgets, the start matters most.** At k = 3, moving it changes the test AURC by a factor of 1.4–2.0 on the first five datasets, and 1.2 on Food-101. A checkpoint helps SPTD when it disagrees with the final model on the model's errors but not on its correct predictions. Such checkpoints fill the first learning-rate phase on CIFAR-10, CIFAR-100 and SVHN, roughly its first 10 epochs on FashionMNIST, only the first one or two epochs on GTSRB, and the epochs after the first drop on Food-101.
- **Diversity can pick the wrong checkpoints (post hoc).** Food-101's model spends its first 20–25 epochs leaving an early state in which it puts most images in one class. Those checkpoints are far from the final model and from each other, so farthest-first picks them, but they disagree with the final model on its correct predictions too.
- **The label-free rules measure something else:** when the validation predictions settle, in 236 of 240 cases on the first five datasets. On CIFAR-100 that is too late, and every one of them loses to the fixed 10% start beyond test noise. On GTSRB it is the right time: 17–19 of 22 rules beat the fixed start beyond test noise, and the fixed start lands 90–408% above the best start. On Food-101, the rules based on how much the predictions change fire in the early one-class state, when they barely change, and lose at k = 3.

Section 2 introduces SPTD and our reproduction and reviews related work, section 3 the limitation, section 4 the method, section 5 the setup and section 6 our expectations. Section 7 gives the results and section 8 explains them, Food-101 in section 8.9 and Stanford Cars in section 8.10. Section 9 answers the research question and states the limits of this study.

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

Keeping only a subset $S$ of the checkpoints means summing over $S$. It costs $|S| + 1$ forward passes per test point, the final model's included. Three properties of the score matter below:
- **Ties.** With $k$ binary flags the score takes at most $2^k$ values. Checkpoints late in training agree with the final model on almost every point, so with only those most points tie at a score of 0 and can't be ranked.
- **Checkpoint 0 never counts.** Its weight is $(0/(T-1))^\kappa = 0$, in the released code as in ours. A subset that includes it uses $k - 1$ checkpoints in effect.
- **Early checkpoints weigh almost nothing.** With κ = 3, the second half of training holds 94% of the total weight, and the first 10% of checkpoints 0.01%. But AURC depends only on the order of the scores, so they can still order the points that later checkpoints score alike (section 8.4).

### 2.3 Reproducing SPTD

The released code didn't run as published. We found and fixed seven problems (Appendix A):
- default hyperparameters that diverge (learning rate 0.1 and weight decay $5 \cdot 10^{-4}$, instead of the paper's $10^{-2}$ and $10^{-4}$);
- a $\log 0$ in an entropy term, which turns the loss into NaN;
- a shape error in the validation predictions;
- results silently reused from earlier runs with other settings;
- validation images augmented like training images;
- dependencies that no longer install;
- a Stanford Cars validation split that had no effect, so validation was the training set.

With these fixes, our first CIFAR-10 run (seed 42, 100 epochs instead of the paper's 200) reached 89.6% test accuracy, against 92.9% in the paper's Table 1.

The code also adds an entropy-minimisation term to the loss of every method, SPTD's included: 0.01 times the summed entropy of the mini-batch's predictions. The paper mentions entropy regularisation only for one of its baselines. We kept the code's default. It may be why our Stanford Cars runs didn't train (section 8.10).

### 2.4 Related work: a short systematic review

We reviewed the literature on four questions, each tied to a part of this study:
- **L1.** How do selective classifiers for deep networks score confidence, and what does each method cost at test time?
- **L2.** Which methods use the checkpoints of one training run, and how do they choose which ones?
- **L3.** Can a subset of an ensemble match the whole, and how are subsets chosen?
- **L4.** What is known about the early phase of training, the stage our start rules try to detect?

**How we searched.** On 2026-12-05 we ran seven phrase queries over titles and abstracts in OpenAlex, such as `"selective classification"` and `"ensemble pruning" OR "ensemble selection" OR "selective ensemble"`, and screened the 25 most-cited results of each (175 records). Sorting by citations favours older work, so we added every paper that Semantic Scholar lists as citing SPTD (31), every work SPTD reviews or compares with (31), and five works we knew of: 242 records, 226 distinct works. We kept peer-reviewed work, or work SPTD cites, that proposes or evaluates a confidence or abstention method for deep classifiers (21 works), uses the checkpoints of one training run (10), selects a subset of trained models (8), or characterizes the early phase of training (4). Of the 183 works we excluded, 117 came from other fields, applied a method to one domain, or addressed another task, such as regression or language models. The queries, the criteria and the decision on every record are in `docs/report/literature_search.md`.

**The reviewed work, by question.**

| | Approach | Works | What it means for SPTD with a few checkpoints |
|---|---|---|---|
| L1 | Score from the classifier's own outputs | Softmax Response (Hendrycks & Gimpel, 2017; Geifman & El-Yaniv, 2017); a model-agnostic selection function for binary classifiers, built by cross-fitting (Pugnana & Ruggieri, 2023) | SR needs one forward pass. It is the cheapest alternative, and the one a budget of checkpoints has to beat |
| L1 | Train for abstention or for better confidence | SelectiveNet (Geifman & El-Yaniv, 2019), Deep Gamblers (Liu et al., 2019), Self-Adaptive Training (Huang et al., 2020), one-sided prediction (Gangrade et al., 2021), adversarial learning (GALVE; Gao et al., 2019), variance-minimizing instance weights (Jain et al., 2024), contrastive learning (Wu et al., 2024) | Feng et al. (2023) find that such methods gain mostly by training a better classifier, and that selecting with that classifier's own scores beats their selection mechanisms |
| L1 | Many forward passes, or a costlier one | MC dropout (Gal & Ghahramani, 2016), deep ensembles (Lakshminarayanan et al., 2017), earlier snapshots for confident points (Geifman et al., 2019), SPTD (Rabanser et al., 2025), SPTD under differential privacy (Rabanser et al., 2023), snapshot ensembles for active selective prediction (Chen et al., 2024), input uncertainty propagated through the network (Petersen et al., 2024) | The cost grows with the number of passes. SPTD's models come from one training run, so only test time and storage grow, and that is what a subset reduces |
| L1 | Evaluation and comparisons | Ding et al. (2020), Galil et al. (2023), Traub et al. (2024), and a survey (Hasan et al., 2025) | Traub et al. argue that AURC, our metric, fails some requirements for such metrics, and propose AUGRC (section 9.2) |
| L2 | Ensembles from one run | Snapshot ensembles (Huang et al., 2017), Fast Geometric Ensembling (Garipov et al., 2018), checkpoint ensembles (Chen et al., 2017), snapshot boosting (Zhang et al., 2020), weight averaging (Izmailov et al., 2018) | Members are taken at the low points of a cyclic learning rate, kept if best on validation, or averaged in weight space; snapshot boosting changes training to make the snapshots more diverse. None picks checkpoints by the diversity of their predictions. Along one trajectory, functions stay in one mode, less diverse than models from different runs (Fort et al., 2019) |
| L2 | Scoring examples from training dynamics | Forgetting events (Toneva et al., 2019), data maps (Swayamdipta et al., 2020), variance of gradients, VoG (Agarwal et al., 2022), metadata archaeology (Siddiqui et al., 2023) | The family SPTD belongs to. Two ask how much of the run they need: VoG's ranking is stable from the last three checkpoints, and the forgetting order after 25 of 200 epochs correlates well with the final one. None chooses checkpoints by diversity |
| L3 | Choosing a subset of trained models | Margineantu & Dietterich (1997), Zhou et al. (2002), Caruana et al. (2004, 2006), Zhang et al. (2006), Martínez-Muñoz & Suárez (2006), Martínez-Muñoz et al. (2009); diversity measures (Kuncheva & Whitaker, 2003) | A subset can match or beat the whole ensemble, but diversity measures alone are an unreliable guide |
| L4 | The early phase of training | Achille et al. (2019), Frankle et al. (2020), Jastrzębski et al. (2020), Atanasov et al. (2022) | Much is decided in the first epochs; none of these works gives a rule, computed from predictions, for where that phase ends |

**What the review means for our question.**
- **The bar is one forward pass.** Selective classifiers that score with one forward pass, SR among them, set the cost that any subset of checkpoints competes with. Feng et al. (2023) find that selecting with a classifier's own scores beats trained selection mechanisms. In our runs, no selection of 50 checkpoints or fewer beats SR in every seed on five of the six datasets that trained (section 7.2). A method that needs many forward passes, SPTD included, has to be better than one pass to be worth its cost.
- **Few checkpoints have been tried before; choosing them by diversity has not, as far as our search found.** Two other scores from training dynamics need only part of the run. VoG's ranking is "very stable computed with as few as 3 checkpoints", the last three (Agarwal et al., 2022). The order of examples by forgetting events is "very stable after 75 epochs" of 200, and already well correlated after 25 (Toneva et al., 2019). SPTD's own answer is to keep evenly spaced checkpoints (section 1). The methods that ensemble a run's checkpoints take them at the low points of a cyclic learning rate, keep the best on validation, or average their weights. Choosing members by diversity is established for ensembles of separately trained models, where a subset can match the whole (Margineantu & Dietterich, 1997) or beat it (Zhou et al., 2002; Martínez-Muñoz et al., 2009). Two things may stop this from carrying over to SPTD. Its checkpoints come from one trajectory, where functions are less diverse than across runs (Fort et al., 2019). And its score is not a vote: it is a weighted count of the checkpoints that disagree with the final model. Diversity is also a weak guide on its own: Kuncheva & Whitaker (2003) found that their results "raise some doubts about the usefulness of diversity measures in building classifier ensembles". Our budget sweep tests whether choosing by diversity carries over to SPTD (sections 7.1 and 7.5).
- **The early phase is well studied, but not where it ends.** Frankle et al. (2020) open by noting that "many important aspects of neural network learning take place within the very earliest iterations or epochs of training". A deficit then, such as blurred images, does lasting damage (Achille et al., 2019), and a large learning rate then lowers the variance of the gradient later in training (Jastrzębski et al., 2020). Scores from training dynamics depend on it too. With VoG from the first three epochs, examples with higher scores have lower test error on average; with VoG from the last three, the highest scores go with the highest error (Agarwal et al., 2022). Data maps computed over steps rather than epochs should "ignore the first few steps till optimization stabilizes" (Swayamdipta et al., 2020). None of these works gives a rule, computed from a run's predictions, for where the early phase ends. Our start rules (section 4.3) are such rules, and section 8.5 shows what they measure.

## 3. The limitation: every checkpoint at test time, and no rule for which to keep

The paper's answer to SPTD's test-time cost is to keep fewer checkpoints, evenly spaced (section 1). Table 1 repeats our first observation on the 18 runs of this study that trained (section 5; Stanford Cars' didn't, section 8.10): with three checkpoints, SPTD's AURC depends on which three.

**Table 1.** SPTD with three checkpoints chosen in different ways, against all checkpoints and against Softmax Response (SR, the final model's confidence). Test AURC × 1000, mean over 3 seeds. In brackets: the share of test points with a score of 0 (first and fourth rows), or the best start epoch.

| | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB | Food-101 |
|---|---|---|---|---|---|---|
| Last 3 epochs | 81.5 (95%) | 331.6 (89%) | 27.6 (97%) | 76.5 (99%) | 35.5 (99%) | 146.8 (75%) |
| Evenly spaced over the run* | 71.8 | 298.6 | 24.6 | 76.2 | 36.5 | 146.9 |
| Random over the run | 55.9 | 244.4 | 17.6 | 59.7 | 34.3 | 125.3 |
| Diverse, after 10% of training | 46.9 (72%) | 209.9 (45%) | 14.8 (93%) | 44.7 (89%) | 33.9 (99%) | 118.1 (18%) |
| Diverse, best start (epoch) | 46.0 (7) | 208.1 (8) | 13.2 (2) | 40.9 (2) | 17.8 (1) | 114.7 (24) |
| SPTD, all checkpoints (T = 600–1,100) | 18.2 | 146.7 | 5.1 | 13.1 | 4.1 | 71.5 |
| SR (one forward pass) | 18.4 | 147.7 | 7.6 | 14.4 | 2.5 | 73.6 |
| *A random ranking* | *105* | *375* | *41* | *81* | *40* | *259* |

\* Includes checkpoint 0, whose weight is 0, so it uses two checkpoints in effect.

- **The last epochs are the worst choice.** Their checkpoints rarely disagree with the final model, so 75–99% of the test points tie at a score of 0. On GTSRB, SPTD with them ranks the points only a little better than a random ranking (35.5 against 40).
- **Earlier checkpoints are much better.** Three checkpoints from early training (diverse selection after epoch 10) cut the AURC on CIFAR-10 by 42% (46.9 against 81.5). Fewer points tie, and the tied points have fewer errors among them: 4.0% against 8.1%.
- **Where to start depends on the dataset.** The best start is between epochs 1 and 8 on the first five datasets, and at epoch 24 on Food-101. On GTSRB it gives about half the AURC of a start at epoch 10 (17.8 against 33.9).
- **No small subset matches SR.** Even with k = 10, the best rule's diverse selection stays 1.1–2.4 times above SR's AURC. How many checkpoints SPTD needs to get close to all of them is the main question of this report (section 7.1).

Diverse selection (section 4.1) prefers the checkpoints least like the final model, which are the earliest ones. Started at epoch 0, it picks checkpoint 0, taken after a single SGD step, and does much worse: 69.1 against 46.9 from epoch 10 on CIFAR-10 at k = 3. So it needs a start, the end of an *initial stage*. On our first run, the 10% start was chosen with the test set in view. Choosing it on validation picked 40%, which did worse than random picks, though that run's validation images were augmented (Appendix A, problem 5). Hence the second part of the research question: what diverse selection needs, and whether the end of the initial stage can be detected from the training dynamics instead of fixed.

## 4. Method

### 4.1 Diverse selection

Given a start checkpoint $b$, the candidates are $b, \dots, T-2$; $T-1$ is the final model. Each checkpoint $t$ is described by its disagreement flags on the validation set, $(a_t(x_1), \dots, a_t(x_{n_{\text{val}}}))$. Two checkpoints are as far apart as the number of validation points on which their flags differ (Hamming distance).

Selection is farthest-first (Gonzalez, 1985). It starts from $T-2$, then repeatedly adds the candidate whose distance to the nearest chosen checkpoint is largest, until it has $k$. It adds one checkpoint at a time, so its picks for k = 10 are the first 10 of its picks for k = 400; ties go to the earliest candidate. The aim is checkpoints that flag different points, so that $k$ binary flags split the test set into more groups. Selection uses validation predictions only, and the chosen checkpoints are then scored on test. Validation and test predictions are recorded at the same checkpoints.

### 4.2 The budget sweep

The main experiment keeps k = 3, 5, 10, 15, 20, 30 and 50 checkpoints, the budgets the research question is about, and 100, 200 and 400 only to see where the curves meet all checkpoints. Four selections spend each budget:
1. **diverse after R0 10%:** farthest-first among the checkpoints from 10% of training on, the study's reference start (section 4.3);
2. **diverse after R4 ≥ 70%:** the same, from the first checkpoint whose validation predictions agree with the final model's on 70% of the points. Over the five datasets, it was one of the two label-free rules that held up best at k ≤ 10 (section 8.8, an exploratory finding). It starts in epoch 0 on SVHN, FashionMNIST and GTSRB, at epoch 2.4–2.6 on CIFAR-10, at epoch 25 on CIFAR-100 and at epochs 43–47 on Food-101;
3. **evenly spaced over the run:** k checkpoints evenly spaced from 0 to $T-2$. This is the usual way to subsample: the released code keeps every n-th checkpoint, and the paper varies how often checkpoints are taken. It includes checkpoint 0, so it uses $k - 1$ checkpoints in effect;
4. **evenly spaced after R0 10%:** the same start as selection 1, without diversity.

The references are SPTD with all checkpoints, SPTD with all checkpoints from the 10% start on, and SR. Every selection is scored on test with SPTD's weights (κ = 3). We report each test AURC as a ratio to that of SPTD with all checkpoints in the same run, so 1.00 means as good as all of them.

### 4.3 Where selection starts: rules for the end of the initial stage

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

### 4.4 Controls

To separate *where* the picks are from *how* they are chosen, each rule's start also gets controls with the same budget. Each keeps checkpoint $T-2$, as diverse selection always does, plus $k-1$ others:
- **random after the start:** drawn from all later checkpoints;
- **evenly spaced after the start:** spaced from the start to $T-2$;
- **random in 25 epochs after the start (the *window control*):** drawn from the 25 epochs after the start, where nearly all of diverse selection's picks fall;
- **random, or evenly spaced, to the next drop:** drawn from the start's own learning-rate phase.

Random controls are averaged over 100 draws. Baselines over the whole run (the last $k$ epochs, evenly spaced or random picks), SPTD with all checkpoints, and SR complete the comparison. We compute SR as the sum of the probabilities of the classes other than the predicted one. That is the same quantity as $1 - \max_y p(y \mid x)$, without the float32 cancellation that makes many points tie in the released code (section 10).

### 4.5 Diagnostics

The analysis in section 8 uses diagnostics that look at labels or at test results. They explain results; none of them could be used to select checkpoints.
- **Separation $J$.** For checkpoint $t$:
  - TPR is the share of the final model's errors on which $t$ disagrees with the final model;
  - FPR is the same share among the final model's correct predictions;
  - $J = \text{TPR} - \text{FPR}$ is how well that checkpoint alone separates errors from correct predictions. Its AUROC as an error detector is $(1 + J)/2$.

  The *onset* is the first epoch at which $J$ reaches 90% of its maximum over the first learning-rate phase.
- **SPTD on one epoch.** SPTD with only the checkpoints of a single epoch (6–11 of them) shows where the information is, without any selection.
- **The AURC-vs-start curve.** Diverse selection started at each epoch from 0 to 60. Every rule's start is a point on it.
- **Plateau check.** Each rule's quantity is averaged over the last 5 epochs of each learning-rate phase. The check predicts that a rule starts in the first phase exactly when that phase's level meets its threshold.
- **The floor of a start** (chosen after seeing the budget sweep). SPTD with all checkpoints from the start on, as a ratio to all checkpoints: what that start keeps at full budget (section 8.1).

## 5. Experimental setup

**Table 3.** Datasets and runs: CIFAR-10 and CIFAR-100 (Krizhevsky, 2009), SVHN (Netzer et al., 2011), FashionMNIST (Xiao et al., 2017), GTSRB (Stallkamp et al., 2012), Food-101 (Bossard et al., 2014) and Stanford Cars (Krause et al., 2013). Every run is a ResNet-18 (He et al., 2016) trained with SGD (learning rate 0.01, momentum 0.9, weight decay $10^{-4}$, batch size 128) for 100 epochs, with the learning rate halved after epochs 25, 50 and 75; seeds 42, 43 and 44. Food-101 and Stanford Cars use torchvision's ResNet-18 for 224×224 images, untrained, and a stronger augmentation (†): random resized crop to 224×224, flip, rotation, and, each with probability 0.5, sharpness, greyscale, perspective and posterize.

| Dataset | Images (classes) | Train / validation / test | Augmentation | Checkpoints per epoch (T) | Test accuracy, 3 seeds |
|---|---|---|---|---|---|
| CIFAR-10 | 32×32 colour (10) | 45,000 / 5,000 / 10,000 | crop, flip | 8 (800) | 89.3–89.6% |
| CIFAR-100 | 32×32 colour (100) | 45,000 / 5,000 / 10,000 | crop, flip | 8 (800) | 62.4–62.6% |
| SVHN | 32×32 colour digits (10) | 65,931 / 7,326 / 26,032 | crop, rotation | 11 (1,100) | 95.8–96.0% |
| FashionMNIST | 28×28 greyscale (10) | 54,000 / 6,000 / 10,000 | none | 9 (900) | 91.7–92.2% |
| GTSRB | traffic signs at 32×32 (43) | 35,288 / 3,921 / 12,630 | none | 6 (600) | 95.7–96.3% |
| Food-101 | dishes at 224×224 (101) | 68,175 / 7,575 / 25,250 | strong† | 11 (1,100) | 73.8–74.6% |
| Stanford Cars | car models at 224×224 (196) | 7,329 / 815 / 8,041 | strong† | 2 (200) | 3.6–5.0% |

- **Splits and checkpoints.** The validation set is a random 10% of each training set. Predictions on validation and test are recorded every 50 mini-batches. We changed the code to record validation at the same checkpoints as test (originally once per epoch) and without augmentation (Appendix A).
- **The two datasets of the second phase differ in more than the images.**
  - FashionMNIST and GTSRB were trained without augmentation, and FashionMNIST's first convolution is adapted to one channel (7×7, stride 2).
  - GTSRB's images come from a Zenodo copy, converted losslessly, because the official server was down.
  - GTSRB's validation set leaks. Its training images come in tracks of about 30 frames of the same sign, and the code splits images at random, so every validation image has near-duplicates in training. The test set comes from separate tracks. We kept the split, so validation is 99.5–99.7% accurate against 95.7–96.3% on test.
- **The two datasets of task 5.3 differ in the model and the recipe.**
  - The released code trains them with another ResNet-18 and a stronger augmentation (Table 3). Where they differ from the other five, we can't tell whether the data or the model is the cause.
  - Food-101's training labels are noisy by design, and its test labels were cleaned. Validation, drawn from the training images, is 4.8–5.7 points less accurate than test.
  - Stanford Cars has 37 training images per class, and records only 2 checkpoints per epoch (T = 200). In the released code, its validation split had no effect, so validation was the whole training set; we fixed it (Appendix A, problem 7). Its files come from the Internet Archive's copy, checked against the checksums torchvision uses for the originals.
  - The paper trains them for 200 (Food-101) and 400 epochs (Stanford Cars) with the same schedule, so our runs are their first 100 epochs.
- **Budgets.** The budget sweep keeps k = 3–400 checkpoints (section 4.2), up to 100 on Stanford Cars. "A few" means 20 or fewer, 50 at most: 2–8% of T. The rules are compared at k = 3, 5 and 10.
- **Verdicts.** The criteria were fixed before the results:
  - A is *better* (*worse*) than B if its test AURC is lower (higher) in all 3 seeds, and they tie otherwise;
  - *beyond noise* adds that the 95% paired bootstrap interval of the difference excludes 0 in every seed;
  - a selection is *close to all checkpoints* if its test AURC is within 10% of theirs in every seed, and $k^*$ is the smallest budget where it gets there;
  - a rule gets a verdict only if it starts in every seed.

## 6. Expectations, written before the results

The study had four rounds of results, each with expectations committed to the repository before its results were analysed:
- **Phase 4: CIFAR-10, CIFAR-100 and SVHN.** Hypotheses H1–H5 and expectations for each rule, written when we had seen only our first CIFAR-10 run (commit 2723cd5, 2026-12-02 at 12:49 UTC). The analysis of the nine runs was committed later (f628949).
- **Phase 5: FashionMNIST and GTSRB.** Expectations P1–P5, written from the Phase 4 results (commit f628949, 2026-12-03 at 00:27 UTC), and predictions M1–M6 from the Phase 4 analysis (f1eff22, 21:19 UTC). The six runs were copied back from the cluster at 21:57 UTC.
- **Phase 7: the budget sweep on the same 15 runs.** Expectations B1–B7, written from the results at k ≤ 10 and committed in 55fe113 (2026-12-04 at 11:45 UTC), before the sweep's script was written. The sweep wrote its tables at 11:56 UTC.
- **Task 5.3: Food-101 and Stanford Cars.** Expectations N1–N8, written from all the results above and committed in 5c8db01 (2026-12-05 at 02:25 UTC), before the first of the six runs finished (03:55 UTC). They also fixed in advance a variant to test: both diverse selections with three *anchors*, the first checkpoints whose validation predictions agree with the final model's on 25%, 50% and 75% of points, kept whatever the start (section 8.4). The predictions reached the analysis at 22:49 UTC.

None of them was edited afterwards; the verdicts are in separate documents (Appendix B). Table 4 lists the expectations of Phase 7 and task 5.3, and Table 5 the main ones of Phases 4 and 5.

**Table 4.** The expectations of Phase 7 (B1–B7, on the first 15 runs) and task 5.3 (N1–N8, on Food-101 and Stanford Cars), how confident we were before the results, and the verdict. *Not testable*, a verdict we added after the results, marks the AURC expectations on Stanford Cars, whose runs didn't train (section 8.10).

| | Expectation (short) | Confidence | Verdict |
|---|---|---|---|
| B1 | More checkpoints help: every curve is lower at k = 400 than at 10, and lower at each budget than at the one before | high; medium for the second part | confirmed; the second part partly: 176 of 180 steps go down |
| B2 | How many it takes: $k^*$ for 14 combinations of dataset and selection, extrapolated from the pace between k = 5 and 10 | medium or low | 10 confirmed, 4 refuted; three of the misses are curves that stop at their start's floor, above 1.10 |
| B3 | Diverse after R0 10% beats evenly spaced picks over the run in every seed at every k ≤ 50, on the four datasets other than GTSRB, by less as k grows | medium | partly: 27 of 28 cases; on CIFAR-10 and SVHN the advantage reverses from k = 100 |
| B4 | At the same start, diverse beats evenly spaced picks at every k ≤ 50 on those four datasets | medium | confirmed: 28 of 28, 27 beyond noise |
| B5 | The start matters less as k grows, except on GTSRB, where R4 ≥ 70% beats R0 10% at every k | high on GTSRB, medium elsewhere | partly: as expected on GTSRB and the CIFARs; on SVHN and FashionMNIST it matters more |
| B6 | No selection beats SR in every seed at any k on CIFAR-10 and GTSRB, at k ≤ 50 on CIFAR-100, or at k ≤ 100 on FashionMNIST; on SVHN, diverse after R0 10% does from k = 50 | high on GTSRB, medium or low elsewhere | 3 confirmed, 2 partly |
| B7 | All checkpoints after the 10% start are within 5% of all checkpoints, except on GTSRB, where they are more than 10% worse | low | partly: within 5% only on the CIFARs; 15–23% worse on SVHN and FashionMNIST, 6.3–6.8 times worse on GTSRB |
| N1 | Both less accurate than in the paper; Food-101 at 65–80%, Stanford Cars at 25–65% | high; the ranges medium and low | below the paper on both; Food-101 in range (73.8–74.6%); Stanford Cars refuted (3.6–5.0%) |
| N2 | All checkpoints after the 10% start are within 5% of all of them, because they still flag at least 98% of the final model's errors | high on Stanford Cars, medium on Food-101 | Food-101 confirmed (a tie; 100% flagged); Stanford Cars not testable (22% flagged: refuted) |
| N3 | The starting question: diverse after R0 10% gets within 10% of all checkpoints with k ≤ 20, flagging at least 95% of the errors at k = 10; evenly spaced picks over the run need more | medium on Food-101, low on Stanford Cars | Food-101 **refuted**: not within 10% by k = 400, though it flags 99.4%; evenly spaced picks get there at k = 50. Stanford Cars not testable |
| N4 | Diverse after R0 10% beats evenly spaced picks after the same start, and over the run, at every k ≤ 20 | medium on Food-101, low on Stanford Cars | Food-101 refuted: better only at k = 3 (and 5 over the run), worse beyond noise from k = 10. Stanford Cars not testable |
| N5 | R4 ≥ 70% starts at epoch 25 or later (Stanford Cars: 50 or later), diverse selection after it is worse than after R0 10% at every k ≤ 20, and its floor is above 1.05 | medium; low where noted | Food-101: starts at 43–47, confirmed; but better than R0 10% from k = 15, and floor 1.01–1.02: refuted. Stanford Cars: starts at 0–0.5, refuted |
| N6 | Section 8.8's rules (R5 ≥ 90%, R4 ≥ 70%) land within 25% of the best start on Food-101, not on Stanford Cars | low | Food-101 confirmed (within 7%); Stanford Cars not testable |
| N7 | The anchors cost at most 5% (a), help where the start's floor is high (b), and make the start matter less (c, the main test) | medium | Food-101: (a) confirmed, (b) confirmed on its "no change" side only, (c) **refuted**. Stanford Cars not testable |
| N8 | On Food-101, no selection beats SR in every seed at k ≤ 20 | medium | confirmed |

Before the sweep, our answer to the research question was "mostly no". With 20 or fewer, diverse checkpoints would get within 10% of all of them only on CIFAR-100; with up to 50, also on GTSRB from the R4 ≥ 70% start; on CIFAR-10, SVHN and FashionMNIST it would take 100–400. That was right on the answer and on CIFAR-100. It was wrong on GTSRB (1.13 at k = 50), and after the 10% start on SVHN and FashionMNIST, where diverse selection never gets there. Before task 5.3, we expected Food-101 and Stanford Cars to behave like CIFAR-100: 20 or fewer diverse checkpoints would get within 10% of all of them (N3). On Food-101 they don't, even 400, and evenly spaced picks do better from k = 10. Stanford Cars can't tell.

**Table 5.** The main expectations of Phases 4 and 5, how confident we were before the results, and the verdict.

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

Over all verdicts, Phase 4 had 36 expectations confirmed, 18 partly and 6 refuted; Phase 5 had 30, 9 and 9; Phase 7 had 17, 10 and 4. Task 5.3 had 10 confirmed and 7 refuted on Food-101, and 1 confirmed, 4 refuted and 11 not testable on Stanford Cars. The same pattern holds in all four rounds:
- **We predicted well where the rules start:** 30 confirmed, 7 partly, none refuted, though two of the Phase 5 ones (R0 and R6) were true by definition. In Phase 7, we predicted the answer, the ranking of the selections at small budgets, SR's role, and GTSRB's dependence on its first epochs. In task 5.3, Food-101's accuracy, where R4 ≥ 70% starts, section 8.8's rules and SR's role.
- **We predicted badly how much the start matters.** How well the rules do: 10 confirmed, 6 partly, 7 refuted. In Phase 7, we expected the start to matter less as k grows; on SVHN and FashionMNIST it matters more, and three of the four refuted cells of B2 come from that.
- **We predicted badly how well a selection does on a new dataset.** On Food-101, the starting question, diversity at small budgets, the late start and the anchors were all wrong (N3, N4, N5, N7).

Predicting how well a selection does requires knowing where the useful checkpoints are, and what its start cuts, which is what section 8 is about.

## 7. Results

### 7.1 How close a few diverse checkpoints get

Figure 1 is the central result: SPTD's test AURC with k checkpoints, as a ratio to all of them, for the four selections of section 4.2, with SR as a reference. Table 6 gives the numbers.

![Test AURC with k checkpoints over that of all checkpoints, six datasets](../../experiments/analysis/output/figures/budget_curve.png)

**Figure 1.** Test AURC of SPTD with k checkpoints over that of SPTD with all checkpoints in the same run, against k (log scales). Lines: mean of 3 seeds; bands: minimum to maximum. Dotted line: SR, mean of 3 seeds. Grey band: within 10% of all checkpoints. Left of the vertical line: 50 checkpoints or fewer, the budgets of the research question. Stanford Cars is left out: its runs didn't train (section 8.10).

**Table 6.** Test AURC with k checkpoints over that of all checkpoints (mean of 3 seeds), and $k^*$, the smallest budget within 10% of all checkpoints in every seed (in bold if 50 or fewer). SR's ratio is given with each dataset.

| Dataset | Selection | k = 3 | 10 | 20 | 50 | 100 | 400 | $k^*$ |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 (T = 800; SR 1.01) | Diverse after R0 10% | 2.59 | 1.66 | 1.42 | 1.23 | 1.17 | 1.03 | 200 |
| | Diverse after R4 ≥ 70% | 2.69 | 1.94 | 1.72 | 1.39 | 1.18 | 1.01 | 200 |
| | Evenly spaced over the run | 3.96 | 2.03 | 1.51 | 1.26 | 1.12 | 1.00 | 200 |
| | Evenly spaced after R0 10% | 3.01 | 1.96 | 1.63 | 1.34 | 1.18 | 1.07 | not reached |
| CIFAR-100 (T = 800; SR 1.01) | Diverse after R0 10% | 1.43 | 1.12 | 1.05 | 1.01 | 1.00 | 1.00 | **15** |
| | Diverse after R4 ≥ 70% | 1.63 | 1.29 | 1.20 | 1.12 | 1.08 | 1.07 | 100 |
| | Evenly spaced over the run | 2.04 | 1.29 | 1.15 | 1.05 | 1.03 | 1.01 | **30** |
| | Evenly spaced after R0 10% | 1.57 | 1.25 | 1.16 | 1.07 | 1.05 | 1.01 | **50** |
| SVHN (T = 1,100; SR 1.51) | Diverse after R0 10% | 2.92 | 1.82 | 1.59 | 1.38 | 1.28 | 1.17 | not reached |
| | Diverse after R4 ≥ 70% | 2.79 | 1.87 | 1.54 | 1.26 | 1.12 | 1.03 | 400 |
| | Evenly spaced over the run | 4.85 | 2.37 | 1.85 | 1.48 | 1.24 | 1.04 | 400 |
| | Evenly spaced after R0 10% | 3.31 | 2.21 | 1.86 | 1.58 | 1.44 | 1.27 | not reached |
| FashionMNIST (T = 900; SR 1.10) | Diverse after R0 10% | 3.42 | 2.04 | 1.59 | 1.30 | 1.18 | 1.18 | not reached |
| | Diverse after R4 ≥ 70% | 3.03 | 1.88 | 1.42 | 1.16 | 1.06 | 1.00 | 200 |
| | Evenly spaced over the run | 5.83 | 3.44 | 2.62 | 1.75 | 1.49 | 1.15 | not reached |
| | Evenly spaced after R0 10% | 4.25 | 3.42 | 2.83 | 2.10 | 1.75 | 1.31 | not reached |
| GTSRB (T = 600; SR 0.62) | Diverse after R0 10% | 8.24 | 7.67 | 7.44 | 7.21 | 7.11 | 6.64 | not reached |
| | Diverse after R4 ≥ 70% | 3.37 | 1.46 | 1.17 | 1.13 | 1.12 | 1.11 | not reached |
| | Evenly spaced over the run | 8.83 | 7.92 | 7.12 | 4.84 | 3.16 | 1.15 | not reached |
| | Evenly spaced after R0 10% | 8.24 | 7.78 | 7.51 | 7.27 | 7.00 | 6.55 | not reached |
| Food-101 (T = 1,100; SR 1.03) | Diverse after R0 10% | 1.65 | 1.31 | 1.24 | 1.19 | 1.16 | 1.11 | not reached |
| | Diverse after R4 ≥ 70% | 1.68 | 1.30 | 1.19 | 1.12 | 1.08 | 1.03 | 100 |
| | Evenly spaced over the run | 2.05 | 1.25 | 1.13 | 1.06 | 1.03 | 1.01 | **50** |
| | Evenly spaced after R0 10% | 1.69 | 1.23 | 1.13 | 1.06 | 1.03 | 1.00 | **30** |

- **Within 10% with a few checkpoints: only on CIFAR-100.**
  - There, 15 diverse checkpoints after the 10% start come within 8% of all 800 in every seed: 16 forward passes per input instead of 800. Evenly spaced picks get there with 30 (over the run) and 50 (after the 10% start).
  - On CIFAR-10, SVHN, FashionMNIST and GTSRB, no selection of 50 or fewer gets within 10%, in every seed or on average. Only one seed does: GTSRB seed 44, from k = 15.
  - With 50 checkpoints, the best selection stays 23%, 26%, 16% and 13% above all checkpoints on CIFAR-10, SVHN, FashionMNIST and GTSRB.
  - On Food-101, no selection of 20 or fewer gets within 10%. With more, evenly spaced picks do: after the 10% start from k = 30, over the run from k = 50. Diverse selection after the 10% start doesn't, even with 400 (1.11).
- **Elsewhere, getting within 10% takes 200–400 checkpoints, or doesn't happen by 400.** The first budget where any selection gets there is 200 on CIFAR-10 and FashionMNIST, and 400 on SVHN. On GTSRB, none does.
- **On the first five datasets, diversity is the best of the four ways to spend a small budget.**
  - At every k ≤ 50, the selection with the lowest mean ratio on each of them is a diverse one.
  - On the four datasets other than GTSRB, diverse selection after R0 10% is better in every seed than evenly spaced picks after the same start at every k ≤ 50: 28 of 28 cases, 27 beyond noise, by 6–44%. It is better than evenly spaced picks over the run in 27 of 28 cases (23 beyond noise).
  - Its advantage over evenly spaced picks over the run shrinks as k grows. On CIFAR-10 and SVHN they catch up: they are better in every seed at k = 100 and 400 on CIFAR-10, and from k = 100 on SVHN (section 8.3).
- **On Food-101, evenly spaced picks do better from k = 10.** Diverse selection after R0 10% is better than evenly spaced picks over the run at k = 3 and 5, beyond noise. From k = 10 on, it is worse than both evenly spaced selections in every seed, beyond noise, by 4–13% up to k = 50. At k = 10, 20 and 50, the best of the four is an evenly spaced one. Section 8.9 explains why.
- **On GTSRB, the start decides almost everything.**
  - After the 10% start, both selections stay at 6.3 times all checkpoints or more, in every seed and at every budget.
  - From R4 ≥ 70%, which starts at checkpoint 2, 20 diverse checkpoints give 1.17, and from 30 to 400 the curve stays at 1.11–1.13.
  - Evenly spaced picks over the run, which reach the first epochs, fall from 7.92 at k = 10 to 1.15 at 400.
- **We expected the start to matter less as k grows (B5).** It does on the CIFARs. On SVHN and FashionMNIST it matters more: R4 ≥ 70%, which starts in epoch 0 there, ends 12% and 16% better than the 10% start at k = 400, beyond noise. Section 8.1 explains why.
- **On Food-101, the late label-free start helps.** R4 ≥ 70% starts at epochs 43–47 there. We expected it to cost (N5), but from k = 15 on it is better than the 10% start in every seed, beyond noise, by 3–7%.
- **Stanford Cars' runs didn't train** (3.6–5.0% test accuracy). Every selection is at 0.99–1.00 times all checkpoints, at every k, because SPTD's AURC with all of them is already 0.99, near the highest possible (section 8.10).

### 7.2 Against SR, the one-pass alternative

SR needs only the final model, so it is what a few checkpoints have to beat to be worth their cost. Table 7 compares it with SPTD with all checkpoints; Table 6 gives its ratio to them.

**Table 7.** SPTD with all checkpoints against SR: test AURC × 1000 (mean over seeds), and the difference per seed with its 95% paired bootstrap interval.

| Dataset | SPTD | SR | SPTD − SR, per seed [95% interval] | Verdict |
|---|---|---|---|---|
| CIFAR-10 | 18.2 | 18.4 | −0.70 [−1.52, 0.18]; +0.20 [−1.14, 1.62]; −0.26 [−1.55, 1.22] | tie |
| CIFAR-100 | 146.7 | 147.7 | −1.63 [−3.77, 0.48]; −0.44 [−2.48, 1.74]; −0.92 [−2.71, 1.03] | SPTD lower in every seed, within noise |
| SVHN | 5.1 | 7.6 | −2.48 [−3.42, −1.55]; −2.38 [−3.42, −1.42]; −2.85 [−4.02, −1.70] | SPTD better beyond noise |
| FashionMNIST | 13.1 | 14.4 | −0.95 [−1.97, −0.02]; −1.81 [−3.22, −0.38]; −1.23 [−2.34, −0.10] | SPTD better beyond noise |
| GTSRB | 4.1 | 2.5 | +1.67 [0.39, 2.78]; +1.35 [0.12, 2.50]; +1.74 [0.71, 2.79] | SR better beyond noise |
| Food-101 | 71.5 | 73.6 | −0.02 [−1.49, 1.54]; −2.33 [−3.46, −1.11]; −4.06 [−5.31, −2.78] | SPTD lower in every seed, beyond noise in 2 of 3 |

- **With all its checkpoints,** SPTD is better than SR beyond noise on two datasets, ties on two, is worse on GTSRB, and is lower in every seed on Food-101, beyond noise in two of the three. In these runs it is competitive with SR, as the paper reports, but not uniformly better.
- **With 50 checkpoints or fewer, no selection beats SR in every seed on CIFAR-10, CIFAR-100, FashionMNIST, GTSRB or Food-101.**
  - The closest are two ties at k = 50: diverse selection after R0 10% on CIFAR-100 (1.00 times SR's AURC, on average) and after R4 ≥ 70% on FashionMNIST (1.05).
  - On GTSRB, every selection is worse beyond noise at every budget. The closest is diverse selection after R4 ≥ 70% at k = 400, with 1.8 times SR's AURC on average.
  - On Food-101, every selection is worse beyond noise at every k ≤ 30. Evenly spaced picks tie with SR from k = 100, and diverse selection after R4 ≥ 70% from k = 200.
- **On SVHN, where SR is weakest, diverse selection beats it in every seed:** from k = 30 after R4 ≥ 70%, and from k = 50 after R0 10%. It is beyond noise from k = 100 and 200.
- **With more than 50,** diverse selection also beats SR in every seed on CIFAR-100 (after R0 10%, at k = 200 and 400, within noise) and on FashionMNIST (after R4 ≥ 70%, at 200 and 400, beyond noise). On CIFAR-10 and Food-101, no selection does at any budget.

### 7.3 At small budgets, where selection starts matters most

Figure 2 shows diverse selection's test AURC at k = 3 against the epoch it starts from, with each rule's start marked.

![Test AURC of diverse selection against its start epoch, six datasets](../../experiments/analysis/output/figures/start_curve.png)

**Figure 2.** Test AURC of diverse selection (k = 3) against the epoch it starts from. Line: mean of 3 seeds; band: minimum to maximum. Each dot is a rule at its mean start: blue if better than R0 10% in every seed, red if worse in every seed, grey otherwise. Rules that start after epoch 80 are not drawn.

**Table 8.** The same curve at some start epochs (k = 3, test AURC × 1000, mean over seeds).

| Start epoch | 0 | 1 | 2 | 5 | 10 | 20 | 24 | 25 | 30 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 69.1 | 50.8 | 49.4 | 48.5 | 46.9 | 48.0 | 52.9 | 54.4 | 56.0 | 64.8 | 68.4 |
| CIFAR-100 | 246.6 | 231.5 | 215.3 | 211.3 | 209.9 | 214.8 | 221.8 | 232.9 | 250.7 | 282.2 | 299.0 |
| SVHN | 22.7 | 15.0 | 13.2 | 14.3 | 14.8 | 16.3 | 16.7 | 17.8 | 18.1 | 21.0 | 22.6 |
| FashionMNIST | 48.7 | 43.2 | 40.9 | 43.4 | 44.7 | 48.0 | 52.6 | 59.0 | 66.4 | 74.7 | 75.4 |
| GTSRB | 20.8 | 17.8 | 19.5 | 31.9 | 33.9 | 34.8 | 35.3 | 35.2 | 35.5 | 35.7 | 35.7 |
| Food-101 | 140.1 | 137.9 | 135.1 | 130.1 | 118.1 | 116.3 | 114.7 | 116.5 | 117.9 | 127.8 | 130.8 |

- **Four shapes.**
  - On CIFAR-10, CIFAR-100 and SVHN, the curve is worst at start 0, low through most of the first learning-rate phase, and steps up each time the start passes a drop (H1, H2).
  - On FashionMNIST it is lowest at epoch 2, rises through the first phase, and jumps at the drop.
  - On GTSRB it is lowest at epoch 1 and flat from about epoch 8, with no step at the drop.
  - On Food-101 it falls through the first 10 epochs, is lowest at epoch 24, stays within 5% of that from epoch 10 to 44, and rises after the second drop.
- **How much the start matters.** Between the best and the worst start in epochs 0–60, the AURC changes by a factor of 1.4–2.0 at k = 3, 1.5–3.0 at k = 5 and 1.6–5.5 at k = 10 on the first five datasets. On Food-101 it changes by 1.22, 1.12 and 1.07.
- **On FashionMNIST and GTSRB, more checkpoints help an early start much more than a late one.** On GTSRB, going from k = 3 to k = 10 lowers the AURC from 20.8 to 6.2 from start 0, but only from 35.5 to 33.4 from start 30. Over starts 0–30, the gap between the best and the worst start shrinks as k grows on the Phase 4 datasets, as we expected (S1), but grows on these two (Q3, refuted).
- **R0 10% is close to the best start on five of the six datasets:** within 1–12% at k = 3 (3% on Food-101). On GTSRB it is 90% above it.

### 7.4 Where the rules start, and how they do

Table 21 (Appendix C) gives each rule's start epoch and diverse selection's test AURC after it at k = 3, with the verdict against R0 10%. Table 9 counts the verdicts at each k.

**Table 9.** Rules better or worse than R0 10% in every seed, at k = 3 / 5 / 10, out of the rules that start in every seed. In brackets: how many of them beyond noise.

| Dataset (rules compared) | Better | Worse |
|---|---|---|
| CIFAR-10 (22) | 0 / 0 / 0 (0 / 0 / 0) | 11 / 10 / 16 (8 / 8 / 9) |
| CIFAR-100 (20) | 0 / 0 / 0 (0 / 0 / 0) | 19 / 19 / 17 (17 / 17 / 16) |
| SVHN (22) | 6 / 4 / 0 (0 / 0 / 0) | 4 / 4 / 8 (4 / 3 / 3) |
| FashionMNIST (22) | 16 / 16 / 15 (0 / 8 / 3) | 6 / 4 / 5 (4 / 4 / 4) |
| GTSRB (22) | 17 / 19 / 19 (17 / 19 / 18) | 3 / 3 / 3 (1 / 0 / 2) |
| Food-101 (22) | 1 / 2 / 4 (0 / 0 / 0) | 16 / 8 / 11 (16 / 5 / 5) |

- **On the Phase 4 datasets, no rule beats R0 10% beyond noise.**
  - On CIFAR-10 and SVHN, every rule that starts between epochs 1 and 17 ties with it, or differs only within noise. At k = 3, the rules worse beyond noise are those that start at the first checkpoint or at the first drop or later, plus R0 20% on SVHN.
  - On CIFAR-100, every label-free rule starts at epoch 25 or later, and every one is worse beyond noise, at every k.
- **On the Phase 5 datasets, most rules beat it.**
  - On GTSRB, 17–19 of 22 rules do, beyond noise, at each k.
  - On FashionMNIST, every rule that starts in epochs 0–5 except R0 0% (16 rules) is better in every seed at k = 3, by 3–11%. They are better beyond noise only at k = 5 (8 rules) and k = 10 (3).
- **On Food-101, most rules lose to it at k = 3, and none beats it beyond noise.**
  - The eight settings of R1 start at epochs 2–3, while the model still puts most images in one class (section 8.9). They are worse beyond noise at k = 3.
  - So are R5 ≥ 90%, which starts at epoch 47, and the rules that start after the second drop: R2 < 25%, R4 ≥ 80% and ≥ 90%, R5 ≥ 95% and ≥ 98%.
  - The rules that start at epochs 20–44 tie with it, except R6 (epoch 25), which is better in every seed, within noise. The curve is flat there (section 7.3).
- **The best fixed fraction depends on the dataset:** 5–20% on the Phase 4 datasets, depending on k, 5% on FashionMNIST, 0% on GTSRB, and 20–30% on Food-101.
- **Choosing a rule's setting on validation works, except where validation leaks.**
  - For each rule, the setting with the lowest validation AURC lands within 10% of that rule's best setting on test in all 45 Phase 4 cases, 15 of 15 on FashionMNIST, 13 of 15 on GTSRB and 15 of 15 on Food-101.
  - Validation ranks the start epochs as test does: Spearman 0.90–0.98 on the Phase 4 datasets, 0.97–0.99 on FashionMNIST and 0.80–0.91 on Food-101.
  - On GTSRB, where validation leaks, the correlation is −0.14 to 0.61.

### 7.5 Diversity, against picks from the same part of training

**Table 10.** Number of rules for which diverse selection is better than a control with the same start in every seed, at k = 3 / 5 / 10. Last column: the share of its advantage over the window control that comes from staying before the next drop (section 8.3).

| Dataset (rules) | vs random in 25 epochs | vs random after the start | vs evenly spaced after the start | Share from staying before the drop |
|---|---|---|---|---|
| CIFAR-10 (23) | 21 / 20 / 15 | 22 / 22 / 22 | 21 / 21 / 20 | 50 / 46 / 62% |
| CIFAR-100 (21) | 20 / 20 / 20 | 21 / 21 / 21 | 17 / 18 / 19 | 47 / 45 / 47% |
| SVHN (23) | 22 / 20 / 15 | 22 / 22 / 23 | 16 / 19 / 19 | 29 / 32 / 38% |
| FashionMNIST (23) | 22 / 22 / 21 | 23 / 23 / 23 | 23 / 23 / 23 | 26 / 28 / 31% |
| GTSRB (23) | 22 / 21 / 22 | 22 / 20 / 21 | 19 / 20 / 20 | 3 / 3 / 2% |
| Food-101 (23) | 11 / 21 / 22 | 12 / 21 / 10 | 19 / 19 / 9 | −12 / 1 / −17% |

- **Diverse selection beats random picks from the same 25-epoch window** for 15–22 of the 23 rules (20 of 21 on CIFAR-100). We expected a tie (H3), from our first run, whose validation images were augmented. On Food-101 it does for 21–22 rules at k = 5 and 10, but for only 11 at k = 3.
- **Where it loses to the window control in every seed,** the start is at epoch 5 or earlier: 0–4 rules per dataset and k on the first five datasets. Most are R0 0%, whose picks include checkpoint 0. On GTSRB it never loses. On Food-101 at k = 3 it loses for 11 rules: the ten that start in epochs 0–5, while the model still puts most images in one class, and R4 ≥ 90%, which starts at the last checkpoint.
- **Against picks over the whole run, at k = 3, 5 and 10:**
  - Diverse selection after R0 10% beats evenly spaced picks over the run in every seed, on every dataset, at every k (S6, Q1), except Food-101 at k = 10. That baseline includes checkpoint 0, though, so it uses one checkpoint fewer in effect.
  - Against random picks over the whole run, which almost never include checkpoint 0, diverse selection still wins in every seed on the four other datasets of Phases 4–5 at every k, and on Food-101 at k = 3 and 5. At k = 10 it loses on Food-101.
  - On GTSRB, against random picks, it ties at k = 3 and loses at k = 5 and 10. There, epoch 10 is already past the useful checkpoints (section 8.2), and random picks sometimes land in the first epochs.

  Section 7.1 follows the comparison with evenly spaced picks over the run up to k = 400.

## 8. Analysis: what worked, what didn't, and why

### 8.1 Why a few checkpoints fall short: the start's floor and the cost of keeping k

The checks of this section were chosen after seeing the sweep's results. They explain them; they don't test anything.

**The start sets a floor.** We call the *floor* of a start $s$ the test AURC of SPTD with all checkpoints from $s$ on, as a ratio to all checkpoints (Table 11). A selection after $s$ can't use what $s$ cuts. The floor isn't a strict bound, since a subset can beat the whole set, but in these runs no selection got more than 2.7% below the floor of its start.

**Table 11.** The floor of some starts: SPTD with all checkpoints from the start on, over SPTD with all checkpoints (mean of 3 seeds). Starting at checkpoint 1 changes nothing, since checkpoint 0 has weight 0.

| Start | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB | Food-101 |
|---|---|---|---|---|---|---|
| checkpoint 2 | 1.00 | 1.00 | 1.01 | 1.02 | 1.11 | 1.00 |
| epoch 1 | 1.00 | 1.00 | 1.07 | 1.05 | 1.57 | 1.00 |
| epoch 2 | 1.01 | 1.00 | 1.11 | 1.08 | 2.51 | 1.00 |
| epoch 5 | 1.01 | 1.00 | 1.13 | 1.10 | 5.92 | 1.00 |
| epoch 10 (R0 10%) | 1.03 | 1.01 | 1.19 | 1.18 | 6.52 | 1.00 |
| epoch 25 | 1.21 | 1.07 | 1.41 | 3.13 | 6.85 | 1.01 |
| R4 ≥ 70%'s start | 1.01 (epoch 2.4–2.6) | 1.07 (epoch 25) | 1.04 (checkpoint 6) | 1.00 (checkpoint 1) | 1.11 (checkpoint 2) | 1.01 (epoch 42.8–47.5) |

- **The floors fall into three groups.**
  - On the CIFARs and Food-101, the first 10 epochs add almost nothing to the ranking of all checkpoints. On Food-101, cutting the first 25 costs 1%, and R4 ≥ 70%'s start, at epochs 43–47, at most 2.1%.
  - On SVHN and FashionMNIST, every epoch cut costs a little, from the first checkpoints on.
  - On GTSRB, cutting the first epoch alone makes SPTD's AURC 57% worse, and cutting the first five makes it 5.9 times worse.
- **Each diverse curve flattens at its floor.** At k = 400, both diverse selections are within 2% of their floor on the first five datasets; after the 10% start on FashionMNIST, already at k = 100 (1.18). Food-101 is the exception: there, diverse selection after the 10% start is still 11% above its floor at k = 400 (section 8.9). Three of the four refuted cells of B2 are curves that stop there, above 1.10: we had extrapolated the pace between k = 5 and 10, which assumed that every curve heads to 1.00.
- **This is why the start matters more at large k on SVHN and FashionMNIST.** R4 ≥ 70% starts in epoch 0 there, with a floor of 1.04 and 1.00, against 1.19 and 1.18 for the 10% start.

**At small budgets, the gap has two parts.** The ratio at k is the start's floor times the selection's ratio to that floor. The second factor is what keeping only k checkpoints after the start costs (Table 12).

**Table 12.** Ratio to all checkpoints = floor × ratio to the floor, for both diverse selections at k = 20 and 50 (means over seeds, so the products are approximate).

| Dataset | After R0 10%: k = 20 | k = 50 | After R4 ≥ 70%: k = 20 | k = 50 |
|---|---|---|---|---|
| CIFAR-10 | 1.42 = 1.03 × 1.37 | 1.23 = 1.03 × 1.19 | 1.72 = 1.01 × 1.70 | 1.39 = 1.01 × 1.38 |
| CIFAR-100 | 1.05 = 1.01 × 1.04 | 1.01 = 1.01 × 1.00 | 1.20 = 1.07 × 1.12 | 1.12 = 1.07 × 1.04 |
| SVHN | 1.59 = 1.19 × 1.34 | 1.38 = 1.19 × 1.16 | 1.54 = 1.04 × 1.49 | 1.26 = 1.04 × 1.21 |
| FashionMNIST | 1.59 = 1.18 × 1.34 | 1.30 = 1.18 × 1.10 | 1.42 = 1.00 × 1.42 | 1.16 = 1.00 × 1.16 |
| GTSRB | 7.44 = 6.52 × 1.14 | 7.21 = 6.52 × 1.11 | 1.17 = 1.11 × 1.06 | 1.13 = 1.11 × 1.02 |
| Food-101 | 1.24 = 1.00 × 1.24 | 1.19 = 1.00 × 1.19 | 1.19 = 1.01 × 1.18 | 1.12 = 1.01 × 1.11 |

- **Even with no floor, 20 checkpoints aren't enough on most datasets.** The second factor alone is 1.34–1.70 at k = 20 on CIFAR-10, SVHN and FashionMNIST, with either start. Only on CIFAR-100 and GTSRB is it under 1.15. On Food-101 it is 1.24 and 1.18, over floors of 1.00 and 1.01: there nearly the whole gap is the cost of keeping only k.
- **An earlier start trades one factor for the other.** On CIFAR-10, SVHN and FashionMNIST, R4 ≥ 70% starts earlier than the 10% start, so its floor is lower, but its second factor is higher: at k = 20, 1.70 against 1.37, 1.49 against 1.34, and 1.42 against 1.34. Farthest-first spends many of its first picks right after the start: on CIFAR-10 at k = 20, R4 ≥ 70%'s median pick is at epoch 3.8, against 13.2 after the 10% start.
- **Which start wins the trade depends on the dataset:** the 10% start on CIFAR-10, up to k = 50; R4 ≥ 70% on FashionMNIST, at every k; on SVHN the two are within 5% up to k = 30, and R4 ≥ 70% is better from k = 50.
- **On GTSRB, CIFAR-100 and Food-101 there is no trade.** On GTSRB, R4 ≥ 70% is lower in both factors. On CIFAR-100 it starts later, at epoch 25, and is higher in both. On Food-101 it starts later too, at epochs 43–47; the two floors are about equal, and its second factor is lower from k = 15.

### 8.2 What makes a checkpoint useful

A checkpoint helps SPTD when it disagrees with the final model on the model's errors (high TPR) but not on its correct predictions (low FPR), that is, when its separation $J$ is high. Figure 3 shows both rates through training, and Table 13 gives $J$ and SPTD on one epoch's checkpoints.

![TPR and FPR of each checkpoint through training, six datasets](../../experiments/analysis/output/figures/separation.png)

**Figure 3.** For each checkpoint, the share of the final model's errors (TPR, coloured) and of its correct predictions (FPR, grey) on which it disagrees with the final model. Test, mean of 3 seeds.

**Table 13.** Separation $J$ (%) and test AURC × 1000 of SPTD using one epoch's checkpoints only. Test, mean over the epoch's checkpoints and over seeds. A random ranking would score 105, 375, 41, 81, 40 and 259.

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

**How J evolves.**
- **J rises fast at first.** The first checkpoints disagree with the final model almost everywhere, on its correct predictions too, so FPR is high. FPR then falls fast. $J$ reaches its onset (90% of its first-phase maximum) at epochs 0–1 on FashionMNIST and GTSRB, 1 on SVHN, 2–4 on CIFAR-10 and 7–8 on CIFAR-100. On Food-101 it rises slowly: FPR is still 70% at epoch 10, and the onset is at epochs 18–19.
- **How long it stays high depends on the dataset.**
  - On CIFAR-10, CIFAR-100 and SVHN, $J$ stays near its peak until the first drop. TPR then falls at every drop: fewer of the final model's errors are still predicted differently.
  - On FashionMNIST, $J$ falls slowly through the first phase (36.0% at epoch 1, 23.2% at 24), then sharply at the drop (14.1%).
  - On GTSRB it collapses within a few epochs: 37.7% at epoch 1, 9.5% at epoch 10. From epoch 10 on, the checkpoints disagree with the final model on only 6–10% of its errors: they make the same mistakes.
  - On Food-101, $J$ keeps rising past the first drop: 37.7% at epoch 24, 41% at epochs 26–49, and still 33% at epoch 99.
- **SPTD on one epoch follows J** (Figure 4).
  - Over the last 15 epochs of the second phase it is 1.24–1.29 times worse than over those of the first on the Phase 4 datasets, and 2.23 times worse on FashionMNIST. On Food-101 it is better: 0.84 times, and the best single epochs are 45–49.
  - On GTSRB the ratio is 1.01. There is no step because the signal is gone before the drop: from about epoch 8 on, SPTD on one epoch's checkpoints scores 33–35, closer to a random ranking (40) than to its level in epoch 0 (8.5).

![SPTD on one epoch's checkpoints, relative to its first-phase level](../../experiments/analysis/output/figures/one_epoch_staircase.png)

**Figure 4.** Test AURC of SPTD on one epoch's checkpoints, divided by its mean over epochs 10–24 (mean of 3 seeds). It steps up at the learning-rate drops, except on GTSRB. On Food-101 it also falls within each phase, and is lowest at the end of the second.

**Why the learning-rate drops matter (suspected, not tested).** With a smaller learning rate, each SGD step moves the model less, so it stops oscillating on contested points and commits to its final answers, wrong ones included. On CIFAR-10, the share of the final model's errors whose prediction changes within an epoch falls from 78% to 61% at the first drop. In the training code, nothing but the learning-rate schedule is tied to epochs 25, 50 and 75, and on the four datasets with steps, the steps line up with those epochs. Only a run with another schedule would show that the drops cause them, and we didn't do one.

**Why FashionMNIST and GTSRB settle early (likely, not isolated).** Both were trained without data augmentation, unlike CIFAR and SVHN. On GTSRB, validation, whose images have near-duplicates in training, is 99% accurate from epoch 1.5–2.5, so the model fits its training images within two or three epochs. We didn't train either dataset with augmentation, so these runs can't separate the effect of the dataset from that of augmentation.

**The AURC-vs-start curve follows what diverse selection picks.** Diverse selection takes checkpoint $T-2$ plus checkpoints soon after its start: in Phase 4, its first pick was within 2 epochs of the start in 84–98% of cases. So its AURC should follow the separation of those picks. Across starts 0–60, the AURC is rank-correlated with the mean $J$ of the picks ($T-2$ left out):
- −0.88 to −1.00 in all 27 combinations of dataset, k and seed of Phase 4;
- −0.97 to −0.99 on FashionMNIST;
- −0.85 to −0.93 on GTSRB, except in seed 43 (−0.37 to −0.69);
- −0.15 to −0.72 on Food-101, where the curve is nearly flat from epoch 10 to 44 (section 8.9).

The GTSRB exception is not a failure of the explanation. Over starts 0–10, the correlation is −0.88 to −0.99 in every seed and at every k. Beyond epoch 10, neither quantity moves much: within a seed, the AURC varies by 1.3–3.6 and $J$ by 1.6–5.3 points. Their ranking there is noise, and in seed 43 it drags down the correlation over 0–60.

So the curve is lowest where the picks' $J$ is highest: between the onset and the first drop on CIFAR and SVHN, and in the first epochs on FashionMNIST and GTSRB.

### 8.3 What diversity adds, and where it stops

![Where diverse selection picks, for some rules](../../experiments/analysis/output/figures/picks.png)

**Figure 5.** Where diverse selection's picks fall after some rules' starts (k = 5, seed 42; checkpoint $T-2$, picked every time, not drawn).

**Diverse selection stays before the next drop by itself.** Farthest-first starts from $T-2$. After each drop the checkpoints are closer to it, so they are rarely chosen (Figure 5). At k = 3, the share of picks in a later learning-rate phase than the start is:
- for diverse selection: 0.0% on CIFAR-10, 2.4% on CIFAR-100, 0.0% on SVHN and FashionMNIST, 2.2% on GTSRB and 4.5% on Food-101;
- for the window control: 29.7%, 25.7%, 18.5%, 12.5%, 14.1% and 23.2%.

**That explains part of its advantage over the window control.** We split the gap to the window control in three, with the controls of section 4.4:
- staying before the drop: 45–62% of it on CIFAR, 29–38% on SVHN, 26–31% on FashionMNIST, 2–3% on GTSRB, where the curve has no step at the drop, and none on Food-101 (−17% to 1%), where it has none either (Table 10);
- even spacing instead of random picks within the phase;
- what farthest-first adds beyond even spacing.

**Evenly spaced picks within the start's phase come close on CIFAR and SVHN.** Diverse selection beats them in every seed for only 7–10 of 23 rules on CIFAR-10, 7–15 of 21 on CIFAR-100 and 7–9 of 23 on SVHN, depending on k. On FashionMNIST and GTSRB it beats them for 17–21 of 23. On Food-101, for 9 of 23 at k = 3, and 20–21 at k = 5 and 10.

**The rest comes from where the picks go within the phase.** Diverse picks are not individually better: on the Phase 4 datasets, their mean $J$ is within one point of that of random picks to the next drop. But together they flag more points, and the points none of them flags have fewer errors (Table 14). This matters because the unflagged points are accepted first, and AURC weighs an error by how early it is accepted: an error at rank $r$ of $n$ adds about $\ln(n/r)/n$. Food-101 is the exception: the points that diverse picks leave unflagged at k = 3 have more errors than those of evenly spaced picks (9.3% against 7.8%).

**Table 14.** Test points that no pick flags (score 0), and their error rate, at k = 3, mean over rules.

| | Diverse | Evenly spaced to the next drop | Random in 25 epochs |
|---|---|---|---|
| CIFAR-10: unflagged points (their error rate) | 75.1% (4.6%) | 81.3% (4.9%) | 83.7% (5.2%) |
| CIFAR-100 | 66.5% (23.1%) | 68.5% (23.8%) | 71.2% (25.0%) |
| SVHN | 86.1% (1.4%) | 91.1% (1.5%) | 93.6% (1.6%) |
| FashionMNIST | 86.6% (4.4%) | 89.6% (4.8%) | 92.1% (5.1%) |
| GTSRB | 90.7% (2.4%) | 94.1% (2.7%) | 98.2% (3.3%) |
| Food-101 | 33.5% (9.3%) | 36.9% (7.8%) | 44.8% (8.8%) |

**The same holds against the usual subsampling, at small budgets.** With few checkpoints, ties decide much of the ranking. Exact AURC counts a tied group as ordered at random, so the errors in it cost at every coverage it spans. At k = 10, diverse selection after R0 10% leaves fewer test points at score 0 than evenly spaced picks over the run, with fewer errors among them, and gives a nonzero score to more of the final model's errors (Table 15). Farthest-first picks checkpoints far from $T-2$ and from each other on validation, 90% of them in the first learning-rate phase at k = 10. On test, they flag more points, and more of the errors. They do on Food-101 too, yet there evenly spaced picks do better (section 8.9).

**Table 15.** At k = 10: test points at score 0 (their error rate), and the final model's test errors with a nonzero score (mean over seeds).

| At k = 10 | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | Food-101 |
|---|---|---|---|---|---|
| Points at score 0 (their error rate): diverse after R0 10% | 56.9% (1.7%) | 26.9% (6.0%) | 87.6% (0.8%) | 80.2% (2.2%) | 10.7% (1.4%) |
| Same, evenly spaced over the run | 73.8% (3.0%) | 42.9% (11.7%) | 91.9% (1.1%) | 90.5% (4.3%) | 17.0% (2.8%) |
| Same, evenly spaced after R0 10% | 73.1% (2.8%) | 39.7% (10.4%) | 91.1% (1.0%) | 89.9% (4.3%) | 18.4% (2.5%) |
| Errors with a nonzero score: diverse after R0 10% / evenly spaced over the run / after R0 10% | 90.6% / 79.2% / 80.4% | 95.7% / 86.6% / 89.0% | 82.9% / 75.2% / 77.4% | 78.1% / 51.5% / 52.2% | 99.4% / 98.2% / 98.2% |

**On FashionMNIST and GTSRB its preference for early checkpoints helps directly.** There the earliest checkpoints after the first few are the most useful.
- At k = 3, diverse picks have $J$ = 30.4% on FashionMNIST and 25.5% on GTSRB, against 24.1% and 9.6% for the window control.
- On GTSRB, the window control's picks give a score of 0 to 98.2% of the test points.

The same preference costs when the first checkpoints after the start are poor, as from start 0, where most of its losses to the window control are (section 7.5).

**Where diversity stops adding (post hoc).** As k grows, what matters is the part of training the picks cover, not how they spread within it.
- **After the 10% start, farthest-first keeps picking from the rest of the first learning-rate phase,** epochs 10–24, up to k = 100. At k = 50 and 100, 98–99% of its picks are there on CIFAR-10 and FashionMNIST, 96% on CIFAR-100 and 87–91% on SVHN. On validation, the remaining checkpoints of those epochs stay farther from the ones already picked than any later checkpoint does.
- **At k = 100, it is about as good as all checkpoints of that span.** SPTD with all checkpoints of epochs 10–24 (and $T-2$) scores 1.16, 1.00 and 1.26 times all checkpoints on CIFAR-10, CIFAR-100 and SVHN; diverse selection with 100 scores 1.17, 1.00 and 1.28. It improves further only as its picks leave the span: at k = 200, 26–47% of them are after epoch 24 on the four datasets other than GTSRB, and on CIFAR-10 it drops from 1.17 to 1.04.
- **On CIFAR-10, the later epochs hold what is missing.** Epochs 25–99 alone score 1.21, worse than epochs 10–24, but all checkpoints from epoch 10 on give 1.03. Evenly spaced picks over the run cover all four learning-rate phases, and they overtake diverse selection at k = 100.
- **On SVHN, the rest is in epochs 0–9.** All checkpoints from epoch 10 on still give 1.19. Of the four selections, only evenly spaced picks over the run and the R4 ≥ 70% start reach those epochs.
- **On CIFAR-100, epochs 10–24 hold the whole ranking** (1.00), so staying there costs nothing.
- **On Food-101, they hold less than the rest.** All checkpoints of epochs 10–24 score 1.29 times all checkpoints, those of epochs 25–99 1.01 (Table 18). Farthest-first still puts 67–80% of its picks in the first phase at k = 10 and 20 (section 8.9).

**What this changes from our first look.** Phase 1 concluded that diversity adds nothing beyond the training phase. That came from one run whose validation images were augmented, and it doesn't hold here.

### 8.4 The first checkpoints: wasted picks, but not wasted information

**At small budgets, starting too early costs only at the very first checkpoints.** From Phase 4 we expected an early start to hurt everywhere (P2): diverse selection would pick near-random checkpoints. On FashionMNIST and GTSRB, R4 ≥ 70% starts one or two checkpoints into training and is among the best rules. What costs is the very first checkpoint:
- **Checkpoint 0 is useless twice over.** It is taken after one SGD step, so it is near random (1–13% test accuracy) and separates nothing ($J$ between −2% and 3%). On top of that, its weight in SPTD's score is 0.
- **R0 0% wastes a pick on it.** From R0 0%, and from start 0 on the curve, diverse selection picks checkpoint 0 in 93% of cases, because it is the farthest from $T-2$. On GTSRB, R0 0% keeps checkpoints 0, 1–2 and $T-2$ and scores 20.8. R4 ≥ 70% keeps checkpoints 2 and 3 (70–91% accurate on validation) and $T-2$ and scores 13.9. On FashionMNIST the two score 48.7 and 39.6.
- **Early starts cost more where $J$ rises slowly.** On CIFAR-10, R4 ≥ 70% starts at epoch 2.4–2.6, at or before $J$'s onset (FPR is still 28% at epoch 2). It is worse than R0 10% in every seed at every k up to 50, and beyond noise from k = 10. On SVHN, where $J$ is near its maximum after one epoch, the rules that start half-way through epoch 0 tie with R0 10% at k = 3 and 5, and are worse within noise at k = 10. In the budget sweep, R4 ≥ 70% is better than the 10% start on SVHN in every seed from k = 15 on.

So the part of the initial stage that has to be skipped is short: the first checkpoint or two on FashionMNIST and GTSRB, about one epoch on SVHN, 2–4 epochs on CIFAR-10 and 7–8 on CIFAR-100. On Food-101 it is long, 18–19 epochs, but starting later costs little there (section 8.9).

**At full budget, the first checkpoints are not noise (post hoc).** Without the first 10% of training, SPTD with all the remaining checkpoints is 15–23% worse on SVHN and FashionMNIST, and 6.3–6.8 times worse on GTSRB (section 8.1). Their weights are almost 0, but AURC depends only on the order of the scores:
- SPTD's weights grow with the cube of $t$. On GTSRB, all flags of the first 10 epochs together weigh less than one flag at any checkpoint from epoch 24.5 on.
- So they can only reorder points whose flags from epoch 24.5 on are the same, above all the points that no later checkpoint flags.
- After epoch 10, 97% of GTSRB's test points are never flagged, and they hold 65% of the final model's errors.
- With all checkpoints, those points are ordered by their flags in the first 10 epochs alone. That is where single checkpoints separate errors best: $J$ is 24–38% in epochs 0–3, against 9.5% at epoch 10 and 6–7% from epoch 24 on (Table 13). SPTD with the checkpoints of epochs 0–9 alone (and $T-2$) scores 1.03 times all checkpoints.

**Checkpoint 1 on GTSRB (post hoc).** R4 ≥ 70% starts at checkpoint 2 on GTSRB, so it misses checkpoint 1, recorded after 51 training batches, with weight $v_1 = 5 \cdot 10^{-9}$. Dropping that checkpoint alone costs 3–20%: the floor at checkpoint 2 is 1.03–1.20 per seed. Adding it back to R4 ≥ 70%'s picks removes the stall (Table 16). With 51 checkpoints that include checkpoint 1, GTSRB comes within 3% of all 600 in every seed. This is an observation on three runs, made after seeing them, not a tested method.

**Table 16.** GTSRB: diverse selection after R4 ≥ 70%, without → with checkpoint 1 added (test AURC over that of all checkpoints).

| Seed | k = 10 | k = 20 | k = 50 | k = 400 |
|---|---|---|---|---|
| 42 | 1.502 → 1.336 | 1.205 → 1.123 | 1.113 → 1.029 | 1.092 → 1.008 |
| 43 | 1.608 → 1.341 | 1.230 → 1.031 | 1.214 → 1.015 | 1.205 → 1.006 |
| 44 | 1.262 → 1.197 | 1.065 → 1.031 | 1.053 → 1.019 | 1.038 → 1.004 |

**What "the initial stage" turned out to be.** The study began by treating it as something to skip, and at small budgets it is: from epoch 0, diverse selection spends a pick on checkpoint 0, and its AURC at k = 3 is 1.2–1.7 times the best start's. But at full budget, the first checkpoints order points that later ones score alike. So diverse selection needs two things that pull apart: a start late enough not to spend its few picks on the first checkpoints, and the first checkpoints themselves. With one start for both, the better of the two we tried depends on the dataset (section 8.1). Table 16 suggested a third option: keep the first checkpoints whatever the start. Before the task 5.3 runs, we fixed a version of it, three anchors (section 6), and tested it on Food-101 (N7). It cost nothing, and helped by 1–5% after R4 ≥ 70%, but it couldn't show what it was meant to, that the start then matters less: on Food-101 the start hardly matters (section 8.9).

### 8.5 What the rules measure: when the validation predictions settle

![R1's quantity on validation through training, with the thresholds and where R1 starts](../../experiments/analysis/output/figures/rule_quantity.png)

**Figure 6.** R1's quantity (the one-epoch change rate on validation, averaged over the last 2 epochs) through training, log scale. Dots: where R1 starts, for each threshold and seed.

**The rules' quantities are nearly flat within a learning-rate phase, and move in steps at the drops** (Figure 6). So a rule starts in the first phase exactly when the first phase's level of its quantity meets its threshold:
- this holds in 236 of 240 cases on the first five datasets: every run and every setting of R1, R2, R4 and R5 (M4);
- the 4 exceptions are CIFAR-10 settings whose first-phase level is within about 2 points of the threshold;
- on Food-101 it holds for R2, R4 and R5, and fails for all 24 cases of R1. R1's quantity is low in the first epochs, while the model puts most images in one class and few predictions change, then rises to 53% at the end of the first phase. R1 fires at epochs 2–3, before the rise (section 8.9).

The settings that start in the first phase in every seed are:
- all 16 on SVHN and GTSRB;
- 14 of 16 on FashionMNIST;
- 10 of 16 on CIFAR-10;
- 1 of 16 on CIFAR-100;
- 8 of 16 on Food-101, the eight of R1, at epochs 2–3.

The others wait for a drop, and start just after one: 61% of R1–R5's starts on CIFAR-100 fall within 3 epochs after a drop, against 9% by chance (16% on Food-101).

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

### 8.6 One mechanism, opposite outcomes

The label-free rules start when the validation predictions settle. Whether that is a good start depends on when the useful checkpoints end:
- **CIFAR-100: settling comes long after them.** The useful checkpoints run from $J$'s onset (epoch 7–8) to epoch 24, and the rules start at epochs 25–75. Every label-free rule loses to R0 10%.
- **GTSRB: settling comes right at them.** Validation settles within the first epochs, and every label-free rule starts by epoch 5, while the useful checkpoints are in epochs 0–2. Most rules beat R0 10% beyond noise, and each epoch of delay costs a lot (k = 3, against 33.9 for R0 10%):
  - R4 ≥ 70% starts in epoch 0 and scores 13.9;
  - R1 with m = 2 starts at epochs 2.3–2.7 and scores 20.4–22.0;
  - R1 with m = 3 and R2 start at 3.3–3.7 and score 26.8–27.0;
  - R3 starts at 4.3–5.5 and scores 31.5.
- **FashionMNIST:** every label-free rule but R1 < 5% starts by epoch 5. The curve is lowest at epoch 2 and rises slowly through the first phase, so the early rules are better than R0 10% in every seed, mostly within noise.
- **CIFAR-10 and SVHN:** the useful region is wide (onset to epoch 25), and most rules and R0 10% land inside it. They tie.
- **Food-101: two kinds of settling.** R1 fires at epochs 2–3, when the predictions barely change because the model puts most images in one class. That is the start of training, not the end of the initial stage, and R1 loses beyond noise at k = 3. R4 ≥ 70% fires at epochs 43–47, when the predictions have settled, long after the onset (epochs 18–19). But the curve is flat from epoch 10 to 44, so it ties.

This also explains when a fixed fraction works. Epoch 10 falls inside the useful region of four datasets, and inside the flat part of Food-101's curve, but GTSRB's useful checkpoints are over by then. The rules adapt to the dataset, but to the wrong event: settling, not the end of the useful checkpoints. When the two coincide they help; when settling comes too late, they hurt.

### 8.7 SPTD with all checkpoints against SR

- **On SVHN, SPTD flags errors that SR is confident about.** Take SR's most confident errors (below the median point's uncertainty), 6–7% of its errors. SPTD places them at the 64th–67th percentile of uncertainty, SR at the 26th–29th. The training dynamics flag errors whose final softmax looks confident.
- **On GTSRB, SR separates errors better.** Its AUROC is 0.97 against 0.94, and at 50% coverage its selective risk is 0.04% against 0.20%.
- **One explanation, ruled out.** SPTD's weights give epochs 0–4, where GTSRB's useful checkpoints are, under 0.001% of the total weight. But with equal weights, SPTD with all checkpoints gets worse (4.1–5.1 against 3.7–4.4), and with equal weights on epochs 0–4 only, also worse (4.2–5.3). This check was added after seeing the results. Section 8.4 shows why weights that low don't silence the first epochs. We have not found why SR does better on GTSRB, and report it as observed.
- **On Food-101, SPTD with all checkpoints is lower than SR in every seed,** beyond noise in two of the three. Its AUROC is 0.881–0.887, against SR's 0.868–0.874.

### 8.8 Which rules hold up on the first five datasets (exploratory)

This analysis was not planned. We did it after seeing the Phase 5 results, and it uses test results, so it describes these 15 runs and can't pick a rule for new ones. It is why R4 ≥ 70% is the second start of the budget sweep (section 4.2). Food-101, trained afterwards, tested it (N6). For each rule, Table 17 gives how far diverse selection after it lands above the lowest point of its dataset's AURC-vs-start curve, in % of that point, from means over seeds. A rule that starts part-way through epoch 0 can land below the curve, which only has whole-epoch starts; hence the negative values.

**Table 17.** Distance from the best start (%), at k = 3 per dataset, and the worst over the five datasets at each k. Last column: Food-101, trained after the two rules were picked out (expectation N6), at k = 3 / 5 / 10.

| Rule | CIFAR-10 | CIFAR-100 | SVHN | FashionMNIST | GTSRB | Worst, k = 3 | k = 5 | k = 10 | Food-101 |
|---|---|---|---|---|---|---|---|---|---|
| R5 ≥ 90% of final | 1.7 | 3.1 | 8.1 | −0.9 | −12.5 | **8.1** | **14.3** | **8.6** | 7.0 / 6.8 / 3.5 |
| R4 ≥ 70% | 6.1 | 14.7 | 6.6 | −3.2 | −21.9 | 14.7 | 16.9 | 23.7 | 4.8 / 5.1 / 2.3 |
| R5 ≥ 95% of final | 2.7 | 14.7 | 5.2 | 2.8 | −11.7 | 14.7 | 16.9 | 16.2 | 13.0 / 11.7 / 6.5 |
| R4 ≥ 80% | 2.6 | 23.5 | 9.6 | −2.1 | −16.1 | 23.5 | 24.7 | 22.0 | 18.4 / 19.2 / 14.0 |
| R1 m = 2, < 20% | 0.1 | 34.0 | 5.8 | 0.0 | 14.7 | 34.0 | 40.2 | 122.1 | 17.8 / 6.8 / 3.5 |
| R2 < 50% of peak | 5.9 | 15.9 | 7.3 | 5.6 | 50.4 | 50.4 | 94.6 | 231.3 | 2.2 / 1.1 / 1.1 |
| R3 knee | 3.8 | 20.1 | 10.5 | 5.4 | 76.8 | 76.8 | 155.2 | 359.9 | 2.8 / 0.6 / 0.8 |
| R0 0% | 50.2 | 18.5 | 71.6 | 19.1 | 16.5 | 71.6 | 51.7 | 45.1 | 22.1 / 7.9 / 5.4 |
| R0 10% | 2.0 | 0.9 | 12.1 | 9.3 | 90.5 | 90.5 | 182.4 | 408.4 | 2.9 / 3.0 / 2.9 |
| R6 first drop | 18.3 | 11.9 | 34.2 | 44.2 | 97.3 | 97.3 | 195.0 | 440.2 | 1.5 / 2.4 / 0.4 |

- **R5 ≥ 90% of the final validation accuracy** stays within 15% of the best start on every dataset at every k. It uses labels.
- **Of the label-free rules, R4 ≥ 70% and ≥ 80% hold up best.** Both stay within 25% of the best start on every dataset at every k. Every other label-free rule lands at least 34% above it on some dataset at k = 3.
- **No fixed fraction works on all five.** R0 10% is within 12% on four datasets at k = 3, but 90–408% above on GTSRB. R0 0%, the best fraction on GTSRB, is 50–72% above on CIFAR-10 and SVHN.
- **Why these rules hold up.** Their thresholds are low enough to be met in the first learning-rate phase on four datasets, before the useful checkpoints end. On CIFAR-100 only R5 ≥ 90%'s is (epoch 17), because accuracy doesn't see switches between wrong classes (section 8.5). R4 ≥ 70% and ≥ 80% start at epochs 25 and 39 there, which gives their worst cases, except R4 ≥ 70%'s at k = 10: CIFAR-10, where it starts at or before $J$'s onset (section 8.4).
- **On Food-101, both held up (N6, confirmed):** R5 ≥ 90% within 3.5–7.0% of the best start, R4 ≥ 70% within 2.3–5.1%. So did most other rules, because the curve is flat from epoch 10 to 44; only R0 0%, R1, R4 ≥ 80% and R5 ≥ 95% land more than 10% above it, at k = 3.
- **What this doesn't show.** These two rules were picked out after seeing all five datasets, and the five share one architecture and one schedule. Food-101 was the one test we could run (Stanford Cars didn't train), and they passed it, but there almost every start does well. Whether they hold up where the start matters is still a prediction, not a result.

### 8.9 Food-101: why a few diverse checkpoints fall short (post hoc)

We expected Food-101 to behave like CIFAR-100, the other dataset with about 100 classes, where the final model is wrong on many points (N3). It didn't: 20 diverse checkpoints after the 10% start stay 24% above all of them, and evenly spaced picks do better from k = 10. The checks of this section were chosen after seeing that, so they explain it; they don't test anything. One of them is new: the share of validation predictions in the most frequent class.

**The start is not the problem.** Every floor we measured on Food-101 is at most 1.021: the starts at epochs 0–25, and R4 ≥ 70%'s at epochs 43–47 (Table 11). So nearly all of diverse selection's gap is the cost of keeping only k checkpoints: 1.31, 1.24 and 1.19 at k = 10, 20 and 50 (Table 12). Evenly spaced picks after the same start pay less: 1.23, 1.13 and 1.06.

**Diverse selection picks the first learning-rate phase on both datasets, but only on CIFAR-100 is that where the useful checkpoints are** (Table 18). After the 10% start, farthest-first picks mostly in epochs 10–24, where predictions change fastest: within one epoch, 63–71% of CIFAR-100's test points change prediction at epochs 10–20, and 78–87% of Food-101's. On CIFAR-100, those checkpoints hold the whole ranking. On Food-101, they hold less than the rest of training, and the best single epochs come late, at 45–49.

**Table 18.** CIFAR-100 against Food-101: where the useful checkpoints are, and where diverse selection after R0 10% picks (test, means over seeds unless noted). The phase-4 share of picks is checkpoint $T-2$, which diverse selection always takes.

| | CIFAR-100 | Food-101 |
|---|---|---|
| SPTD with all checkpoints of epochs 10–24 (and $T-2$), ratio to all checkpoints | **1.00** | 1.29 |
| The same with epochs 25–99 | 1.07 | **1.01** |
| SPTD on one epoch's checkpoints, AURC × 1000, mean over the last 15 epochs of phases 1 / 2 / 3 / 4 | **175.8** / 219.6 / 287.3 / 320.6 | 117.4 / **99.0** / 105.7 / 120.5 |
| Best single epoch, per seed | 19, 22, 21 | 49, 48, 45 |
| $J$ (%) at epochs 10 / 24 / 49 / 74 / 99 | 40 / 39 / 27 / 17 / 8 | 22 / 38 / 41 / 39 / 33 |
| Diverse after R0 10%: share of picks in phases 1 / 2 / 3 / 4, k = 10 | 90 / 0 / 0 / 10% | 67 / 23 / 0 / 10% |
| The same at k = 20 | 95 / 0 / 0 / 5% | 80 / 15 / 0 / 5% |
| Diverse after R0 10% at k = 20, ratio to all checkpoints | 1.05 | 1.24 |

**Why Food-101's first phase is different: the model is still leaving a one-class start.**
- At checkpoint 1, after 51 SGD steps, CIFAR-100 and Food-101 both put 97–100% of their validation images in one class.
- CIFAR-100 leaves that state by epoch 5, before the 10% start: at epoch 10, 2.5% of its validation images are in its most frequent class. Food-101 is still leaving it: 55% (50–60% per seed) at epoch 10, 28% at 15, 10% at 20 and 5% at 25.
- Food-101 also learns later. At epoch 10 it has 29% of its final test accuracy, against CIFAR-100's 79%.
- A checkpoint that puts half the images in one class disagrees with the final model on most of them, whether the final model is right or wrong. So Food-101's first-phase checkpoints flag many of its correct predictions: from epoch 10 to 24, one checkpoint flags 70% down to 37% of them, against 29% down to 17% on CIFAR-100. They are also the farthest from the final model, which is what diverse selection looks for.

<!-- cell: one_class_start -->

**Flagging the errors is not enough.**
- Section 8.3 explains diverse selection's advantage by the errors it flags: on CIFAR-100, 10 diverse checkpoints flag 96% of the final model's errors, and leave fewer points tied at score 0.
- On Food-101, 10 diverse checkpoints flag even more (99.4%), and leave fewer points at score 0 (10.7%, against CIFAR-100's 26.9%). Evenly spaced picks after the same start flag fewer (98.2%) and leave more at score 0 (18.4%), yet do better: 1.23 against 1.31 at k = 10 (Tables 6 and 15).
- What differs is the correct predictions. A pick that flags one moves it up the ranking, among the errors. Section 8.3's explanation counts the errors the picks flag, not the correct predictions they flag too, so it is incomplete.

**A later start helps, but not enough.** Diverse selection after R4 ≥ 70%, which starts at epochs 43–47, beats diverse after R0 10% from k = 15 (section 7.1). The lowest point of the start curve at k = 20 is at epoch 41, at 1.19. Neither reaches evenly spaced picks after R0 10% (1.13 at k = 20).

**The anchors (N7).** Food-101 was also the test of keeping three anchors whatever the start (section 6). At k = 10, 20 and 50 they never made a diverse selection worse on average, and after R4 ≥ 70% they made it better in every seed, beyond noise, by 1–5%, at every k from 5 to 400. But the main expectation failed: we expected the worst start along the curve to get at least 10% better with them, and it got 1–3% better. With every floor at most 1.021, the anchors had little to recover. Keeping the first checkpoints stays an observation on the runs where it was found.

<!-- cell: anchors_food -->

**What it means.**
- Diverse selection finds the checkpoints whose disagreements with the final model differ most. On CIFAR-100, those also separate errors best. On Food-101, they are partly checkpoints still leaving the one-class start.
- These runs can't tell why Food-101 leaves that start so slowly: the data, the larger model and stronger augmentation, or the code's entropy term (section 8.10). Food-101's best start, at epochs 24–26, is both where the model has left the one-class state and the first learning-rate drop, and these runs can't separate the two either.

### 8.10 Stanford Cars: runs that didn't train (post hoc)

Stanford Cars' three runs reached 5.0%, 3.6% and 3.9% test accuracy (seeds 42, 43 and 44), against 0.5% by chance and the paper's 77.6% after 400 epochs. We expected 25–65% (N1). This section, all post hoc, says what happened, and why none of our AURC expectations can be tested on these runs.

**The model never left its one-class start.**
- At checkpoint 1, after 51 SGD steps, every validation image is in one class, as on the other datasets with many classes. At epoch 100, 92% of the validation images and 90–92% of the test images are still in that class.
- It learned something: the 8–10% of test images it puts elsewhere are 37–43% right. Those in its one class are 0.4–0.6% right.
- It is confident while wrong: its mean top softmax probability is 0.76–0.79.
- It isn't a mismatch between the data splits: validation accuracy (3.7–4.5%) matches test accuracy.
- The other datasets leave that state: SVHN within its first epoch, CIFAR-100 by epoch 5 and Food-101 by epochs 20–25, after 10,660–13,325 SGD steps at learning rate 0.01. Stanford Cars gets 1,450 steps at that rate before the first drop, and 5,800 in all.

**A likely cause, not tested: the entropy term** (section 2.3). With batches of 128, next to a mean cross-entropy, the term is 1.28 times the mean entropy of the predictions. Minimising it makes predictions confident, whatever class they pick.
- For a model that can't tell the 196 classes apart, cross-entropy alone is lowest when it spreads the probability evenly (5.28), and higher when it puts 90% on one class (7.54). With the entropy term, the one-class prediction has the lower loss: 8.63 against 12.03.
- Stanford Cars' final models are in that state. Their test cross-entropy (5.16–5.72) is about that of an even spread, but with the entropy term their loss is 56–59% of an even spread's.
- The same comparison holds for Food-101 and CIFAR-100, which left the state anyway. We don't know why Stanford Cars didn't; it has 37 training images per class, and the fewest SGD steps. A run without the term (`--beta-entropy 0`) would test this.
- The paper reports 77.6% after 400 epochs with the settings we used, and mentions neither pretraining nor an entropy term for SPTD. Our runs are its first 100 epochs, on 90% of the training images; its other 300 epochs run at learning rates of 0.000625 and below. The released code has a `--pretrained` option, which we didn't use.

**With a final model this wrong, SPTD's score turns upside down.**
- The checkpoints put mostly the same images in the same class as the final model, so 76–87% of the images in its one class get a score of 0. In all, 69–81% of the test points are at score 0, and 99.3–99.6% of them are errors.
- The images the final model takes out of that class never get score 0, and the tenth that SPTD scores as most uncertain is 24–29% right, against 3.6–5.0% overall.
- So SPTD's AUROC as an error detector is 0.09–0.13: it ranks errors as more certain than correct predictions. SR's is 0.48–0.51, and SR's AURC is 0.92–0.94 times SPTD's.

<!-- cell: cars_checks -->

**Why the AURC expectations can't be tested.** SPTD with all checkpoints has an AURC of 0.989–0.994, and no AURC can exceed 1. So no score can be more than 0.6–1.1% worse than all checkpoints: "within 10%" (N3) and "within 5%" (N2) can't fail, and the paired comparisons (N4, N5, N7) differ by at most 1%. What Stanford Cars can tell is its accuracy (N1, refuted), where the rules start, and how many of the final model's errors the checkpoints flag: 22% after epoch 10, and 18% for 10 diverse picks (N2 and N3, refuted). The one-class state shapes all three. For instance, R4 ≥ 70% fires at epochs 0–0.5 (N5, refuted), because the final model agrees with checkpoint 1 on 91–93% of the validation images.

## 9. Discussion

### 9.1 Answer to the research question

In these 21 runs, of which the 18 on six datasets trained:
1. **A few diverse checkpoints get SPTD close to all of them only on CIFAR-100,** where 15 of 800 come within 8% in every seed. On CIFAR-10, SVHN, FashionMNIST and GTSRB, no selection of 50 or fewer gets within 10%: the best stays 13–26% above all checkpoints. Getting within 10% takes 200–400 checkpoints on CIFAR-10, SVHN and FashionMNIST, and doesn't happen by 400 on GTSRB. On Food-101, evenly spaced picks get there with 30–50 checkpoints, and diverse ones don't by 400. At these budgets, SR, with one forward pass, does as well as or better than every selection on five of the six datasets. Only on SVHN does diverse selection beat it in every seed, from 30 or 50 checkpoints.
2. **Two costs separate a few checkpoints from all of them (post hoc).**
   - The start sets a floor, SPTD with all checkpoints after it. For the 10% start it is 1.15–1.23 times all checkpoints on SVHN and FashionMNIST, 6.3–6.8 times on GTSRB, and within 3% of them on the CIFARs and Food-101.
   - Keeping only k checkpoints after the start costs the rest. At k = 20 that is a factor of 1.34–1.70 on CIFAR-10, SVHN and FashionMNIST, with either start, and 1.18–1.24 on Food-101, where it is nearly the whole gap.
3. **On five of the six datasets, diversity is the best way we found to spend a small budget.**
   - There, at every k ≤ 50, the best of the four selections is a diverse one. Its picks leave fewer test points tied at score 0, with fewer errors among them.
   - It beats random picks from the same part of training on all five. About half of that advantage on CIFAR, a third on SVHN and a quarter to a third on FashionMNIST comes from staying before the next drop.
   - Evenly spaced picks within the same phase come close on CIFAR and SVHN. Evenly spaced picks over the run catch up from about 100 checkpoints on CIFAR-10 and SVHN, once diverse picks have covered their phase.
   - On Food-101, evenly spaced picks do better from k = 10 (explained post hoc). Farthest-first picks the checkpoints whose disagreements with the final model differ most. There, those are checkpoints still leaving an early state with most images in one class, and they flag the final model's correct predictions as well as its errors. Flagging nearly every error, which explained diversity's advantage elsewhere, is not enough.
4. **Diverse selection needs a start after the first checkpoints, and the first checkpoints.**
   - At small budgets, it works best after a short initial stage, which ends at about $J$'s onset, once checkpoints have mostly stopped disagreeing with the final model on its correct predictions: the first checkpoint or two on FashionMNIST and GTSRB, about one epoch on SVHN, 2–4 epochs on CIFAR-10 and 7–8 on CIFAR-100. On Food-101 the onset comes at epochs 18–19, but every start from epoch 10 to 44 is within 5% of the best.
   - At large budgets, the checkpoints it skips set its floor. On GTSRB they carry most of the ranking.
5. **Detecting the start from how stable the validation predictions are (R1–R4) measures settling, not the onset.** It works when settling comes before the useful checkpoints end: GTSRB, FashionMNIST, SVHN, and CIFAR-10 for most settings. It fails when settling comes later (CIFAR-100), or when the predictions barely change because the model puts most images in one class (R1 on Food-101). A fixed fraction fails in the opposite case (GTSRB). Over the first five datasets (exploratory), low thresholds on agreement with the final model (R4 ≥ 70% or 80%) come closest to the best start without labels: within 25% everywhere, at k ≤ 10. R4 ≥ 70% and R5 ≥ 90% also held up on Food-101, where almost every start does well.
6. **Stanford Cars' runs didn't train** (3.6–5.0% test accuracy), probably because of the entropy term in the released code's loss (not tested). With a final model wrong on 95% of the points, SPTD's score ranks errors as more certain than correct predictions (AUROC 0.09–0.13), and none of our AURC expectations can be tested.

The practical value is limited. Choosing checkpoints well narrows SPTD's gap to all of them at small budgets, but closes it only on CIFAR-100, and at those budgets SR is as good or better on five of the six datasets. On Food-101, the paper's own answer, evenly spaced checkpoints, does better than diverse selection. Selection also doesn't make training cheaper: it needs every checkpoint's validation predictions.

### 9.2 Limits of this study

- **One recipe.** ResNet-18, one optimiser and step schedule, 100 epochs instead of the paper's 200 (400 on Stanford Cars), and 3 seeds per dataset. Food-101 and Stanford Cars use a ResNet-18 for 224×224 images and a stronger augmentation, so where they differ from the other five, we can't tell whether the data or the model is the cause. The end of the useful region is tied to the step schedule in four datasets, and we ran no other schedule. The floors depend on what the first checkpoints look like, so they may differ with another schedule, warmup or learning rate.
- **Augmentation is confounded with the dataset.** FashionMNIST and GTSRB were trained without augmentation, so the differences between the two phases may come from that, not from the datasets. It may also make their first epochs more informative, and with them the floors of section 8.1.
- **GTSRB's validation set leaks,** and its images come from a third-party copy.
  - Its validation predictions settle within the first epochs, so every rule starts by epoch 5, and validation no longer ranks the start epochs as test does. The early starts didn't hurt here, because the useful checkpoints happen to be early too, but they would have if those had come later.
  - After epoch 10, its 539 candidates have only 10, 90 and 20 distinct validation disagreement vectors (seeds 42, 43 and 44). So farthest-first soon runs out of distinct candidates and takes the rest in order, which affects both diverse selections on GTSRB at large k.
- **Stanford Cars didn't train,** so it tests none of our AURC expectations, and Food-101 is the only new dataset that tested the findings of the first five. The likely cause, the entropy term, is untested.
- **On Food-101, the best start coincides with two events,** the end of the one-class state and the first learning-rate drop. These runs can't separate them.
- **The diagnostics use labels or test results.** They explain results; they can't select checkpoints.
- **$J$ summarises single checkpoints.** SPTD combines several, with weights. $J$ explains how the start curve is ordered, but it is not a model of the AURC. Some cases it doesn't explain: diverse selection against evenly spaced picks for some early starts.
- **Some analyses were added after seeing the results:** section 8.8, the floors, spans and checkpoint-1 check of sections 8.1, 8.3 and 8.4, sections 8.9 and 8.10, and the checks marked as such in section 8. They describe these runs; only new runs can test them.
- **The verdict criteria are strict, with 3 seeds.** "Better in every seed" and "beyond noise in every seed" make ties likely. The bootstrap covers test sampling only.
- **Two of our expectations couldn't have failed.** Half of H1, and S4, were true by construction: two rules with the same start give the same picks. We should have seen this when writing them.
- **The evenly spaced whole-run baseline includes checkpoint 0.** That checkpoint has weight 0, so the baseline uses one checkpoint fewer than its budget, which matters only at the smallest budgets. We noticed this while writing the first draft. Against random whole-run picks, the conclusion of section 7.5 holds except on GTSRB.
- **What selection still costs.** Diverse selection, R4 and R5 need the final model, and R2 and R3 the whole run's change-rate curve. So every checkpoint's validation predictions must be recorded during training, and the candidate checkpoints kept until training ends. The saving is at inference ($k + 1$ forward passes instead of $T$) and in long-term storage.
- **The metric is AURC.** The paper reports selective accuracy at fixed coverages. We didn't check whether the budget picture differs at a particular coverage. Traub et al. (2024) also argue that AURC fails some requirements for a selective classification metric, and propose AUGRC (section 2.4); we didn't check our conclusions under it either.

## 10. Side findings

- **Softmax Response in float32 ties many points.** The released code computes SR's score as $1 - \max_y p$ in float32. On our first run, the top probability was exactly 1.0 for 57.1% of the test points, so they tie at 0 and no coverage below 57% can be chosen. Summing the other probabilities gives the same quantity without ties: an exact AURC of 0.0175 instead of 0.0198. The paper's Table 1 shows a plateau that fits this, with SR's accuracy on CIFAR-10 flat at 98.5–98.7% from 70% coverage down to 10%. We haven't confirmed how the paper computed SR.
- **The released code's AURC is an approximation.** It uses 100,000 thresholds spaced evenly between 0 and the highest score, so scores closer together than 1/100,000 of the maximum can fall into the same step and count as tied. For SPTD's scores this doesn't matter (within 0.0002), but for the stable SR score it does: 0.0213 instead of the exact 0.0175. We use the exact AURC throughout.
- **The weighting exponent barely matters.** On our first run, κ = 1, 2 and 3 gave the same AURC to within 0.0003, for every subset we studied.
- **The entropy term** that the code adds to every method's loss (section 2.3) is not in the paper's description of SPTD. It may be why Stanford Cars didn't train (section 8.10).

## 11. Conclusion and future work

We asked whether a few checkpoints chosen for diversity can replace all of them in SPTD. In these runs, mostly not. On CIFAR-100, 15 of 800 come within 8% of all of them. On CIFAR-10, SVHN, FashionMNIST and GTSRB, even the best of four selections with 50 checkpoints stays 13–26% above all of them. On Food-101, where we expected a few diverse checkpoints to work, evenly spaced ones do better. At those budgets, SR, with one forward pass, does as well or better on five of the six datasets that trained. Why selection falls short shows where SPTD's information is. It sits in checkpoints that already agree with the final model on its correct predictions but not on its errors. On most datasets those come early: from a dataset-dependent onset until the first learning-rate drop on CIFAR and SVHN, fading through the first phase on FashionMNIST, and in the first epochs on GTSRB. On Food-101 they come later, after the model has left an early state with most images in one class. Diverse selection finds checkpoints whose disagreements differ, which is not the same thing: on Food-101 it picks from that early state. The very first checkpoints, with almost no weight in the score, still order the points that no later checkpoint flags. So a start late enough to keep diverse selection off them at small budgets sets a floor at large ones. The rules we built to detect that start measure something related but different, when the predictions settle. That made them fail on CIFAR-100 and succeed on GTSRB, through the same mechanism. Stanford Cars' runs didn't train, and show what SPTD does with a final model that is mostly wrong: its score turns upside down.

Next steps:
- **Stanford Cars without the entropy term** (`--beta-entropy 0`), to test why it didn't train, then the budget sweep on runs that do.
- **Keep the first checkpoints whatever the start, where the start matters.** On GTSRB, adding checkpoint 1 to 50 diverse picks brought SPTD within 3% of all checkpoints in every seed (section 8.4). The three anchors we fixed in advance cost nothing on Food-101, but the start hardly mattered there, so the test that counts is still to come.
- **A diversity that sees the correct predictions.** Farthest-first measures how differently checkpoints disagree with the final model, which on Food-101 favoured checkpoints that flag its correct predictions. A label-free stand-in for FPR, such as disagreement on the points the final model is most confident about, could steer selection away from them, and track the onset better than the end of all change.
- **Another learning-rate schedule** (cosine or constant), to test whether the drops cause the steps, and to separate the end of Food-101's one-class state from its first drop.
- **FashionMNIST and GTSRB with augmentation, and the first five datasets with the larger model,** to separate the dataset from the training recipe.

## References

- Achille, A., Rovere, M., & Soatto, S. (2019). Critical learning periods in deep networks. *ICLR*.
- Agarwal, C., D'souza, D., & Hooker, S. (2022). Estimating example difficulty using variance of gradients. *CVPR*.
- Atanasov, A., Bordelon, B., & Pehlevan, C. (2022). Neural networks as kernel learners: the silent alignment effect. *ICLR*.
- Bossard, L., Guillaumin, M., & Van Gool, L. (2014). Food-101 – mining discriminative components with random forests. *ECCV*.
- Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). Ensemble selection from libraries of models. *ICML*.
- Caruana, R., Munson, A., & Niculescu-Mizil, A. (2006). Getting the most out of ensemble selection. *ICDM*.
- Chen, H., Lundberg, S., & Lee, S.-I. (2017). Checkpoint ensembles: ensemble methods from a single training process. *arXiv:1710.03282*.
- Chen, J., Yoon, J., Ebrahimi, S., Arık, S. Ö., Jha, S., & Pfister, T. (2024). ASPEST: bridging the gap between active learning and selective prediction. *Transactions on Machine Learning Research*.
- Ding, Y., Liu, J., Xiong, J., & Shi, Y. (2020). Revisiting the evaluation of uncertainty estimation and its application to explore model complexity-uncertainty trade-off. *CVPR Workshops*.
- Feng, L., Ahmed, M. O., Hajimirsadeghi, H., & Abdi, A. H. (2023). Towards better selective classification. *ICLR*.
- Fort, S., Hu, H., & Lakshminarayanan, B. (2019). Deep ensembles: a loss landscape perspective. *arXiv:1912.02757* (NeurIPS 2019 Bayesian Deep Learning workshop).
- Frankle, J., Schwab, D. J., & Morcos, A. S. (2020). The early phase of neural network training. *ICLR*.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML*.
- Galil, I., Dabbah, M., & El-Yaniv, R. (2023). What can we learn from the selective prediction and uncertainty estimation performance of 523 ImageNet classifiers? *ICLR*.
- Gangrade, A., Kag, A., & Saligrama, V. (2021). Selective classification via one-sided prediction. *AISTATS*.
- Gao, J., Yao, J., & Shao, Y. (2019). Towards reliable learning for high stakes applications. *AAAI*.
- Garipov, T., Izmailov, P., Podoprikhin, D., Vetrov, D., & Wilson, A. G. (2018). Loss surfaces, mode connectivity, and fast ensembling of DNNs. *NeurIPS*.
- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS*.
- Geifman, Y., & El-Yaniv, R. (2019). SelectiveNet: a deep neural network with an integrated reject option. *ICML*.
- Geifman, Y., Uziel, G., & El-Yaniv, R. (2019). Bias-reduced uncertainty estimation for deep neural classifiers. *ICLR*.
- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science*, 38, 293–306.
- Hasan, T. M., Abdar, M., Khosravi, A., Aickelin, U., Liò, P., Hossain, I., Rahman, A., & Nahavandi, S. (2025). Survey on leveraging uncertainty estimation towards trustworthy deep neural networks: the case of reject option and post-training processing. *ACM Computing Surveys*, 57(9).
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*.
- Huang, G., Li, Y., Pleiss, G., Liu, Z., Hopcroft, J. E., & Weinberger, K. Q. (2017). Snapshot ensembles: train 1, get M for free. *ICLR*.
- Huang, L., Zhang, C., & Zhang, H. (2020). Self-adaptive training: beyond empirical risk minimization. *NeurIPS*.
- Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). Averaging weights leads to wider optima and better generalization. *UAI*.
- Jain, N., Shanmugam, K., & Shenoy, P. (2024). Learning model uncertainty as variance-minimizing instance weights. *ICLR*.
- Jastrzębski, S., Szymczak, M., Fort, S., Arpit, D., Tabor, J., Cho, K., & Geras, K. (2020). The break-even point on optimization trajectories of deep neural networks. *ICLR*.
- Krause, J., Stark, M., Deng, J., & Fei-Fei, L. (2013). 3D object representations for fine-grained categorization. *ICCV Workshops*.
- Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images.* Technical report, University of Toronto.
- Kuncheva, L. I., & Whitaker, C. J. (2003). Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy. *Machine Learning*, 51(2), 181–207.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
- Liu, Z., Wang, Z., Liang, P. P., Salakhutdinov, R., Morency, L.-P., & Ueda, M. (2019). Deep gamblers: learning to abstain with portfolio theory. *NeurIPS*.
- Margineantu, D. D., & Dietterich, T. G. (1997). Pruning adaptive boosting. *ICML*.
- Martínez-Muñoz, G., & Suárez, A. (2006). Pruning in ordered bagging ensembles. *ICML*.
- Martínez-Muñoz, G., Hernández-Lobato, D., & Suárez, A. (2009). An analysis of ensemble pruning techniques based on ordered aggregation. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 31(2), 245–259.
- Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B., & Ng, A. Y. (2011). Reading digits in natural images with unsupervised feature learning. *NIPS Workshop on Deep Learning and Unsupervised Feature Learning*.
- Petersen, F., Mishra, A., Kuehne, H., Borgelt, C., Deussen, O., & Yurochkin, M. (2024). Uncertainty quantification via stable distribution propagation. *ICLR*.
- Pugnana, A., & Ruggieri, S. (2023). A model-agnostic heuristics for selective classification. *AAAI*.
- Rabanser, S., Thudi, A., Thakurta, A. G., Dvijotham, K., & Papernot, N. (2023). Training private models that know what they don't know. *NeurIPS*.
- Rabanser, S., et al. (2025). Selective prediction via training dynamics. *Transactions on Machine Learning Research*. arXiv:2205.13532.
- Satopää, V., Albrecht, J., Irwin, D., & Raghavan, B. (2011). Finding a "Kneedle" in a haystack: detecting knee points in system behavior. *ICDCS Workshops*.
- Siddiqui, S. A., Rajkumar, N., Maharaj, T., Krueger, D., & Hooker, S. (2023). Metadata archaeology: unearthing data subsets by leveraging training dynamics. *ICLR*.
- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*, 32, 323–332.
- Swayamdipta, S., Schwartz, R., Lourie, N., Wang, Y., Hajishirzi, H., Smith, N. A., & Choi, Y. (2020). Dataset cartography: mapping and diagnosing datasets with training dynamics. *EMNLP*.
- Toneva, M., Sordoni, A., Tachet des Combes, R., Trischler, A., Bengio, Y., & Gordon, G. J. (2019). An empirical study of example forgetting during deep neural network learning. *ICLR*.
- Traub, J., Bungert, T. J., Lüth, C. T., Baumgartner, M., Maier-Hein, K. H., Maier-Hein, L., & Jäger, P. F. (2024). Overcoming common flaws in the evaluation of selective classification systems. *NeurIPS*.
- Wu, Y.-C., Lyu, S.-H., Shang, H., Wang, X., & Qian, C. (2024). Confidence-aware contrastive learning for selective classification. *ICML*.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv:1708.07747.
- Zhang, W., Jiang, J., Shao, Y., & Cui, B. (2020). Snapshot boosting: a fast ensemble framework for deep neural networks. *Science China Information Sciences*, 63(1), 112102.
- Zhang, Y., Burer, S., & Street, W. N. (2006). Ensemble pruning via semi-definite programming. *Journal of Machine Learning Research*, 7, 1315–1338.
- Zhou, Z.-H., Wu, J., & Tang, W. (2002). Ensembling neural networks: many could be better than all. *Artificial Intelligence*, 137(1–2), 239–263.

## Appendix A. Reproducibility audit of the released code

The full notes, in Portuguese, are in `docs/reproducibility_notes.md`. Every change to the authors' code is listed there.

**Table 19.** Problems found in the released code, and what we did.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Training is stable at first (62% accuracy after 3 epochs), then diverges: the loss becomes NaN and accuracy falls to chance | The code's defaults (learning rate 0.1, weight decay $5 \cdot 10^{-4}$) differ from the paper's ($10^{-2}$ and $10^{-4}$, Sec. 4.1) | Pass the paper's values |
| 2 | NaN loss even with the entropy term's weight set to 0 | $\log 0$ when a softmax probability underflows to 0, and $0 \cdot (-\infty)$ = NaN | $\log(p + 10^{-12})$ |
| 3 | A crash when the validation predictions are concatenated | Validation was recorded once per epoch, as 1-D tensors, while test was recorded every 50 mini-batches | First `stack` instead of `cat`; later, validation is recorded at the same checkpoints as test, so both have $T$ checkpoints |
| 4 | A new 100-epoch run "finishes" in seconds, at 10% accuracy | The results folder ignored the training settings, so an earlier, failed run's model was silently reloaded | Folder names include every training setting and a results version; each run saves its `config.json` |
| 5 | Settings chosen on validation don't carry over to test | Validation images were augmented like training images (random crops and flips) | Validation uses the test transform |
| 6 | `import wandb` fails in a fresh environment | Unpinned dependencies (`sentry-sdk` 2.x, new `setuptools`) | Pin `sentry-sdk<2` and `setuptools<70`. On the cluster's H100 GPUs, use the CUDA 11.8 build of the same PyTorch |
| 7 | On Stanford Cars, the validation set is the whole training set, in the same order (found by reading the code, before any run) | The split stores its 90% and 10% in attributes that torchvision's Stanford Cars class never reads: it reads its own list of all samples | The class reads the split, as GTSRB's does: 7,329 training and 815 validation images, chosen with the run's seed |

We also save the true labels and the final model's softmax outputs, used for SR.

**Stanford Cars: an observation, not a fix.** With the code's settings, our Stanford Cars runs reach 3.6–5.0% test accuracy after 100 epochs, against the paper's 77.6% after 400. The model stays in a state with most images in one class, which the code's entropy term may favour (section 8.10). We tested neither that nor pretrained weights, which the code allows. We don't know whether problem 7 affected the paper's Stanford Cars results.

## Appendix B. Where the numbers come from

All scripts are in `experiments/analysis/` (`src/` in the submission), and run in this order: `run_pipeline.py`, `deep_analysis.py`, `check_expectations.py`, `phase5_posthoc.py`, `budget_sweep.py`, `budget_posthoc.py`, `report_tables.py`, `cars_food_posthoc.py`, `deep_figures.py`. Their outputs are in `experiments/analysis/output/` (`outputs/` in the submission). The notebook runs them all on the recorded predictions, then builds each table and figure from their outputs with `report_notebook.py`.

**Table 20.** Sources of the numbers in this report.

| In this report | Script | Output file | Working document with the details |
|---|---|---|---|
| Tables 1, 3, 7–10, 13 and 21; section 8.4 (checkpoint 0) | `report_tables.py` | `report_tables.txt` | — |
| Section 6 and Table 4; sections 7.1–7.2 and Table 6; Table 15, and the sweep's diagnostics in sections 8.1, 8.3 and 8.4 (where the picks fall, points at score 0, errors flagged) | `budget_sweep.py` | `budget_sweep.txt`, `budget_sweep.csv`, `budget_bootstrap.csv` | `expectations_budget.md`, `results_vs_expectations_budget.md` |
| Tables 11, 12 and 16; the floors and spans of training in sections 8.1, 8.3 and 8.4 | `budget_posthoc.py` | `budget_posthoc.txt`, `budget_floor.csv` | `results_vs_expectations_budget.md`, section 9 |
| Section 6 and Table 5, Phase 4 | `check_expectations.py` | `check_expectations.txt` | `expectations.md`, `results_vs_expectations.md` |
| Section 6 and Table 5, Phase 5 | `check_expectations.py` | `check_expectations_phase5.txt` | `expectations_phase5.md`, `results_vs_expectations_phase5.md` |
| The other diagnostics of section 8 | `deep_analysis.py` | `deep_analysis.txt`, `deep_analysis_phase5.txt`, `deep/*.csv` | `deep_analysis.md`; section 7 of `results_vs_expectations_phase5.md` |
| Post hoc checks in sections 8.6 and 8.7 | `phase5_posthoc.py` | `phase5_posthoc.txt` | `results_vs_expectations_phase5.md`, section 7 |
| Table 17 | `check_expectations.py` (`rule_regret`) | end of `check_expectations_phase5.txt` | `results_vs_expectations_phase5.md`, section 8 |
| Section 6 and Table 4, task 5.3; the Food-101 and Stanford Cars numbers of sections 7 and 8 | `check_expectations.py`, `budget_sweep.py`, `budget_posthoc.py`, `deep_analysis.py` | `check_expectations_cars_food.txt`, `deep_analysis_cars_food.txt`, and the files above | `expectations_cars_food.md`, `results_vs_expectations_cars_food.md` |
| Sections 8.9 and 8.10: the one-class start, Stanford Cars' final models, the training loss | `cars_food_posthoc.py` | `cars_food_posthoc.txt` | `results_vs_expectations_cars_food.md` |
| Table 18 | `report_notebook.py` (`table_18`), from the predictions, `deep/epochs.csv` and `budget_sweep.csv` | — | `results_vs_expectations_cars_food.md`, section 9 |
| Figures 1–6 | `deep_figures.py` (Figure 1 also by `budget_sweep.py`) | `figures/` | — |
| Sections 2.2, 3 (our first run) and 10 | `sanity_checks.py` | printed | `notebooks/diverse_checkpoint_selection.ipynb`; `docs/next_steps.md`, section 1 |

The working documents of the last column are in the project's repository, not in the submission: they record each analysis as it was done, and what they found is in this report. The weight shares in sections 2.2 and 8.4 follow from SPTD's formula alone. The tables of ties and of checkpoint 0 are only in `report_tables.txt`. Our first run (Phase 1, section 3) is not one of the 21 runs, and its predictions are not in the submission, so the few numbers that come from it (sections 2.2, 3 and 10) are not recomputed by the notebook.

<!-- cell: outputs -->

## Appendix C. Every rule's start and result

**Table 21.** Each rule's start epoch (whole epochs, mean over seeds) → diverse selection's test AURC at k = 3 (× 1000), with the verdict against R0 10%:
- ++ (−−) better (worse) beyond test noise in every seed;
- \+ (−) better (worse) in every seed by sign only;
- = otherwise.

The verdicts at k = 5 and 10 are in `report_tables.txt` (Appendix B).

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
