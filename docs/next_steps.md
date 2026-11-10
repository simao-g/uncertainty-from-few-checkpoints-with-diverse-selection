# Next Steps: SPTD Under a Checkpoint Budget

*Last updated: 2026-11-10*

**Assignment:** pick a paper, find a limitation, and try to correct it (MSc AI, Advanced Topics in ML).
**Paper:** Rabanser et al., *Selective Prediction via Training Dynamics*, TMLR 2025 ([arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)).

## TL;DR

- The baseline reproduction is solid (see `reproducibility_notes.md`).
- The diverse selection in `notebooks/diverse_checkpoint_selection.ipynb` does beat uniform selection. **But the gain comes from *when* the chosen checkpoints are from (epochs 10–24, before the first learning-rate drop), not from diversity.** Random or evenly spaced checkpoints from that window do just as well.
- The paper already studies **how many** checkpoints are needed (Sec. 4.1, Fig. 6), but not **which** ones to keep. That gap is our project.
- **Decision: stick with this one limitation and go deep** instead of adding a second one (see section 4).
- Next: add controls to the notebook, make design choices on validation only, add a Softmax Response baseline, run 3 seeds and a learning-rate schedule experiment, and test a tie-breaking fix (section 5).

## 1. What the extra checks show

Run analysed: seed 42, CIFAR-10, 100 epochs, lr 0.01, weight decay 1e-4, weighting exponent 3. Validation predictions are saved once per epoch (100 checkpoints) and test predictions every 50 batches (800 checkpoints). As in the notebook, checkpoints are selected on validation and mapped to test by relative position in training. Metric: AURC as computed in the notebook (lower is better).

To reproduce, run `python experiments/analysis/sanity_checks.py` from the repository root. It needs only NumPy (no PyTorch), takes 1–2 minutes, and matches the notebook's numbers exactly.

**Test AURC by selection strategy** (± is the standard deviation over 300 random draws)

| Strategy | k=3 | k=5 | k=8 | k=10 |
|---|---|---|---|---|
| Last k epochs | 0.0801 | 0.0744 | 0.0692 | 0.0674 |
| Uniform (notebook) | 0.0634 | 0.0495 | 0.0372 | 0.0350 |
| Random, whole run | 0.0535 ± 0.0076 | 0.0442 ± 0.0064 | 0.0369 ± 0.0043 | 0.0342 ± 0.0034 |
| **Diverse (notebook)** | **0.0485** | **0.0379** | **0.0323** | **0.0309** |
| Random, epochs 10–24 only | 0.0445 ± 0.0012 | 0.0376 ± 0.0010 | 0.0326 ± 0.0007 | 0.0308 ± 0.0005 |
| Evenly spaced in epochs 10–24, plus epoch 98 | 0.0456 | 0.0379 | 0.0319 | 0.0302 |
| Greedy search that minimises validation AURC | 0.0522 | 0.0372 | 0.0321 | 0.0311 |

References: epoch 98 alone gives 0.0912; all 800 test checkpoints give 0.0171.

What this means:

1. Diverse beats uniform at every k, and beats 68%, 86%, 93% and 87% of random draws (k = 3, 5, 8, 10). The notebook's single random draw (seed 0) was a lucky one at k=3.
2. **Every checkpoint the diverse method picks lies in epochs 10–24.** Random or evenly spaced checkpoints from that window match or beat it, so the gain is explained by training phase, not by diversity.
3. Late checkpoints carry almost no ranking signal. "Last k epochs" is the worst strategy, and epoch 98 alone barely ranks anything.
4. The 10% warmup cut is also preferred on validation (k=3: 0.0379 with it vs 0.0472 without), so it can be justified without looking at the test set.
5. Directly optimising validation AURC doesn't beat diverse on test, because it overfits validation.

**Why that window?** The learning rate halves at epochs 25, 50 and 75 (`MultiStepLR` with `--schedule-interval 25` and `--schedule-gamma 0.5`). Predictions change most between consecutive epochs before the first drop:

| Epochs | 0–10 | 10–25 | 25–50 | 50–75 | 75–99 |
|---|---|---|---|---|---|
| Validation points whose disagreement flag flips between consecutive epochs (mean) | 1008 | 708 | 553 | 443 | 398 |

### Mechanism: the score is too coarse with few checkpoints

With k checkpoints, each test point gets k yes/no disagreement flags, so the score can take at most 2^k values. Points with the same score cannot be ranked against each other.

| Checkpoints used | Distinct score values | Test points with score 0 | Error rate among them |
|---|---|---|---|
| Last 3 epochs | 8 | 95.1% | 8.0% |
| Uniform (notebook), k=3 | 4 | 89.7% | 6.2% |
| Diverse, k=3 | 8 | 75.7% | 4.3% |
| Epochs 10, 17, 24 | 8 | 74.3% | 3.5% |
| Uniform (notebook), k=10 | 356 | 73.2% | 2.8% |
| Diverse, k=10 | 585 | 64.2% | 2.1% |
| All 800 | 8102 | 5.2% | 0.2% |

The overall test error is 10.2%. Late checkpoints almost always agree with the final model, so nearly every point ties at 0. Mid-training checkpoints, where hard examples are still being learned, split that group and leave a cleaner one. This fits the paper's own argument that difficult examples are learned later (it cites Jiang et al. 2020).

**Practical consequence:** a threshold can't split tied points, so the lowest coverage you can choose (other than rejecting everything) is the size of the score-0 group. That's about 90% for uniform with k=3, 76% for diverse with k=3, and 5% with all 800 checkpoints. AURC hides this.

## 2. What the paper already covers

This comes from the arXiv v4 HTML version. Check the numbers against the PDF before citing them.

- **Cost:** Table 2 lists SPTD's storage and inference cost as O(T), where T is the number of checkpoints.
- **Number of checkpoints:** Sec. 4.1, "Checkpoint Selection Strategy" (Fig. 6). 25–50 checkpoints give favourable trade-offs, and 10 are enough at high coverage. The sub-sampling scheme isn't specified, and the paper doesn't study *which* checkpoints to keep.
- **Weighting:** v_t = (t/T)^k, motivated by late disagreements being more indicative of errors. The paper finds k in [1, 3] works best.
- **Continuous variants:** Appendix A (jump score, variance of confidence). These performed worse than the main score, but were only tested with all checkpoints.
- **Setup:** Table 3 appears to use T=1600 checkpoints and k=2 for CIFAR-10, with 200 epochs. We used 100 epochs, T=800 and k=3.
- **Metrics:** selective accuracy at fixed coverage (Table 1). Appendix B.4 adds 1−AUACC, ANSC and AUROC; AURC is not used by name.

## 3. How to pitch the project

> SPTD's storage and inference cost grows linearly with the number of checkpoints (Table 2). The authors show the count can be reduced (Fig. 6) but not *which* checkpoints to keep. We show that at a fixed small budget the choice changes AURC almost 2×: 0.080 with the last epochs vs 0.045 with mid-training ones at k=3, against 0.017 with all checkpoints. We explain why (score resolution and ties), propose a selection rule and a tie-breaking fix, and test them across seeds, learning-rate schedules and datasets.

## 4. Scope decision: one limitation, several angles

We stay on one limitation, *SPTD under a checkpoint budget*, and present it in four connected parts:

1. **Which** checkpoints to keep: mid-training beats late at the same budget.
2. **Why**: score resolution and ties.
3. **Practical cost**: low coverage levels can't be selected at all.
4. **A fix aimed at the cause**: a continuous tie-breaker (Tier 3).

Secondary contribution: the reproducibility audit already in `reproducibility_notes.md` (wrong default hyperparameters, NaN in the entropy term, the `cat`/`stack` bug, stale-results reuse).

We'd add a second limitation only if the rubric explicitly rewards several, or if Tiers 1–2 are done with time to spare. In that case, pick something small that reuses existing runs and put it in the discussion section.

## 5. Task list

### Tier 1: no new training

- [ ] **1.1** Reframe the limitation in the report around cost and "which checkpoints". Cite Table 2, Sec. 4.1/Fig. 6 and Appendix A.
- [ ] **1.2** Port the controls from `experiments/analysis/sanity_checks.py` into the notebook: last k epochs, random and evenly spaced picks from epochs 10–24, epoch 98 alone, and random selection reported as mean ± sd over many draws instead of seed 0.
- [ ] **1.3** Add the ties table and the lowest-selectable-coverage numbers.
- [ ] **1.4** Make every design choice (warmup, window, k) on **validation**, and evaluate on test once. Cell 13 (warmup ablation) currently compares on test; switch it to validation AURC.
- [ ] **1.5** Softmax Response (SR) baseline. In the `nntd` path, `get_sc_scores` already computes the final model's softmax on test and validation (`main.py:242–304`), but the NNTD score then overwrites it. Add the following next to the `true_te.pt` save (`main.py:670–671`):
  ```python
  torch.save(softmaxes_te.cpu(), f"{args.results_path}softmax_te.pt")
  torch.save(softmaxes_val.cpu(), f"{args.results_path}softmax_val.pt")
  ```
  Then re-run the seed-42 command. Because `model_epoch100_run0.pt` already exists, it skips training and only re-evaluates; this is the Problem 4 behaviour, useful here. The SR score is 1 − max softmax. Do this **before** task 2.0, or rename the results folder to match the new naming afterwards.
- [ ] **1.6** Also report the paper's metric: selective accuracy at fixed coverage, in the style of Table 1. Define AURC precisely in the report; the notebook integrates risk over a 101-point coverage grid using `accuracy_coverage_tradeoff`.
- [ ] **1.7** Align with the paper's weighting exponent (k=2 for CIFAR-10) or report both. This only changes `NNTD_K_WEIGHT` in the notebook, with no retraining. Also state the 100 vs 200 epochs difference.
- [ ] **1.8** Compute bootstrap confidence intervals over test points for the key AURC differences.

### Tier 2: cluster runs

- [ ] **2.0** Before any new run, fix the results-folder collision. `determine_derived_params` (`main.py:76–96`) names the folder only by dataset, method, seed and epsilon. Add the training settings to `args.identifier`, just before the line that sets `args.results_path`:
  ```python
  args.identifier += f"_ep{args.epochs}_lr{args.lr}_wd{args.weight_decay}_si{args.schedule_interval}"
  ```
  Otherwise a run that reuses a seed silently reloads old results (Problem 4).
- [ ] **2.1** Run seeds 43 and 44 with the default schedule. Add `--log-checkpoints`, which saves model and optimizer state every epoch (roughly 9 GB per run, so check the disk quota). That way softmax outputs at any epoch can be computed later without retraining.
  ```bash
  cd sptd_code
  WANDB_MODE=offline python main.py --sc-method nntd --epochs 100 --dataset cifar10 \
    --gpu-id 0 --seed 43 --lr 0.01 --weight-decay 0.0001 --log-checkpoints
  ```
  On the cluster, put the command in a copy of `experiments/slurm/treino2.sh` and submit it from `sptd_code/` (see the script's header).
- [ ] **2.2** Learning-rate schedule experiment: the same command with `--schedule-interval 50`, so the LR halves only at epoch 50, for seeds 42–44. **This is the decisive experiment.** The question is whether the diverse picks move with the schedule while a fixed epochs-10–24 window gets worse.
  - If yes, diversity has real value: it finds the useful phase without knowing the schedule.
  - If no, the result is "keep mid-training checkpoints", and diversity is just one way to find them.
- [ ] **2.3** Second dataset: `--dataset cifar100` is preferred, `svhn` is cheaper. Use at least the default schedule, and 3 seeds if possible.

### Tier 3: a fix aimed at the cause

- [ ] **3.1** SR tie-breaker. Rank by the SPTD score first, and use 1 − max softmax only to order points with equal SPTD scores (a lexicographic sort, e.g. `np.lexsort`, then use the rank as the score). This needs no extra forward passes, since the final model is run anyway. Requires task 1.5.
- [ ] **3.2** Soft disagreement at the k checkpoints, e.g. 1 − p_t(ŷ_T) instead of the 0/1 flag. This needs the per-epoch softmax from task 2.1. The paper found continuous variants worse with all checkpoints but never tested small budgets, where ties dominate.
- [ ] **3.3** Headline figure: AURC against forward passes per test input. Show SR (1 pass), our selections at k = 3…50, and full SPTD (800), and mark where each reaches the full-SPTD level.

**If short on time:** do Tier 1 plus tasks 2.0–2.2.

## 6. Report outline

1. Paper and reproduction summary (full notes in the appendix)
2. Limitation: O(T) cost; the paper studies how many checkpoints, not which
3. Diagnosis: selection results, the ties mechanism, coverage levels you can't select
4. Proposed fix(es)
5. Experiments: 3 seeds (mean ± sd), 2 datasets, SR baseline, the paper's metric and AURC
6. Ablations: window vs diversity, LR schedule, weighting exponent, warmup (on validation)
7. What didn't work
8. Limitations of our study
9. Appendix: reproducibility audit

## 7. Questions for the instructor

- Is "the fix works, but for a different reason than we hypothesised" an acceptable result?
- Does the rubric reward more than one limitation?

## References

- Rabanser et al. *Selective Prediction via Training Dynamics.* TMLR 2025. [arXiv:2205.13532](https://arxiv.org/html/2205.13532v4)
- Geifman & El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
- Jiang et al. (2020): the paper's source for "difficult examples are learned later". Take the exact reference from its bibliography.
- Toneva et al. *An Empirical Study of Example Forgetting during Deep Neural Network Learning.* ICLR 2019.
- Gonzalez. *Clustering to Minimize the Maximum Intercluster Distance.* Theoretical Computer Science, 1985 (farthest-first / k-center).
- Sener & Savarese. *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR 2018.
- Huang et al. *Snapshot Ensembles: Train 1, Get M for Free.* ICLR 2017.
