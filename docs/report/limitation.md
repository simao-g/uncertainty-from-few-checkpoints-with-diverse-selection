# Report Draft: Limitation Section

> **Superseded by [`report.md`](report.md) (2026-12-03).** Kept as an earlier draft, from the time when only the seed-42 CIFAR-10 run existed; use the report instead.

> **For the group, not part of the report text.** This is the draft for task 1.1 in `docs/next_steps.md`. The numbers come from a single run (CIFAR-10, seed 42, 100 epochs, weighting exponent k=3) and must be updated after the seed runs. Read the notes at the end before pasting this into the report.

---

## Limitation: SPTD under a checkpoint budget

**How SPTD scores a test point.** SPTD (Rabanser et al., 2025) stores $T$ intermediate checkpoints $f_1, \dots, f_T$ during training. For a test point $x$, it compares each checkpoint's prediction with the final model's prediction. With $a_t(x) = \mathbb{1}[f_t(x) \neq f_T(x)]$, the score is

$$s(x) = \sum_{t=1}^{T} v_t \, a_t(x), \qquad v_t = \left(\frac{t}{T}\right)^{k},$$

and the points with the highest scores are rejected first. The increasing weights are chosen "to penalize late prediction disagreements as more indicative of a test point we will not predict correctly on" (Sec. 3.2).

**The cost.** Scoring a single test point requires a forward pass through every stored checkpoint. The authors acknowledge this: Table 2 lists SPTD's inference time and inference space as $O(T)$. By contrast, Softmax Response (Geifman & El-Yaniv, 2017) needs one forward pass of the final model. In the paper's CIFAR-10 configuration, $T = 1600$ (Table 3). That means 1600 forward passes per test input and roughly 72 GB of stored ResNet-18 weights, at about 45 MB per checkpoint. Our 100-epoch reproduction uses $T = 800$.

**What the paper does about it.** In Section 4.1 ("Checkpoint Selection Strategy"), the authors write that "to reduce computational cost, we study the sensitivity of SPTD with respect to the checkpointing resolution". They report "favorable coverage/error trade-offs between 25 and 50 checkpoints" and that "even sub-sampling 10 intermediate models is sufficient for SOTA selective classification". The caption of Fig. 6 adds that "at low coverage, a more detailed characterization of training dynamics helps." This study varies **how many** checkpoints are kept. The paper does not specify **which** checkpoints are kept, and the released code only supports uniform sub-sampling, i.e. every $n$-th checkpoint.

**Why the choice matters.** At small budgets, which checkpoints are kept matters as much as how many. On our CIFAR-10 reproduction, with a budget of $B = 3$ checkpoints (we write $B$ for the number of checkpoints kept, since the paper uses $k$ for the weighting exponent):

| Method | Forward passes per input | Exact AURC (lower is better) | Lowest selectable coverage |
|---|---|---|---|
| SPTD, last three epochs (96, 97, 98) | 4 | 0.0801 | 95.1% |
| SPTD, uniformly spaced (epochs 0, 33, 66) | 4 | 0.0635 | 89.7% |
| SPTD, mid-training (epochs 10, 17, 24) | 4 | 0.0419 | 74.3% |
| SPTD, all 800 checkpoints (reference) | 800 | 0.0170 | 5.2% |
| Softmax Response (final model only) | 1 | 0.0175 | ≈0% |

Both metrics are defined in the metrics section. Keeping three mid-training checkpoints instead of the last three almost halves the AURC (0.080 to 0.042) at the same cost; the difference, −0.038, has a 95% bootstrap interval of [−0.042, −0.034]. Yet even the best three-checkpoint subset is far behind Softmax Response, which needs only the final model's forward pass: at small budgets, SPTD on its own loses to its cheapest baseline.

**Why: the score becomes too coarse.** With $B$ binary indicators, $s(x)$ can take at most $2^B$ distinct values, and points with equal scores cannot be ranked against each other. Late checkpoints almost always agree with the final model. Keeping only those leaves 95% of test points tied at $s = 0$. No threshold can split this group, so the selective classifier cannot offer any coverage between 0% and 95%. In terms of the paper's own metric, its selective accuracy stays at about 92% for every coverage from 90% down, while Softmax Response reaches 99.6% at 50% coverage and 100% at 10%. Mid-training checkpoints, taken while hard examples are still being learned, disagree with the final model more often. They shrink the tied group to 74% and make it purer: its error rate falls from 8.0% to 3.5%. This agrees with the observation, cited by the authors, that difficult examples are learned later in training (Jiang et al., 2020).

**Open questions.** The authors also tried continuous alternatives to the binary score (Appendix A), which "lead to selective classification performance worse than our main method". However, these were evaluated with all checkpoints, where ties are rare. This leaves two questions, which this work addresses:

1. Given a budget of $B$ checkpoints, which checkpoints should SPTD keep, and can they be chosen without labels or knowledge of the training schedule?
2. Can the score's resolution at small $B$ be improved without extra forward passes, for example by breaking ties with the final model's confidence, so that a few checkpoints add to Softmax Response instead of losing to it?

**References**

- Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS*.
- Jiang et al. (2020). Take the exact reference from the SPTD paper's bibliography.
- Rabanser, S., et al. (2025). Selective Prediction via Training Dynamics. *Transactions on Machine Learning Research*. arXiv:2205.13532.

---

## Notes for the group

- **Single run.** All numbers come from CIFAR-10, seed 42, 100 epochs, with weighting exponent $k = 3$, the code's default. The paper uses $k = 2$ for CIFAR-10 (Table 3); notebook section 8g shows the numbers in this section are the same with $k = 2$. Recompute after task 2.1, and report mean ± sd over seeds.
- **Test-set leakage.** The epochs 10–24 window was found after looking at test results, so present this table only as motivation. Task 1.4 chose a window on validation instead (epochs 6–65, test AURC 0.046 at B=3), but this run's validation images were augmented (Problem 5 in `docs/reproducibility_notes.md`). Redo that choice on the new runs and report it in the experiments section.
- **Softmax Response.** SR is computed in its numerically stable form (see `docs/report/metrics.md`). It uses the final model's predictions (test accuracy 89.64%), while SPTD uses those of the last recorded checkpoint (89.75%), so the small gap between SR and SPTD with all checkpoints isn't meaningful. The gap to the small subsets is.
- **Reproducing the numbers.** Run `python experiments/analysis/sanity_checks.py` from the repository root. Sections 3 and 4 of its output print every number in this section; notebook sections 8c, 8e and 8f reproduce them.
- **Uniform sub-sampling in the code.** This refers to `calculate_nntd_sum_score` in `sptd_code/sc_methods/nntd.py` (`weight_vals[:, start::step]`, set by `--nntd-eval-checkpoints-start` and `--nntd-eval-checkpoints-step`). The paper's text does not say how it sub-samples.
- **Storage estimate.** This assumes the standard CIFAR ResNet-18 in `sptd_code/models/resnet.py`, with about 11.2 million float32 parameters (45 MB). 1600 × 45 MB ≈ 72 GB.
- **Quotes.** These were taken from the arXiv v4 HTML version. Check the wording and add page numbers from the PDF.
