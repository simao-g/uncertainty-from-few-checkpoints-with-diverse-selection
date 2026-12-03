# Report Draft: Evaluation Metrics

> **Superseded by [`report.md`](report.md) (2026-12-03).** Kept as an earlier draft, from the time when only the seed-42 CIFAR-10 run existed; use the report instead.

> **For the group, not part of the report text.** This is the draft for the metrics part of task 1.6 in `docs/next_steps.md`. Read the notes at the end before pasting it into the report.

---

## Evaluation metrics

**Selective classification.** A selective classifier pairs a classifier $f$ with a score $s(x)$ that grows as the classifier becomes less sure about $x$: for SPTD, $s(x) = \sum_t v_t \, a_t(x)$; for Softmax Response, $s(x) = 1 - \max_y p(y \mid x)$. Given a threshold $\tau$, it predicts $f(x)$ when $s(x) \le \tau$ and abstains otherwise. On a test set of $n$ points, the **coverage** is the fraction of points it accepts, and the **selective risk** is its error rate on the accepted points. Selective accuracy is $1 -$ selective risk.

**Ranking view.** Sort the test points by score, from the most confident to the least. Accepting the first $m$ points gives coverage $m/n$ and selective risk

$$r(m) = \frac{1}{m} \sum_{i=1}^{m} \mathbb{1}\left[f(x_{(i)}) \neq y_{(i)}\right].$$

Points with equal scores cannot be separated by any threshold. When a coverage level falls inside such a group, we count the group as ordered at random, so it contributes its average error rate.

**Selective accuracy at fixed coverage.** This is the metric of Table 1 in Rabanser et al. (2025): $1 - r(m)$ with $m = \operatorname{round}(c \cdot n)$, for coverages $c = 100\%, 90\%, \dots, 10\%$.

**AURC.** The area under the risk–coverage curve (Geifman et al., 2019) summarises all coverages in one number; lower is better:

$$\mathrm{AURC} = \frac{1}{n} \sum_{m=1}^{n} r(m).$$

**Lowest selectable coverage.** This is the share of test points that tie at the most confident score. A threshold accepts or rejects such a group as a whole, so no coverage between 0 and the size of the group can actually be chosen. For coverages in that range, the metrics above report the group's average, which is what random tie-breaking would achieve in expectation.

**Uncertainty.** For differences in AURC between two methods, we report 95% confidence intervals from a paired bootstrap over the test set: we draw $n$ test points with replacement, compute both methods' AURC on the same draw, and repeat 1,000 times. The interval runs from the 2.5th to the 97.5th percentile of the differences. It reflects the finite test set only; variation between training runs is measured with several seeds.

**References**

- Geifman, Y., Uziel, G., & El-Yaniv, R. (2019). Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers. *ICLR*.
- Rabanser, S., et al. (2025). Selective Prediction via Training Dynamics. *Transactions on Machine Learning Research*. arXiv:2205.13532.

---

## Notes for the group

- **Why not the released code's metric.** `accuracy_coverage_tradeoff` in `sptd_code/utils/eval_utils.py` approximates the curve with 100,000 thresholds spaced evenly between 0 and the highest score, then picks the threshold whose coverage is closest to each target. Every score below (highest score)/100,000 falls into the same step. For SPTD scores this doesn't matter (within 0.0002 of the exact AURC), but for scores that span many orders of magnitude, such as the stable Softmax Response score, it does (0.0213 instead of 0.0175). Our metrics compute the curve exactly from the ranking.
- **Softmax Response is computed stably.** In float32, the top softmax probability is exactly 1.0 for 57% of our test points, so $1 - \max_y p$ is exactly 0 for all of them and they tie. We compute the same quantity as the sum of the other nine probabilities, which has no ties. Mention this in the report, since the released code uses the unstable form.
- **Implementation.** `expected_errors`, `exact_aurc`, `selective_accuracy` and `paired_bootstrap` in `experiments/analysis/sanity_checks.py`. The metrics are in section 4 of the script's output and in notebook section 8f; the bootstrap intervals are in section 6 and notebook section 8h.
- **Reference.** Check the AURC citation (Geifman et al., 2019) against the SPTD paper's bibliography, and cite it the same way.
