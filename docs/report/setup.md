# Report Draft: Experimental Setup

> **Superseded by [`report.md`](report.md) (2026-12-03).** Kept as an earlier draft, from the time when only the seed-42 CIFAR-10 run existed; use the report instead.

> **For the group, not part of the report text.** This is the draft for the setup part of task 1.7 in `docs/next_steps.md`. It describes the seed-42 run analysed so far; update it after the Tier 2 runs. Read the notes at the end before pasting it into the report.

---

## Experimental setup

**Data.** We use CIFAR-10. The 50,000 training images are shuffled and split into 45,000 for training and 5,000 for validation; the 10,000 test images are only used for the final results.

**Model and training.** Following the paper (Sec. 4.1), we train a ResNet-18 adapted to 32×32 images with SGD (learning rate 0.01, momentum 0.9, weight decay $10^{-4}$, batch size 128), halving the learning rate every 25 epochs. Training images are augmented with random crops and horizontal flips.

**Checkpoints.** Test predictions are recorded every 50 mini-batches (8 times per epoch) and validation predictions once per epoch, so 100 epochs give $T = 800$ test checkpoints and 100 validation checkpoints. Checkpoint subsets are chosen on the validation checkpoints and mapped to the test checkpoint at the same relative position in training.

**Notation.** The paper writes $k$ for the weighting exponent in $v_t = (t/T)^k$. We keep that, and write $B$ for the checkpoint budget, the number of checkpoints kept.

**Differences from the paper.**

- **Training length.** We train for 100 epochs instead of 200, because of compute limits, so $T = 800$ instead of 1600. The learning rate is therefore halved 3 times instead of 7, and ends 16 times higher (0.00125 instead of about 0.00008). The final model reaches 89.6% test accuracy, against 92.9% in the paper (Table 1).
- **Weighting exponent.** The paper uses $k = 2$ for CIFAR-10 (Table 3); the released code defaults to $k = 3$, which we use. With the same checkpoints, $k = 1, 2, 3$ give the same AURC to within 0.0003 for every subset we study, and 0.0170–0.0173 with all checkpoints.
- **Entropy term.** The released code adds an entropy-minimisation term to every method's training loss, SPTD's included: 0.01 times the summed entropy of the mini-batch's predictions (`--beta-entropy`). The paper mentions entropy regularisation only for the SAT baseline. We keep the code's default.
- **Validation images.** In the released code, validation images are augmented like training images. We fixed this (see the reproducibility appendix); the seed-42 run was made before the fix, so its validation predictions are augmented.
- **Seeds.** The results so far come from a single training run (seed 42).

---

## Notes for the group

- **Check against the paper:** the 92.9% (Table 1, CIFAR-10, 100% coverage) comes from `docs/reproducibility_notes.md`; confirm it in the PDF. Also confirm the training details of Sec. 4.1 (the reproducibility notes quote its learning rate, momentum and weight decay).
- **Final accuracy:** 89.6% is the final model (`softmax_te.pt`, notebook section 8e); the last recorded test checkpoint reaches 89.75% (it is one training step earlier).
- **Weighting exponent:** the numbers come from notebook section 8g and section 5 of `experiments/analysis/sanity_checks.py`.
- **After the Phase 3 runs:** update the validation sentence (new runs have clean validation), the seeds (report mean ± sd), and the checkpoints paragraph: since task 2.2, validation predictions are recorded at the same checkpoints as test (every 50 mini-batches), so both have $T = 800$ and no mapping by relative position is needed.
