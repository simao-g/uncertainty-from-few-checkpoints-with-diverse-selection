"""Rules R0-R6 that decide where the initial stage of training ends (section 3 of docs/next_steps.md).

Each rule returns `start`, the first validation checkpoint that diverse selection may pick, or None
if its condition never holds. All rules use validation data only. R1-R4 use predictions only
(no labels), like diverse selection itself; R5 uses validation labels; R6 knows the learning-rate
schedule.

Change rates are measured over one epoch, between checkpoint t and the checkpoint one epoch
earlier, so a threshold means the same thing however often checkpoints are recorded (once per
epoch in the old seed-42 run, 8 times per epoch for CIFAR and 11 for SVHN in the new runs).
"""
from dataclasses import dataclass

import numpy as np


SMOOTH_M = 3  # epochs averaged in the change rate used by R2 and R3


# --------------------------------------------------------------------------- training-dynamics curves
def change_rate(preds, lag):
    """c[t] = share of points whose predicted class differs between checkpoints t - lag and t (NaN for t < lag)."""
    c = np.full(preds.shape[1], np.nan)
    c[lag:] = (preds[:, lag:] != preds[:, :-lag]).mean(0)
    return c


def recent_change(preds, per_epoch, m):
    """Mean of the one-epoch change rate at t, t - 1 epoch, ..., t - (m-1) epochs: "do the last m
    checkpoints still change a lot?" NaN until m full epochs are available."""
    c = change_rate(preds, per_epoch)
    out = np.full_like(c, np.nan)
    for t in range(m * per_epoch, len(c)):
        out[t] = c[[t - j * per_epoch for j in range(m)]].mean()
    return out


def agreement_with_final(preds):
    """Share of points on which checkpoint t already predicts what the final model predicts."""
    return (preds == preds[:, -1:]).mean(0)  # float64, so a threshold such as 90% isn't missed by rounding


def accuracy_curve(preds, labels):
    return (preds == labels[:, None]).mean(0)


def _first(condition, after=0):
    """First index from `after` on where condition holds, or None."""
    hits = np.flatnonzero(condition[after:])
    return int(after + hits[0]) if len(hits) else None


def kneedle(y):
    """Knee of a falling, flattening curve (Satopää et al., 2011): after scaling both axes to
    [0, 1], the point farthest below the straight line from the first point to the last."""
    x = np.linspace(0, 1, len(y))
    y_n = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax((1 - x) - y_n))


# --------------------------------------------------------------------------- the rules
def r0_fixed_fraction(run, fraction):
    return int(fraction * run.T_val)


def r1_recent_change(run, m, threshold):
    r = recent_change(run.preds_val, run.per_epoch, m)
    with np.errstate(invalid="ignore"):
        return _first(r < threshold)


def r2_relative_change(run, fraction, m=SMOOTH_M):
    """The change rate falls below `fraction` of its peak; the peak is near the start of training,
    and using it (instead of a fixed early checkpoint) makes the rule independent of where the
    first full window falls."""
    r = recent_change(run.preds_val, run.per_epoch, m)
    peak = int(np.nanargmax(r))
    with np.errstate(invalid="ignore"):
        return _first(r < fraction * r[peak], after=peak)


def r3_knee(run, m=SMOOTH_M):
    """Kneedle on the change rate from its peak to the end of training."""
    r = recent_change(run.preds_val, run.per_epoch, m)
    peak = int(np.nanargmax(r))
    return peak + kneedle(r[peak:])


def r4_agreement(run, threshold):
    return _first(agreement_with_final(run.preds_val) >= threshold)


def r5_val_accuracy(run, fraction):
    acc = accuracy_curve(run.preds_val, run.true_val)
    return _first(acc >= fraction * acc[-1])


def r6_lr_drop(run):
    """First checkpoint trained with the lower learning rate: main.py's MultiStepLR lowers it
    after epoch schedule_interval - 1 (0-based), so from epoch schedule_interval on."""
    return run.schedule_interval * run.per_epoch


# --------------------------------------------------------------------------- the settings explored
@dataclass(frozen=True)
class RuleSetting:
    rule: str        # "R0", ..., "R6"
    setting: str     # e.g. "m=2, 10%"
    needs: str      # what the rule looks at besides validation predictions: "", "labels" or "LR schedule"
    fn: object
    params: tuple = ()

    @property
    def label(self):
        return f"{self.rule} {self.setting}".strip()

    def start(self, run):
        return self.fn(run, **dict(self.params))


def default_settings():
    """Every rule with the settings listed in section 3 of docs/next_steps.md."""
    s = [RuleSetting("R0", f"{f:.0%}", "", r0_fixed_fraction, (("fraction", f),))
         for f in (0.0, 0.05, 0.1, 0.2, 0.3)]
    s += [RuleSetting("R1", f"m={m}, <{thr:.0%}", "", r1_recent_change, (("m", m), ("threshold", thr)))
          for m in (2, 3) for thr in (0.05, 0.1, 0.15, 0.2)]
    s += [RuleSetting("R2", f"<{f:.0%} of peak", "", r2_relative_change, (("fraction", f),))
          for f in (0.25, 0.5)]
    s += [RuleSetting("R3", "knee", "", r3_knee)]
    s += [RuleSetting("R4", f">={thr:.0%}", "", r4_agreement, (("threshold", thr),))
          for thr in (0.7, 0.8, 0.9)]
    s += [RuleSetting("R5", f">={f:.0%} of final", "labels", r5_val_accuracy, (("fraction", f),))
          for f in (0.9, 0.95, 0.98)]
    s += [RuleSetting("R6", "first LR drop", "LR schedule", r6_lr_drop)]
    return s
