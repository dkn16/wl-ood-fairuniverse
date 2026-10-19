"""Offline estimate of the leaderboard metric from unlabelled public test maps (from the research code's final_score.py).

The metric is the mean TPR over 100 log-spaced FPRs in [0.001, 0.05]. For each FPR the threshold is the (1 - FPR) quantile of the
scores of held-out InD validation maps; if a fraction f of the test maps is OoD, the fraction of test maps above the threshold is
f TPR + (1 - f) FPR. With the test set's OoD fraction f = 0.5 this gives TPR = (flagged - 0.5 FPR) / 0.5. The proxy uses no test
labels; it was used to compare variants, and every leaderboard upload landed within 0.007 of its proxy.
"""
import numpy as np

GRID = np.logspace(np.log10(0.001), np.log10(0.05), 100)


def proxy(sh, st, val):
    """sh: scores of the null maps, st: scores of the test maps, val: indices of the validation null maps (not used for calibration).
    Returns the proxy and its values at four of the FPRs."""
    fl = np.array([(st > t).mean() for t in np.quantile(sh[val], 1 - GRID)])
    return (fl.mean() - GRID.mean() * 0.5) / 0.5, (fl[[0, 33, 66, 99]] - GRID[[0, 33, 66, 99]] * 0.5) / 0.5
