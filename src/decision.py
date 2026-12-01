"""Surrogate-or-simulator decision rules.

The decision is three-way: is the simulator output below, inside, or above the
therapeutic window [a, b]?  For a query x the system either ANSWERS with the surrogate's
class or DEFERS to the simulator (which is always right, at a compute cost).

With the nested interval family of conformal.py, define the *margin* of x as the largest
lambda for which C_lambda(x) still lies strictly inside one of the three regions:

    m(x) = max( (a - hi0)/scale,                        # entirely below the window
                min(lo0 - a, b - hi0)/scale,            # entirely inside
                (lo0 - b)/scale )                       # entirely above

and c(x) the region achieving the maximum. Every rule studied here has the form

    answer c(x)  if  m(x) > threshold(x),   otherwise defer,

and the rules differ only in how the threshold is calibrated:

    interval rule    threshold = conformal quantile of the scores  (controls coverage)
    CRC rule         threshold = conformal-risk-control lambda for the wrong-decision loss
    LTT rule         threshold certified by Learn-then-Test for the error rate among
                     answered queries (selective risk), with probability 1 - delta

The wrong-decision loss of a labelled point at threshold lambda is
    L(lambda) = 1{ m(x) > lambda and c(x) != class(y) },
which is non-increasing and right-continuous in lambda, bounded by 1, and 0 at
lambda = +inf, as conformal risk control requires.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom

from .conformal import Base

BELOW, INSIDE, ABOVE = 0, 1, 2
_TOL = 1e-12


def true_class(y, window) -> np.ndarray:
    a, b = window
    y = np.asarray(y, float)
    return np.where(y < a, BELOW, np.where(y > b, ABOVE, INSIDE))


def margins(base: Base, window):
    """Margin m(x) and candidate class c(x) for each point."""
    a, b = window
    cand = np.stack([(a - base.hi0) / base.scale,
                     np.minimum(base.lo0 - a, b - base.hi0) / base.scale,
                     (base.lo0 - b) / base.scale])
    return cand.max(axis=0), cand.argmax(axis=0)


def decide(margin, threshold):
    """True where the surrogate answers (margin strictly above the threshold)."""
    return np.asarray(margin) > np.asarray(threshold)


def decision_metrics(answer, cls, y, window) -> dict:
    """Marginal wrong-decision rate (deferrals count as correct), error rate among
    answered queries, and the fraction deferred."""
    wrong = answer & (cls != true_class(y, window))
    n_ans = int(answer.sum())
    return {
        "wrong_rate": float(wrong.mean()),
        "wrong_among_answered": float(wrong.sum() / n_ans) if n_ans > 0 else 0.0,
        "defer_frac": float(1.0 - answer.mean()),
    }


# --------------------------------------------------------------------------------------
# Conformal risk control (Angelopoulos et al. 2024, Theorem 1 and Proposition 2)
# --------------------------------------------------------------------------------------
def crc_threshold(m_cal, err_cal, alpha, w_cal=None, w_test=None):
    """lambda-hat = inf{ lambda >= 0 :
            (sum_i w_i L_i(lambda) + w_test * 1) / (sum_i w_i + w_test) <= alpha }.

    m_cal:   margins of the calibration points
    err_cal: True where the candidate class of a calibration point is wrong
    w_cal, w_test: likelihood-ratio weights (None = unweighted, exchangeable case).
    Returns a scalar when w_test is None, else one threshold per test point; +inf
    means "always defer".
    """
    m_cal = np.asarray(m_cal, float)
    err_cal = np.asarray(err_cal, bool)
    n = len(m_cal)
    scalar = w_test is None
    w_cal = np.ones(n) if w_cal is None else np.asarray(w_cal, float)
    w_test = np.ones(1) if scalar else np.atleast_1d(np.asarray(w_test, float))

    # only wrong points with positive margin can ever contribute to the loss
    sel = err_cal & (m_cal > 0)
    order = np.argsort(m_cal[sel], kind="stable")
    m_e = m_cal[sel][order]
    cw = np.cumsum(w_cal[sel][order])
    total_err = cw[-1] if len(cw) else 0.0
    budget = alpha * (w_cal.sum() + w_test) - w_test       # allowed weighted error mass

    out = np.full(len(w_test), np.inf)
    ok = budget >= -_TOL * (1 + np.abs(w_test))
    zero = ok & (total_err <= budget + _TOL * (1 + total_err))
    out[zero] = 0.0
    rest = ok & ~zero
    if rest.any():
        # smallest j with (total_err - cw[j]) <= budget  <=>  cw[j] >= total_err - budget
        need = (total_err - budget[rest]) * (1.0 - _TOL)
        j = np.searchsorted(cw, need, side="left")
        out[rest] = m_e[np.minimum(j, len(m_e) - 1)]
    return float(out[0]) if scalar else out


# --------------------------------------------------------------------------------------
# Learn then Test (Angelopoulos et al. 2025) for the selective risk
# --------------------------------------------------------------------------------------
def ltt_threshold(m_cal, err_cal, alpha, delta, grid) -> float:
    """Fixed-sequence test over a data-independent, decreasing grid of thresholds.

    H_lambda: P(wrong | answered at lambda) > alpha. Conditional on the number n of
    answered calibration points, the number k of wrong ones is Binomial(n, risk), so
    p = P(Bin(n, alpha) <= k) is a valid p-value. Hypotheses are tested from the most
    conservative threshold downwards and testing stops at the first non-rejection, which
    controls the family-wise error at level delta. Returns the smallest certified
    threshold, or +inf if none is certified. Requires i.i.d. calibration data from the
    deployment distribution.
    """
    m_cal = np.asarray(m_cal, float)
    err_cal = np.asarray(err_cal, bool)
    grid = np.sort(np.asarray(grid, float))[::-1]
    best = np.inf
    for lam in grid:
        ans = m_cal > lam
        n = int(ans.sum())
        k = int((ans & err_cal).sum())
        p = 1.0 if n == 0 else float(binom.cdf(k, n, alpha))
        if p > delta:
            break
        best = float(lam)
    return best


def rejection_sample(w, rng: np.random.Generator, w_max=None) -> np.ndarray:
    """Boolean mask keeping point i with probability w_i / w_max.

    If w is the exact likelihood ratio and w_max an upper bound on it, the kept points
    are an i.i.d. sample from the target distribution (von Neumann rejection sampling;
    used for covariate shift by Park et al. 2022).
    """
    w = np.asarray(w, float)
    w_max = float(w.max()) if w_max is None else float(w_max)
    return rng.random(len(w)) < np.minimum(w / w_max, 1.0)
