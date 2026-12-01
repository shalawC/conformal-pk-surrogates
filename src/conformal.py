"""Split conformal prediction, unweighted and weighted.

Every interval method in this project is written as a nested family

    C_lambda(x) = [lo0(x) - lambda * scale(x),  hi0(x) + lambda * scale(x)],  lambda >= 0,

described by a `Base` triple (lo0, hi0, scale):

    absolute residual score      lo0 = hi0 = mu(x),            scale = 1
    normalised residual score    lo0 = hi0 = mu(x),            scale = sigma(x)
    CQR                          lo0 = q_lo(x), hi0 = q_hi(x), scale = 1

The conformity score of a labelled point is the smallest lambda (possibly negative, as
in CQR) whose interval contains y:

    s(x, y) = max(lo0(x) - y, y - hi0(x)) / scale(x).

For CQR a negative calibrated quantile shrinks the band; if it would invert the interval
the interval is empty, which we represent by lo > hi (width reported as 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TOL = 1e-12


@dataclass
class Base:
    lo0: np.ndarray
    hi0: np.ndarray
    scale: np.ndarray

    def __getitem__(self, idx) -> "Base":
        return Base(self.lo0[idx], self.hi0[idx], self.scale[idx])

    def __len__(self) -> int:
        return len(self.lo0)


def make_base(mu=None, sigma=None, q_lo=None, q_hi=None) -> Base:
    if mu is not None:
        mu = np.asarray(mu, float)
        scale = np.ones_like(mu) if sigma is None else np.asarray(sigma, float)
        return Base(mu, mu, scale)
    q_lo, q_hi = np.asarray(q_lo, float), np.asarray(q_hi, float)
    return Base(q_lo, q_hi, np.ones_like(q_lo))


def scores(base: Base, y) -> np.ndarray:
    y = np.asarray(y, float)
    return np.maximum(base.lo0 - y, y - base.hi0) / base.scale


def intervals(base: Base, q):
    """Interval end points for threshold(s) q (scalar or one value per point)."""
    q = np.asarray(q, float)
    with np.errstate(invalid="ignore"):
        lo = np.where(np.isinf(q), -np.inf, base.lo0 - q * base.scale)
        hi = np.where(np.isinf(q), np.inf, base.hi0 + q * base.scale)
    return lo, hi


def conformal_quantile(cal_scores, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest calibration score; +inf if that exceeds n."""
    s = np.sort(np.asarray(cal_scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1.0 - alpha) - _TOL))
    return float(s[k - 1]) if 1 <= k <= n else (np.inf if k > n else -np.inf)


def weighted_conformal_quantile(cal_scores, w_cal, w_test, alpha: float) -> np.ndarray:
    """Weighted split conformal threshold of Tibshirani et al. (2019), one per test point.

    For a test point with weight w, the calibration scores get probabilities
    w_i / (sum_j w_j + w) and the remaining mass w / (sum_j w_j + w) sits at +inf.
    The threshold is the (1 - alpha)-quantile of that distribution. Weights need only be
    known up to a common positive factor.
    """
    s = np.asarray(cal_scores, float)
    w_cal = np.asarray(w_cal, float)
    w_test = np.atleast_1d(np.asarray(w_test, float))
    if np.any(w_cal < 0) or np.any(w_test < 0):
        raise ValueError("weights must be non-negative")
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    cw = np.cumsum(w_cal[order])
    total = cw[-1]
    target = (1.0 - alpha) * (total + w_test)
    idx = np.searchsorted(cw, target * (1.0 - _TOL), side="left")
    n = len(s_sorted)
    return np.where(idx < n, s_sorted[np.minimum(idx, n - 1)], np.inf)


def kish_ess(w) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def coverage_and_width(lo, hi, y):
    """Empirical coverage, mean finite width, median width, fraction of infinite intervals."""
    y = np.asarray(y, float)
    cov = float(np.mean((y >= lo) & (y <= hi)))
    width = np.maximum(hi - lo, 0.0)
    finite = np.isfinite(width)
    return {
        "coverage": cov,
        "width_mean_finite": float(width[finite].mean()) if finite.any() else np.nan,
        "width_median": float(np.median(width)),
        "frac_infinite": float(1.0 - finite.mean()),
    }
