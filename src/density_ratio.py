"""Density-ratio estimation by probabilistic classification.

A classifier is trained to separate source covariates (label 0) from target covariates
(label 1). With p(x) = P(label = 1 | x),

    w-hat(x) = p(x) / (1 - p(x)) * n_source / n_target

estimates w(x) = p_target(x) / p_source(x). Only unlabelled covariates are needed, and
they come from files that are disjoint from the calibration and test data.

Two estimators:
  "lr"   logistic regression on standardised features (log-transformed where positive).
         In this study the true log-ratio is linear in age and in log(SeCr), so this
         estimator is correctly specified: it shows the best case for estimated weights.
  "gbc"  gradient-boosted trees: flexible and not tied to the form of the shift, as one
         would use when the shift mechanism is unknown; it is noisier in the tails.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ESTIMATORS = ("lr", "gbc")
_EPS = 1e-6


def fit_density_ratio(x_source, x_target, kind: str, seed: int = 0):
    """Return a function x -> log w-hat(x)."""
    x = np.vstack([x_source, x_target])
    lab = np.concatenate([np.zeros(len(x_source)), np.ones(len(x_target))])
    if kind == "lr":
        clf = LogisticRegression(C=1.0, max_iter=2000)
    elif kind == "gbc":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                             random_state=seed)
    else:
        raise ValueError(kind)
    clf.fit(x, lab)
    offset = np.log(len(x_source) / len(x_target))

    def log_w(z):
        p = np.clip(clf.predict_proba(z)[:, 1], _EPS, 1 - _EPS)
        return np.log(p) - np.log1p(-p) + offset

    return log_w


def quality(log_w_hat_source, log_w_true_source, log_w_hat_s_holdout=None,
            log_w_hat_t_holdout=None) -> dict:
    """Diagnostics of an estimated ratio, evaluated on a source sample.

    delta_w is the Lei-Candes error term (1/2) E_source | w-hat/E[w-hat] - w |, i.e. the
    total-variation distance between the true target covariate distribution and the one
    implied by the estimated weights. It can be computed here only because the oracle
    ratio is known.
    """
    w_hat = np.exp(log_w_hat_source)
    w_hat = w_hat / w_hat.mean()
    w = np.exp(log_w_true_source)
    out = {
        "delta_w": float(0.5 * np.mean(np.abs(w_hat - w))),
        "ess_frac_hat": float(w_hat.sum() ** 2 / (len(w_hat) * (w_hat ** 2).sum())),
        "ess_frac_true": float(w.sum() ** 2 / (len(w) * (w ** 2).sum())),
        "logw_rmse": float(np.sqrt(np.mean((np.log(w_hat) - log_w_true_source) ** 2))),
        "w_hat_max": float(w_hat.max()),
        "w_true_max": float(w.max()),
    }
    if np.std(log_w_true_source) > 0:
        out["logw_corr"] = float(np.corrcoef(np.log(w_hat), log_w_true_source)[0, 1])
    else:
        out["logw_corr"] = np.nan
    if log_w_hat_s_holdout is not None:
        sc = np.concatenate([log_w_hat_s_holdout, log_w_hat_t_holdout])
        lab = np.concatenate([np.zeros(len(log_w_hat_s_holdout)), np.ones(len(log_w_hat_t_holdout))])
        out["auc_holdout"] = float(roc_auc_score(lab, sc))
    return out
