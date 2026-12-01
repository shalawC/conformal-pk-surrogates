"""Virtual patient populations with a controllable covariate shift.

A patient is generated in this order (see config.py for the source of each number):

  sex, weight                     -> same in every population
  age, serum creatinine (SeCr)    -> their distributions depend on shift severity s
  CLcr  = Cockcroft-Gault(age, weight, sex, SeCr)            deterministic
  CL, V1, V2, Q = population PK model + log-normal random effects (same in every pop.)
  loading dose, maintenance dose, interval = guideline + prescriber deviation

Only the marginal distributions of age and SeCr change with s, and they are independent
of everything generated before them. All later quantities are drawn from conditional
distributions that do not depend on s. Hence, for the full feature vector x,

    w_s(x) = p_s(x) / p_0(x) = [p_s(age) / p_0(age)] * [p_s(SeCr) / p_0(SeCr)],

which `log_density_ratio` evaluates exactly (truncation constants included). The
simulator output is a deterministic function of x, so P(Y | X) is identical in all
populations: the shift is a pure covariate shift by construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from . import config as C

# Columns given to surrogates and density-ratio estimators.
FEATURES = ["age", "male", "weight", "secr", "clcr", "cl", "v1", "v2", "q",
            "load_mg", "maint_mg", "interval_h"]


# --------------------------------------------------------------------------------------
# Truncated normal helpers (log-normal = truncated normal on the log scale)
# --------------------------------------------------------------------------------------
def _tn(mean, sd, lo, hi):
    return truncnorm((lo - mean) / sd, (hi - mean) / sd, loc=mean, scale=sd)


def _age_dist(severity):
    return _tn(C.AGE_MEDIAN + C.AGE_SHIFT_YEARS * severity, C.AGE_SD, C.AGE_MIN, C.AGE_MAX)


def _log_secr_dist(severity):
    mean = np.log(C.SECR_SOURCE_MEDIAN) + severity * np.log(C.SECR_SHIFT_RATIO)
    return _tn(mean, C.SECR_SD_LOG, np.log(C.SECR_MIN), np.log(C.SECR_MAX))


def log_density_ratio(df: pd.DataFrame, severity: float) -> np.ndarray:
    """Exact log w_s(x) = log p_s(x) - log p_0(x) for each row (oracle weights)."""
    age = df["age"].to_numpy()
    ls = np.log(df["secr"].to_numpy())
    return (_age_dist(severity).logpdf(age) - _age_dist(0.0).logpdf(age)
            + _log_secr_dist(severity).logpdf(ls) - _log_secr_dist(0.0).logpdf(ls))


# --------------------------------------------------------------------------------------
# Deterministic clinical formulas
# --------------------------------------------------------------------------------------
def cockcroft_gault(age, weight, male, secr_umol):
    """Creatinine clearance (mL/min), total body weight, SeCr floored at 60 umol/L."""
    scr_mgdl = np.maximum(secr_umol, C.SECR_FLOOR) / C.UMOL_PER_MGDL_CREATININE
    clcr = (140.0 - age) * weight / (72.0 * scr_mgdl)
    return np.where(np.asarray(male) > 0.5, clcr, C.CG_FEMALE_FACTOR * clcr)


def guideline_loading_dose(weight):
    idx = np.searchsorted(C.LOADING_WEIGHT_EDGES, weight, side="right")
    # edges (60, 90): <60 -> 0, 60..90 -> 1, >90 -> 2 ("60-90 kg" includes 90)
    idx = np.where(np.asarray(weight) == C.LOADING_WEIGHT_EDGES[1], 1, idx)
    return np.asarray(C.LOADING_DOSES_MG)[idx]


def guideline_maintenance(clcr):
    """(dose mg, interval h) from Table 5 of Thomson et al. The table prints integer
    bands (e.g. '40-54', '55-74'); for non-integer CLcr we use the lower edge of the
    next band as the cut-point, so 54.6 mL/min is in the '40-54' band."""
    idx = np.searchsorted(C.MAINT_CRCL_EDGES, clcr, side="right")
    # the last band is "> 110", so exactly 110 belongs to "90-110"
    idx = np.where(np.asarray(clcr) == C.MAINT_CRCL_EDGES[-1], len(C.MAINT_CRCL_EDGES) - 1, idx)
    return np.asarray(C.MAINT_DOSES_MG)[idx], np.asarray(C.MAINT_INTERVALS_H)[idx]


# --------------------------------------------------------------------------------------
# Sampler
# --------------------------------------------------------------------------------------
def sample_patients(n: int, severity: float, rng: np.random.Generator) -> pd.DataFrame:
    """Draw n virtual patients from the population with shift severity `severity`."""
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be in [0, 1]")
    u = rng.random  # all draws go through inverse-CDF of uniforms -> reproducible

    male = (u(n) < C.PROB_MALE).astype(float)
    weight = np.exp(_tn(np.log(C.WEIGHT_MEDIAN), C.WEIGHT_SD_LOG,
                        np.log(C.WEIGHT_MIN), np.log(C.WEIGHT_MAX)).ppf(u(n)))
    age = _age_dist(severity).ppf(u(n))
    secr = np.exp(_log_secr_dist(severity).ppf(u(n)))
    clcr = cockcroft_gault(age, weight, male, secr)

    eta = _tn(0.0, 1.0, -C.ETA_TRUNC_SD, C.ETA_TRUNC_SD)
    cl = (C.CL_TYPICAL_L_H * (1.0 + C.CL_CRCL_SLOPE * (clcr - C.CL_CRCL_REF))
          * np.exp(C.OMEGA_CL * eta.ppf(u(n))))
    v1 = C.V1_L_PER_KG * weight * np.exp(C.OMEGA_V1 * eta.ppf(u(n)))
    v2 = C.V2_L_PER_KG * weight * np.exp(C.OMEGA_V2 * eta.ppf(u(n)))
    q = C.Q_L_H * np.exp(C.OMEGA_Q * eta.ppf(u(n)))
    if np.any(cl <= 0):
        raise RuntimeError("non-positive clearance generated")

    load = guideline_loading_dose(weight)
    maint, interval = guideline_maintenance(clcr)
    step = rng.choice(C.DOSE_DEVIATION_STEPS, size=n, p=C.DOSE_DEVIATION_PROBS)
    maint = np.maximum(C.DOSE_STEP_MG, maint + step * C.DOSE_STEP_MG)

    return pd.DataFrame({
        "age": age, "male": male, "weight": weight, "secr": secr, "clcr": clcr,
        "cl": cl, "v1": v1, "v2": v2, "q": q,
        "load_mg": load, "maint_mg": maint, "interval_h": interval,
    })
