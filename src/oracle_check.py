"""Check that the oracle density ratio gives exact weighted-conformal coverage.

Run:  python -m src.oracle_check [--sim slow] [--reps 1500]

The main experiments re-split fixed pools of simulated patients, so their averages carry
a pool-level sampling error that does not shrink with the number of resplits (about
sqrt(0.09 / 20000) = 0.002 for a coverage of 0.9). This script removes that error for
the one question it can answer without the simulator: are the oracle weights of
population.py the exact density ratio? Every repetition draws FRESH source and target
patients; the response is synthetic noise whose scale grows with serum creatinine and
age, so that unweighted split conformal must under-cover on the target. With exact
weights, Theorem 2 of the paper requires coverage >= 1 - alpha. The same repetitions
also run the weighted CRC decision rule on a synthetic decision problem with a poor
surrogate; with exact weights Theorem 4(ii) requires a wrong-decision rate <= alpha.

Output: results/<sim>/oracle_check.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .conformal import (conformal_quantile, intervals, make_base, scores,
                        weighted_conformal_quantile)
from .decision import crc_threshold, decide, decision_metrics, margins, true_class
from .population import log_density_ratio, sample_patients

ROOT = Path(__file__).resolve().parents[1]
ALPHA, N_CAL, N_TEST = 0.1, 1000, 2000
ALPHA_CRC = 0.05


def one(rep: int, s: float):
    rng = np.random.default_rng([C.MASTER_SEED + 3, rep, int(round(100 * s))])
    cal, test = sample_patients(N_CAL, 0.0, rng), sample_patients(N_TEST, s, rng)

    def response(d):
        scale = np.exp(1.2 * np.log(d["secr"] / 80.0) + 0.02 * (d["age"] - 66.0))
        return (rng.normal(size=len(d)) * scale * (1.0 + 0.3 * np.log(d["cl"]))).to_numpy()

    y_cal, y_test = response(cal), response(test)
    sc = scores(make_base(mu=np.zeros(N_CAL)), y_cal)
    base_t = make_base(mu=np.zeros(N_TEST))
    lo, hi = intervals(base_t, conformal_quantile(sc, ALPHA))
    cov_u = np.mean((y_test >= lo) & (y_test <= hi))
    q = weighted_conformal_quantile(sc, np.exp(log_density_ratio(cal, s)),
                                    np.exp(log_density_ratio(test, s)), ALPHA)
    lo, hi = intervals(base_t, q)
    cov_w = np.mean((y_test >= lo) & (y_test <= hi))

    # Decision problem with a deliberately poor synthetic surrogate, so that the CRC
    # rule is binding: "simulator output" uniform on 4-22 mg/L, "surrogate" = output plus
    # noise whose scale grows with serum creatinine and age.
    def problem(d):
        y = rng.uniform(4.0, 22.0, len(d))
        scale = 1.5 * np.exp(1.0 * np.log(d["secr"] / 80.0) + 0.02 * (d["age"] - 66.0)).to_numpy()
        m, c = margins(make_base(mu=y + rng.normal(size=len(d)) * scale), C.TROUGH_WINDOW_MG_L)
        return y, m, c, c != true_class(y, C.TROUGH_WINDOW_MG_L)

    _, m_c, _, e_c = problem(cal)
    y_t, m_t, c_t, _ = problem(test)
    risk_u = decision_metrics(decide(m_t, crc_threshold(m_c, e_c, ALPHA_CRC)), c_t, y_t,
                              C.TROUGH_WINDOW_MG_L)["wrong_rate"]
    lam = crc_threshold(m_c, e_c, ALPHA_CRC, np.exp(log_density_ratio(cal, s)),
                        np.exp(log_density_ratio(test, s)))
    r_w = decision_metrics(decide(m_t, lam), c_t, y_t, C.TROUGH_WINDOW_MG_L)
    return cov_u, cov_w, risk_u, r_w["wrong_rate"], r_w["defer_frac"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="slow")
    ap.add_argument("--reps", type=int, default=1500)
    args = ap.parse_args()
    rows = []
    for s in C.SEVERITIES:
        if s == 0:
            continue
        r = np.array(Parallel(n_jobs=-1)(delayed(one)(i, s) for i in range(args.reps)))
        rows.append(dict(severity=s, alpha=ALPHA, n_cal=N_CAL, n_test=N_TEST, reps=args.reps,
                         cov_unweighted=r[:, 0].mean(), cov_oracle=r[:, 1].mean(),
                         cov_oracle_se=r[:, 1].std(ddof=1) / np.sqrt(len(r)),
                         alpha_crc=ALPHA_CRC, crc_risk_unweighted=r[:, 2].mean(),
                         crc_risk_oracle=r[:, 3].mean(),
                         crc_risk_oracle_se=r[:, 3].std(ddof=1) / np.sqrt(len(r)),
                         crc_defer_oracle=r[:, 4].mean()))
        print(rows[-1], flush=True)
    out = ROOT / "results" / args.sim
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "oracle_check.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
