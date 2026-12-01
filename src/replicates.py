"""R5  Fresh-data replicates.

The 100 resplits of the main study share one trained surrogate and one set of patient
pools, so their spread understates the variation a new study would see. Here the whole
chain is repeated K times from a different master seed: new training patients, a newly
fitted GBM surrogate and difficulty model, new calibration/test pools, new unlabelled
samples, and 20 resplits each. Only the main configuration is run (GBM, absolute
residual scores, n_cal = 2000, LR weights, interval and CRC rules).

Run:  python -m src.replicates [--sim slow] [--k 5] [--reps 20]
Output: results/<sim>/raw_replicates.csv.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config as C
from .conformal import conformal_quantile, coverage_and_width, intervals, kish_ess, make_base, scores, weighted_conformal_quantile
from .data import label
from .decision import crc_threshold, decide, decision_metrics, margins, true_class
from .density_ratio import fit_density_ratio
from .experiments import WINDOW
from .models import ALPHAS, Transform
from .population import FEATURES, log_density_ratio, sample_patients

ROOT = Path(__file__).resolve().parents[1]
SEVS = (0.0, 0.5, 1.0)
N_TRAIN, N_POOL, N_TEST, N_UNL, N_CAL = 10_000, 10_000, 5_000, 10_000, 2_000


def one_replicate(k, sim, reps):
    seed = C.MASTER_SEED + 1000 * (k + 1)
    ss = np.random.SeedSequence(seed).spawn(8)
    rng = [np.random.default_rng(s) for s in ss]
    train = label(sample_patients(N_TRAIN, 0.0, rng[0]), sim)
    pools = {0.0: label(sample_patients(N_POOL, 0.0, rng[1]), sim)}
    for i, s in enumerate(SEVS[1:]):
        pools[s] = label(sample_patients(N_TEST + 2000, s, rng[2 + i]), sim)
    unl = {s: sample_patients(N_UNL, s, rng[4 + i])[FEATURES] for i, s in enumerate(SEVS)}

    # surrogate: same recipe as src/models.py (70/30 split, GBM on log trough, GBM sigma)
    perm = np.random.default_rng(seed + 1).permutation(N_TRAIN)
    n_fit = int(0.7 * N_TRAIN)
    fit, aux = train.iloc[perm[:n_fit]], train.iloc[perm[n_fit:]]
    tf = Transform().fit(fit)
    gbm = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=seed + 1).fit(
        tf(fit), np.log(fit["trough"].to_numpy()))
    mu = lambda df: np.exp(gbm.predict(tf(df)))
    rmse_src = float(np.sqrt(np.mean((mu(pools[0.0]) - pools[0.0]["trough"].to_numpy()) ** 2)))

    rows = []
    src = pools[0.0]
    y_src = src["trough"].to_numpy()
    b_src = make_base(mu=mu(src))
    sc_src = scores(b_src, y_src)
    m_src, c_src = margins(b_src, WINDOW)
    e_src = c_src != true_class(y_src, WINDOW)
    rr = np.random.default_rng(seed + 2)
    for rep in range(reps):
        p = rr.permutation(N_POOL)
        cal, test0 = p[:N_CAL], p[N_CAL:N_CAL + N_TEST]
        xs = tf(unl[0.0].iloc[:N_UNL // 2])
        for s in SEVS:
            if s == 0:
                tp, test = src, test0
                w_c = w_t = None
                lw_c = None
            else:
                tp = pools[s]
                test = rr.choice(len(tp), N_TEST, replace=False)
                f = fit_density_ratio(xs, tf(unl[s]), "lr", seed=rep)
                lw_c, lw_t = f(tf(src.iloc[cal])), f(tf(tp.iloc[test]))
                w_c, w_t = np.exp(lw_c), np.exp(lw_t)
            y_t = tp["trough"].to_numpy()[test]
            b_t = make_base(mu=mu(tp.iloc[test]))
            m_t, c_t = margins(b_t, WINDOW)
            for alpha in ALPHAS:
                for wname in (("none",) if s == 0 else ("none", "lr")):
                    wc, wt = (None, None) if wname == "none" else (w_c, w_t)
                    q = conformal_quantile(sc_src[cal], alpha) if wname == "none" else weighted_conformal_quantile(sc_src[cal], wc, wt, alpha)
                    lo, hi = intervals(b_t, q)
                    for rule, thr in (("interval", q), ("crc", crc_threshold(m_src[cal], e_src[cal], alpha, wc, wt))):
                        r = dict(replicate=k, rep=rep, severity=s, alpha=alpha, weighting=wname, rule=rule,
                                 rmse_src=rmse_src, ess=float(N_CAL if wc is None else kish_ess(wc)))
                        r.update(decision_metrics(decide(m_t, thr), c_t, y_t, WINDOW))
                        if rule == "interval":
                            r.update(coverage_and_width(lo, hi, y_t))
                        rows.append(r)
    print(f"replicate {k}: rmse {rmse_src:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="slow")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    rows = [r for k in range(args.k) for r in one_replicate(k, args.sim, args.reps)]
    out = ROOT / "results" / args.sim / "raw_replicates.csv.gz"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print("rows:", len(rows))


if __name__ == "__main__":
    main()
