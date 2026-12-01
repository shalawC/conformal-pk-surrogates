"""All experiments (Phase 5).

Run:  python -m src.experiments [--sim slow] [--reps 100] [--n-jobs -1]

Protocol (fixed before any result was looked at):
  * 100 random resplits. In each, the source pool (20,000 labelled source patients,
    never used for training) is permuted; the first n_cal points are the calibration
    set and 5,000 further points are the unshifted test set (severity 0). For each
    severity > 0 the test set is a random 5,000-patient subset of the 20,000-patient
    target pool, redrawn in every resplit.
  * In each resplit and for each severity a fresh density-ratio estimator is fitted on
    5,000 unlabelled source and 5,000 unlabelled target covariates drawn from the
    unlabelled files (disjoint from calibration and test data).
  * Weightings: none (plain split conformal), oracle (exact density ratio), lr and gbc
    (estimated). Rules: interval, crc, ltt, always (surrogate always answers).
  * All bases at n_cal = 2000; the calibration-size sweep uses gbm_abs, gbm_norm, cqr.

Outputs in results/<sim>/: raw_main.csv.gz, raw_density_ratio.csv, raw_baselines.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .conformal import (Base, conformal_quantile, coverage_and_width, intervals, kish_ess,
                        make_base, scores, weighted_conformal_quantile)
from .decision import (crc_threshold, decide, decision_metrics, ltt_threshold, margins,
                       rejection_sample, true_class)
from .density_ratio import ESTIMATORS, fit_density_ratio, quality
from .models import ALPHAS, SURROGATES, Transform
from .population import log_density_ratio

ROOT = Path(__file__).resolve().parents[1]
N_CALS = (500, 1000, 2000, 5000)
N_CAL_MAIN = 2000
N_TEST_SOURCE = 5000
N_UNLABELED_FIT = 5000
DELTA = 0.1                      # LTT confidence level
WINDOW = C.TROUGH_WINDOW_MG_L
WINDOW_WIDE = C.TROUGH_WINDOW_WIDE_MG_L
SWEEP_BASES = ("gbm_abs", "gbm_norm", "cqr")
WEIGHTINGS = ("none", "oracle") + ESTIMATORS
SEED = C.MASTER_SEED + 2


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def base_names():
    return [f"{m}_{k}" for m in SURROGATES for k in ("abs", "norm")] + ["cqr"]


def get_base(p, name: str, alpha: float) -> Base:
    if name == "cqr":
        return make_base(q_lo=p[f"cqr_lo_{alpha}"], q_hi=p[f"cqr_hi_{alpha}"])
    m, kind = name.split("_")
    return make_base(mu=p[f"mu_{m}"], sigma=p[f"sigma_{m}"] if kind == "norm" else None)


class Pool:
    """Predictions, features and derived quantities for one labelled data set."""

    def __init__(self, sim, name, tf):
        ddir, adir = ROOT / "data" / sim, ROOT / "artifacts" / sim
        self.df = pd.read_csv(ddir / f"{name}.csv.gz")
        self.p = dict(np.load(adir / f"preds_{name}.npz"))
        self.y = self.p["y"]
        self.x = tf(self.df)
        tfile = adir / f"sim_times_{name}.npy"
        self.sim_time = np.load(tfile) if tfile.exists() else np.full(len(self.y), np.nan)
        self._cache = {}

    def derived(self, base_name, alpha, window):
        """(scores, margins, candidate classes, error flags) for all rows."""
        key = (base_name, alpha if base_name == "cqr" else None, window)
        if key not in self._cache:
            b = get_base(self.p, base_name, alpha)
            m, c = margins(b, window)
            self._cache[key] = (b, scores(b, self.y), m, c, c != true_class(self.y, window))
        return self._cache[key]


def load_all(sim):
    adir = ROOT / "artifacts" / sim
    z = np.load(adir / "transform.npz")
    tf = Transform()
    tf.mean, tf.sd = z["mean"], z["sd"]
    pools = {0.0: Pool(sim, "caltest_source", tf)}
    for s in C.SEVERITIES:
        if s > 0:
            pools[s] = Pool(sim, f"test_shift_{s:.2f}", tf)
    ddir = ROOT / "data" / sim
    unl = {s: tf(pd.read_csv(ddir / f"unlabeled_shift_{s:.2f}.csv.gz")) for s in C.SEVERITIES}
    aux = dict(np.load(adir / "preds_aux.npz"))
    return tf, pools, unl, aux


def ltt_grid(aux, base_name, alpha, window):
    """Data-independent (w.r.t. calibration) threshold grid: quantiles of the positive
    margins on the aux split of the training data, from the 70 % quantile down to 0."""
    m, _ = margins(get_base(aux, base_name, alpha), window)
    pos = m[m > 0]
    if len(pos) == 0:      # base band wider than the window everywhere: nothing can be answered
        return np.array([0.0])
    return np.unique(np.concatenate([[0.0], np.quantile(pos, np.linspace(0.0, 0.7, 40))]))


def oracle_w_max(severity):
    """Exact upper bound of the density ratio (attained at the largest age and SeCr)."""
    corner = pd.DataFrame({"age": [C.AGE_MAX], "secr": [C.SECR_MAX]})
    return float(np.exp(log_density_ratio(corner, severity)[0]))


# --------------------------------------------------------------------------------------
# One resplit
# --------------------------------------------------------------------------------------
def run_resplit(rep, sim, shared):
    tf, pools, unl, aux, grids = shared
    rng = np.random.default_rng([SEED, rep])
    src = pools[0.0]
    perm = rng.permutation(len(src.y))
    test_src = perm[max(N_CALS):max(N_CALS) + N_TEST_SOURCE]   # disjoint from every cal set
    test_sets = {s: (test_src if s == 0 else
                     rng.choice(len(pools[s].y), N_TEST_SOURCE, replace=False))
                 for s in C.SEVERITIES}
    rows, dr_rows = [], []

    # ---- density ratios for this resplit ----------------------------------------------
    n_half = len(unl[0.0]) // 2
    s_idx = rng.permutation(n_half)
    xs_fit, xs_hold = unl[0.0][s_idx[:N_UNLABELED_FIT]], unl[0.0][s_idx[N_UNLABELED_FIT:2 * N_UNLABELED_FIT]]
    logw = {}                                   # (severity, weighting) -> (source pool, test)
    for s in C.SEVERITIES:
        test_idx = test_sets[s]
        true_src = log_density_ratio(src.df, s)
        true_test = log_density_ratio(pools[s].df.iloc[test_idx], s)
        logw[(s, "oracle")] = (true_src, true_test)
        # target-side unlabelled sample (for s = 0 the second half of the source file)
        pool_t = unl[0.0][n_half:] if s == 0 else unl[s]
        t_idx = rng.permutation(len(pool_t))
        xt_fit, xt_hold = pool_t[t_idx[:N_UNLABELED_FIT]], pool_t[t_idx[N_UNLABELED_FIT:2 * N_UNLABELED_FIT]]
        for kind in ESTIMATORS:
            f = fit_density_ratio(xs_fit, xt_fit, kind, seed=rep)
            lw_src = f(src.x)
            logw[(s, kind)] = (lw_src, f(pools[s].x[test_idx]))
            q = quality(lw_src, true_src, f(xs_hold), f(xt_hold))
            q.update(rep=rep, severity=s, estimator=kind)
            dr_rows.append(q)

    # ---- conformal calibration and evaluation -----------------------------------------
    for n_cal in N_CALS:
        cal = perm[:n_cal]
        bases = base_names() if n_cal == N_CAL_MAIN else SWEEP_BASES
        for s in C.SEVERITIES:
            tp = pools[s]
            test_idx = test_sets[s]
            y_test = tp.y[test_idx]
            t_test = tp.sim_time[test_idx]
            t_total = t_test.sum()
            for bname in bases:
                windows = [WINDOW]
                if n_cal == N_CAL_MAIN and bname == "gbm_abs":
                    windows.append(WINDOW_WIDE)
                for window in windows:
                    for alpha in ALPHAS:
                        _, sc_all, m_all, _, e_all = src.derived(bname, alpha, window)
                        b_t, _, m_t_all, c_t_all, _ = tp.derived(bname, alpha, window)
                        sc, m_c, e_c = sc_all[cal], m_all[cal], e_all[cal]
                        b_test, m_t, c_t = b_t[test_idx], m_t_all[test_idx], c_t_all[test_idx]

                        def emit(weighting, rule, thr, extra=None, cov=None):
                            ans = decide(m_t, thr)
                            r = dict(rep=rep, n_cal=n_cal, severity=s, base=bname, alpha=alpha,
                                     window=f"{window[0]:g}-{window[1]:g}", weighting=weighting,
                                     rule=rule)
                            r.update(decision_metrics(ans, c_t, y_test, window))
                            r["sim_time_frac_deferred"] = float(t_test[~ans].sum() / t_total)
                            thr_arr = np.atleast_1d(thr)
                            r["thr_median"] = float(np.median(thr_arr))
                            if cov is not None:
                                r.update(cov)
                            if extra:
                                r.update(extra)
                            rows.append(r)

                        if window == WINDOW and bname.endswith("_abs"):
                            emit("none", "always", -np.inf)

                        for wname in WEIGHTINGS:
                            if wname == "none":
                                w_c = w_t = None
                                q = conformal_quantile(sc, alpha)
                                ess = float(n_cal)
                            else:
                                lw_src, lw_test = logw[(s, wname)]
                                w_c, w_t = np.exp(lw_src[cal]), np.exp(lw_test)
                                q = weighted_conformal_quantile(sc, w_c, w_t, alpha)
                                ess = kish_ess(w_c)
                            lo, hi = intervals(b_test, q)
                            emit(wname, "interval", q, {"ess_cal": ess},
                                 coverage_and_width(lo, hi, y_test))
                            emit(wname, "crc", crc_threshold(m_c, e_c, alpha, w_c, w_t),
                                 {"ess_cal": ess})

                            # Learn-then-Test for the selective risk (not for gbc)
                            if wname == "gbc":
                                continue
                            grid = grids[(bname, alpha if bname == "cqr" else None, window)]
                            if wname == "none":
                                emit("none", "ltt", ltt_threshold(m_c, e_c, alpha, DELTA, grid),
                                     {"n_ltt": n_cal})
                            else:
                                variants = [("ltt_rs_samplemax", None)]
                                if wname == "oracle":
                                    variants.append(("ltt_rs_exactbound", oracle_w_max(s)))
                                for rule, w_max in variants:
                                    keep = rejection_sample(w_c, rng, w_max)
                                    thr = ltt_threshold(m_c[keep], e_c[keep], alpha, DELTA, grid)
                                    emit(wname, rule, thr, {"n_ltt": int(keep.sum())})
    return rows, dr_rows


# --------------------------------------------------------------------------------------
# Baselines without guarantees (no calibration set involved)
# --------------------------------------------------------------------------------------
def run_baselines(pools):
    rows = []
    for s, tp in pools.items():
        for alpha in ALPHAS:
            for b in ("ens", "mcd", "gp", "cqr"):
                lo, hi = tp.p[f"{b}_lo_{alpha}"], tp.p[f"{b}_hi_{alpha}"]
                base = make_base(q_lo=lo, q_hi=hi)
                m, c = margins(base, WINDOW)
                r = dict(severity=s, alpha=alpha, method={"cqr": "qr_alone"}.get(b, b), n=len(tp.y))
                r.update(coverage_and_width(lo, hi, tp.y))
                r.update(decision_metrics(decide(m, 0.0), c, tp.y, WINDOW))
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="slow")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    rdir = ROOT / "results" / args.sim
    rdir.mkdir(parents=True, exist_ok=True)

    tf, pools, unl, aux = load_all(args.sim)
    grids = {}
    for bname in base_names():
        for window in (WINDOW, WINDOW_WIDE):
            for alpha in (ALPHAS if bname == "cqr" else (None,)):
                grids[(bname, alpha, window)] = ltt_grid(aux, bname, alpha or ALPHAS[0], window)
    shared = (tf, pools, unl, aux, grids)

    out = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_resplit)(rep, args.sim, shared) for rep in range(args.reps))
    main_df = pd.DataFrame([r for rows, _ in out for r in rows])
    dr_df = pd.DataFrame([r for _, rows in out for r in rows])
    main_df.to_csv(rdir / "raw_main.csv.gz", index=False, float_format="%.6g")
    dr_df.to_csv(rdir / "raw_density_ratio.csv", index=False, float_format="%.6g")
    run_baselines(pools).to_csv(rdir / "raw_baselines.csv", index=False, float_format="%.6g")
    print("rows:", len(main_df), len(dr_df))


if __name__ == "__main__":
    main()
