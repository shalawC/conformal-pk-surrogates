"""Additional experiments that extend the main study (src/experiments.py).

Run:  python -m src.revision [--sim slow] [--reps 100] [--n-jobs -1]

Each experiment answers one question about the main results. All use the same resplits, test sets and
density-ratio fits as src/experiments.py (same seeds), the same trained surrogates and
the same leakage rules (calibration data never used for model fitting; test sets only
evaluated).

R1  Matched-error frontier. The interval rule and the CRC rule threshold the same margin,
    so comparing them at different realised error rates is not meaningful. For a fine grid
    of alpha, both rules are run and (wrong-decision rate, fraction deferred) recorded, so
    that deferral can be compared at equal error.
R2  Calibration on the target population. Instead of re-weighting n source patients, draw
    n_t labelled TARGET patients (n_t simulator calls) and apply the unweighted rules,
    which then have exact guarantees (Theorems 1 and 4(i), Proposition 3(i)). This is the
    natural baseline for any shift-correction method.
R3  Better surrogates. The deep ensemble and the Gaussian process are more accurate than
    the three surrogates of the main study; here they are used AS surrogates (point
    prediction + difficulty estimate from their own predictive sd) inside the same
    conformal pipeline.
R4  The bound of Theorem 5 and its realised gap. For the weighted CRC rule the exact
    transfer error E_P[L(X)(w(X) - w~(X))] (w~ = normalised estimated ratio) is computed
    on the source pool, where every quantity is known, and compared with Delta_w.

R6  Pooled calibration. The n source patients and n_t target patients of R2 are pooled
    and re-weighted towards the target with the mixture ratio, which is bounded by
    (n + n_t)/n_t; with oracle weights, rejection sampling with that exact bound is
    combined with Learn then Test.

Outputs in results/<sim>/: raw_rev_frontier.csv.gz, raw_rev_target.csv.gz,
raw_rev_surrogates.csv.gz, raw_rev_bound.csv, raw_rev_mixture.csv.gz.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from . import config as C
from .conformal import (conformal_quantile, coverage_and_width, intervals, kish_ess,
                        make_base, scores, weighted_conformal_quantile)
from .decision import (crc_threshold, decide, decision_metrics, ltt_threshold, margins, rejection_sample,
                       true_class)
from .density_ratio import fit_density_ratio
from .experiments import (DELTA, N_CALS, N_CAL_MAIN, N_TEST_SOURCE, N_UNLABELED_FIT, SEED,
                          WINDOW, get_base, load_all, ltt_grid, oracle_w_max)
from .models import ALPHAS
from .population import log_density_ratio

ROOT = Path(__file__).resolve().parents[1]
ALPHA_GRID = (0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075,
              0.1, 0.15, 0.2, 0.3)
N_TARGET = (50, 100, 200, 500, 1000, 2000)
EXTRA_BASES = ("ens_abs", "ens_norm", "gp_abs", "gp_norm")
BOUND_ALPHAS = (0.01, 0.05, 0.1)
N_MIX = (100, 200, 500)


# --------------------------------------------------------------------------------------
# Extra surrogate bases from the saved baseline predictions
# --------------------------------------------------------------------------------------
def baseline_mu_sigma(p, name):
    """Point prediction and difficulty estimate of a baseline (ens, gp, mcd) on the
    original scale, recovered from its saved nominal intervals exp(m +- z sd)."""
    a = ALPHAS[0]
    z = norm.ppf(1 - a / 2)
    lo, hi = np.log(p[f"{name}_lo_{a}"]), np.log(p[f"{name}_hi_{a}"])
    m, sd = (lo + hi) / 2, (hi - lo) / (2 * z)
    mu = np.exp(m)
    return mu, np.maximum(mu * sd, 1e-6)


def get_base_ext(p, name, alpha):
    if name in EXTRA_BASES:
        b, kind = name.split("_")
        mu, sigma = baseline_mu_sigma(p, b)
        return make_base(mu=mu, sigma=sigma if kind == "norm" else None)
    return get_base(p, name, alpha)


def derived(pool, bname, window):
    key = ("rev", bname, window)
    if key not in pool._cache:
        b = get_base_ext(pool.p, bname, ALPHAS[0])
        m, c = margins(b, window)
        pool._cache[key] = (b, scores(b, pool.y), m, c, c != true_class(pool.y, window))
    return pool._cache[key]


# --------------------------------------------------------------------------------------
# One resplit (same random stream as experiments.run_resplit, LR weights only)
# --------------------------------------------------------------------------------------
def run_resplit(rep, shared):
    tf, pools, unl, aux, grids, ess_match = shared
    rng = np.random.default_rng([SEED, rep])
    src = pools[0.0]
    perm = rng.permutation(len(src.y))
    test_src = perm[max(N_CALS):max(N_CALS) + N_TEST_SOURCE]
    test_sets = {s: (test_src if s == 0 else rng.choice(len(pools[s].y), N_TEST_SOURCE, replace=False))
                 for s in C.SEVERITIES}
    n_half = len(unl[0.0]) // 2
    s_idx = rng.permutation(n_half)
    xs_fit = unl[0.0][s_idx[:N_UNLABELED_FIT]]
    logw, fits = {}, {}
    for s in C.SEVERITIES:
        test_idx = test_sets[s]
        logw[(s, "oracle")] = (log_density_ratio(src.df, s), log_density_ratio(pools[s].df.iloc[test_idx], s))
        pool_t = unl[0.0][n_half:] if s == 0 else unl[s]
        t_idx = rng.permutation(len(pool_t))
        xt_fit = pool_t[t_idx[:N_UNLABELED_FIT]]
        f = fit_density_ratio(xs_fit, xt_fit, "lr", seed=rep)
        fits[s] = f
        logw[(s, "lr")] = (f(src.x), f(pools[s].x[test_idx]))
    cal = perm[:N_CAL_MAIN]
    rng_t = np.random.default_rng([SEED, rep, 7])        # target-calibration draws
    rng_rs = np.random.default_rng([SEED, rep, 11])      # rejection sampling in R6

    fr, tg, su, bd, mx = [], [], [], [], []
    for s in C.SEVERITIES:
        tp = pools[s]
        test_idx = test_sets[s]
        y_test = tp.y[test_idx]

        # ---- R1 frontier, gbm_abs --------------------------------------------------------
        _, sc_all, m_all, _, e_all = src.derived("gbm_abs", ALPHAS[0], WINDOW)
        b_t, _, m_t_all, c_t_all, _ = tp.derived("gbm_abs", ALPHAS[0], WINDOW)
        sc, m_c, e_c = sc_all[cal], m_all[cal], e_all[cal]
        m_t, c_t = m_t_all[test_idx], c_t_all[test_idx]
        for wname in ("none", "oracle", "lr"):
            if wname == "none":
                w_c = w_t = None
            else:
                lw_s, lw_t = logw[(s, wname)]
                w_c, w_t = np.exp(lw_s[cal]), np.exp(lw_t)
            for alpha in ALPHA_GRID:
                q = conformal_quantile(sc, alpha) if wname == "none" else weighted_conformal_quantile(sc, w_c, w_t, alpha)
                lam = crc_threshold(m_c, e_c, alpha, w_c, w_t)
                for rule, thr in (("interval", q), ("crc", lam)):
                    r = dict(rep=rep, severity=s, weighting=wname, alpha=alpha, rule=rule)
                    r.update(decision_metrics(decide(m_t, thr), c_t, y_test, WINDOW))
                    fr.append(r)
        r = dict(rep=rep, severity=s, weighting="none", alpha=np.nan, rule="always")
        r.update(decision_metrics(decide(m_t, -np.inf), c_t, y_test, WINDOW))
        fr.append(r)

        # ---- R2 calibration on the target population ----------------------------------
        if s > 0:
            others = np.setdiff1d(np.arange(len(tp.y)), test_idx)
            draw = rng_t.permutation(others)
            ess_oracle = ess_match[s]
            for n_t in N_TARGET + (ess_oracle,):
                tcal = draw[:n_t]
                for bname in ("gbm_abs", "gbm_norm"):
                    b_all, sct_all, mt_all, ct_all, et_all = tp.derived(bname, ALPHAS[0], WINDOW)
                    sc_c, m_cc, e_cc = sct_all[tcal], mt_all[tcal], et_all[tcal]
                    b_te, m_te, c_te = b_all[test_idx], mt_all[test_idx], ct_all[test_idx]
                    for alpha in ALPHAS:
                        q = conformal_quantile(sc_c, alpha)
                        lo, hi = intervals(b_te, q)
                        rules = [("interval", q), ("crc", crc_threshold(m_cc, e_cc, alpha)),
                                 ("ltt", ltt_threshold(m_cc, e_cc, alpha, DELTA, grids[(bname, None, WINDOW)]))]
                        for rule, thr in rules:
                            r = dict(rep=rep, severity=s, n_target=n_t, ess_matched=(n_t == ess_oracle),
                                     base=bname, alpha=alpha, rule=rule)
                            r.update(decision_metrics(decide(m_te, thr), c_te, y_test, WINDOW))
                            if rule == "interval":
                                r.update(coverage_and_width(lo, hi, y_test))
                            tg.append(r)

            # ---- R6 pooled calibration: n source + n_t target patients ---------------------
            # Mixture ratio w_M = dQ / d((n P + n_t Q)/(n + n_t)) = (n + n_t)/(n/w + n_t),
            # bounded by (n + n_t)/n_t. The counts are fixed (a stratified sample), so the
            # weighted guarantees hold only approximately; exact validity would need the
            # source/target label of each calibration slot to be drawn at random.
            _, sc_src, m_src, _, e_src = src.derived("gbm_abs", ALPHAS[0], WINDOW)
            b_tt, sc_tt, m_tt, c_tt, e_tt = tp.derived("gbm_abs", ALPHAS[0], WINDOW)
            w_src = {"oracle": np.exp(logw[(s, "oracle")][0]), "lr": np.exp(logw[(s, "lr")][0])}
            w_tst = {"oracle": np.exp(logw[(s, "oracle")][1]), "lr": np.exp(logw[(s, "lr")][1])}
            for n_t in N_MIX:
                tcal = draw[:n_t]
                w_tc = {"oracle": np.exp(log_density_ratio(tp.df.iloc[tcal], s)),
                        "lr": np.exp(fits[s](tp.x[tcal]))}
                sc_m = np.concatenate([sc_src[cal], sc_tt[tcal]])
                m_m = np.concatenate([m_src[cal], m_tt[tcal]])
                e_m = np.concatenate([e_src[cal], e_tt[tcal]])
                mix = lambda w: (N_CAL_MAIN + n_t) / (N_CAL_MAIN / w + n_t)  # noqa: E731
                for wname in ("oracle", "lr"):
                    w_c = mix(np.concatenate([w_src[wname][cal], w_tc[wname]]))
                    w_t = mix(w_tst[wname])
                    base = dict(rep=rep, severity=s, n_target=n_t, weighting=wname, ess=kish_ess(w_c))
                    for alpha in (0.01, 0.1):
                        q = weighted_conformal_quantile(sc_m, w_c, w_t, alpha)
                        lo, hi = intervals(b_tt[test_idx], q)
                        r = dict(base, alpha=alpha, rule="interval")
                        r.update(coverage_and_width(lo, hi, y_test))
                        r.update(decision_metrics(decide(m_tt[test_idx], q), c_tt[test_idx], y_test, WINDOW))
                        mx.append(r)
                        r = dict(base, alpha=alpha, rule="crc")
                        r.update(decision_metrics(decide(m_tt[test_idx], crc_threshold(m_m, e_m, alpha, w_c, w_t)),
                                                  c_tt[test_idx], y_test, WINDOW))
                        mx.append(r)
                        if wname == "oracle":       # rejection sampling needs the exact bound
                            w_max = (N_CAL_MAIN + n_t) / (N_CAL_MAIN / oracle_w_max(s) + n_t)
                            keep = rejection_sample(w_c, rng_rs, w_max)
                            thr = ltt_threshold(m_m[keep], e_m[keep], alpha, DELTA, grids[("gbm_abs", None, WINDOW)])
                            r = dict(base, alpha=alpha, rule="ltt_rs_exactbound", n_keep=int(keep.sum()))
                            r.update(decision_metrics(decide(m_tt[test_idx], thr), c_tt[test_idx], y_test, WINDOW))
                            mx.append(r)

        # ---- R3 ensemble and GP as surrogates ---------------------------------------------
        for bname in EXTRA_BASES:
            _, sc_all, m_all, _, e_all = derived(src, bname, WINDOW)
            b_t, _, m_t_all, c_t_all, _ = derived(tp, bname, WINDOW)
            sc, m_c, e_c = sc_all[cal], m_all[cal], e_all[cal]
            b_test, m_t, c_t = b_t[test_idx], m_t_all[test_idx], c_t_all[test_idx]
            for wname in ("none", "oracle", "lr"):
                if wname == "none":
                    w_c = w_t = None
                else:
                    lw_s, lw_t = logw[(s, wname)]
                    w_c, w_t = np.exp(lw_s[cal]), np.exp(lw_t)
                for alpha in ALPHAS:
                    q = conformal_quantile(sc, alpha) if wname == "none" else weighted_conformal_quantile(sc, w_c, w_t, alpha)
                    lo, hi = intervals(b_test, q)
                    for rule, thr in (("interval", q), ("crc", crc_threshold(m_c, e_c, alpha, w_c, w_t))):
                        r = dict(rep=rep, severity=s, base=bname, weighting=wname, alpha=alpha, rule=rule)
                        r.update(decision_metrics(decide(m_t, thr), c_t, y_test, WINDOW))
                        if rule == "interval":
                            r.update(coverage_and_width(lo, hi, y_test))
                        su.append(r)
            r = dict(rep=rep, severity=s, base=bname, weighting="none", alpha=np.nan, rule="always")
            r.update(decision_metrics(decide(m_t, -np.inf), c_t, y_test, WINDOW))
            su.append(r)

        # ---- R4 realised transfer error of the weighted CRC rule ---------------------------
        # E_P[L(X)(w - w~)(X)] on the source pool: L(x) = 1{m(x) > lambda_hat(x)} 1{wrong}
        if s > 0:
            lw_true, _ = logw[(s, "oracle")]
            lw_hat, _ = logw[(s, "lr")]
            w_true = np.exp(lw_true)
            w_tilde = np.exp(lw_hat)
            w_tilde = w_tilde / w_tilde.mean()
            _, sc_all, m_all, _, e_all = src.derived("gbm_abs", ALPHAS[0], WINDOW)
            pool_idx = np.setdiff1d(np.arange(len(src.y)), cal)       # source pool minus calibration
            w_c_hat = np.exp(lw_hat[cal])
            for alpha in BOUND_ALPHAS:
                lam = crc_threshold(m_all[cal], e_all[cal], alpha, w_c_hat, np.exp(lw_hat[pool_idx]))
                L = decide(m_all[pool_idx], lam) & e_all[pool_idx]
                gap = float(np.mean(L * (w_true[pool_idx] - w_tilde[pool_idx])))
                risk_q_est = float(np.mean(L * w_true[pool_idx]))      # E_Q[L] via exact weights
                risk_qt_est = float(np.mean(L * w_tilde[pool_idx]))    # E_Q~[L]
                delta_w = float(0.5 * np.mean(np.abs(w_tilde - w_true)))
                # oscillation of the conditional risk is not identifiable; report the share
                # of the pool with L = 1 as the crude upper bound on it
                bd.append(dict(rep=rep, severity=s, alpha=alpha, gap=gap, delta_w=delta_w,
                               risk_Q=risk_q_est, risk_Qtilde=risk_qt_est,
                               frac_L=float(L.mean())))
    return fr, tg, su, bd, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="slow")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    rdir = ROOT / "results" / args.sim
    tf, pools, unl, aux = load_all(args.sim)
    grids = {(b, None, WINDOW): ltt_grid(aux, b, ALPHAS[0], WINDOW) for b in ("gbm_abs", "gbm_norm")}
    # ESS-matched target size: the mean Kish ESS of the LR-weighted calibration sets of the
    # main study (n = 2000, GBM, absolute residuals), i.e. the value reported in its Table 2.
    # (The ESS fraction computed on the whole 20,000-patient pool is smaller at strong shift,
    # because the weights are heavy-tailed and a calibration set rarely contains the largest.)
    raw = pd.read_csv(rdir / "raw_main.csv.gz", usecols=["n_cal", "severity", "base", "alpha", "window",
                                                         "weighting", "rule", "ess_cal"])
    raw = raw[(raw.n_cal == N_CAL_MAIN) & (raw.base == "gbm_abs") & (raw.alpha == 0.1) & (raw.window == "10-15")
              & (raw.weighting == "lr") & (raw.rule == "interval")]
    ess_match = {s: int(round(raw[raw.severity == s]["ess_cal"].mean())) for s in C.SEVERITIES if s > 0}
    print("ESS-matched target sizes:", ess_match)
    shared = (tf, pools, unl, aux, grids, ess_match)
    out = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(run_resplit)(rep, shared) for rep in range(args.reps))
    names = ("raw_rev_frontier.csv.gz", "raw_rev_target.csv.gz", "raw_rev_surrogates.csv.gz", "raw_rev_bound.csv",
             "raw_rev_mixture.csv.gz")
    for k, name in enumerate(names):
        df = pd.DataFrame([r for o in out for r in o[k]])
        df.to_csv(rdir / name, index=False, float_format="%.6g")
        print(name, len(df))


if __name__ == "__main__":
    main()
