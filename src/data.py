"""Generate all data sets (Phase 2).

Run:  python -m src.data            (slow ODE simulator, used for the paper)
      python -m src.data --fast     (closed-form development simulator, small/fast)

Outputs (in data/<sim>/):
  train.csv.gz                source population, for surrogate training/model selection
  caltest_source.csv.gz       source population, re-split into calibration / unshifted
                              test in the experiments; never used for training
  test_shift_<s>.csv.gz       target population at severity s > 0, labelled, test only
  unlabeled_shift_<s>.csv.gz  covariates only (no simulator call), for density-ratio
                              estimation; s = 0 file is the source-side sample
and results/<sim>/simulator_timing.json, results/<sim>/population_summary.csv.

Each file is generated from its own independent random stream, so no patient appears in
two files.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .population import FEATURES, log_density_ratio, sample_patients
from .simulators import Regimen, simulate_fast, simulate_slow

ROOT = Path(__file__).resolve().parents[1]


def _regimen(row) -> Regimen:
    return Regimen(load_mg=float(row[0]), maint_mg=float(row[1]), interval_h=float(row[2]))


def _simulate_chunk(arr: np.ndarray, sim: str) -> np.ndarray:
    """arr columns: cl, v1, v2, q, load_mg, maint_mg, interval_h -> (trough, auc24)."""
    out = np.empty((len(arr), 2))
    for i, r in enumerate(arr):
        reg = _regimen(r[4:7])
        out[i] = simulate_slow(r[0], r[1], r[2], r[3], reg) if sim == "slow" \
            else simulate_fast(r[0], r[1], r[2], reg)
    return out


def label(df: pd.DataFrame, sim: str, n_jobs: int = -1) -> pd.DataFrame:
    """Append simulator outputs to a patient table."""
    arr = df[["cl", "v1", "v2", "q", "load_mg", "maint_mg", "interval_h"]].to_numpy()
    chunks = np.array_split(arr, max(1, len(arr) // 250))
    res = Parallel(n_jobs=n_jobs)(delayed(_simulate_chunk)(c, sim) for c in chunks)
    y = np.vstack(res)
    out = df.copy()
    out["trough"] = y[:, 0]
    out["auc24"] = y[:, 1]
    return out


def time_simulator(sim: str, n: int, rng: np.random.Generator) -> dict:
    """Single-thread wall-clock time per simulator call, on source-population patients."""
    df = sample_patients(n, 0.0, rng)
    arr = df[["cl", "v1", "v2", "q", "load_mg", "maint_mg", "interval_h"]].to_numpy()
    _simulate_chunk(arr[:5], sim)  # warm-up
    times = np.empty(n)
    for i, r in enumerate(arr):
        t0 = time.perf_counter()
        _simulate_chunk(r[None, :], sim)
        times[i] = time.perf_counter() - t0
    return {"simulator": sim, "n_calls": n,
            "mean_s": float(times.mean()), "median_s": float(np.median(times)),
            "sd_s": float(times.std(ddof=1)),
            "p05_s": float(np.quantile(times, 0.05)), "p95_s": float(np.quantile(times, 0.95))}


def summarize(name, df, severity) -> dict:
    lo, hi = C.TROUGH_WINDOW_MG_L
    row = {"file": name, "severity": severity, "n": len(df)}
    for col in ["age", "weight", "secr", "clcr", "cl"]:
        row[f"{col}_median"] = float(df[col].median())
    row["clcr_lt60_frac"] = float((df["clcr"] < 60).mean())
    row["clcr_lt30_frac"] = float((df["clcr"] < 30).mean())
    if "trough" in df:
        row["trough_median"] = float(df["trough"].median())
        row["trough_p05"] = float(df["trough"].quantile(0.05))
        row["trough_p95"] = float(df["trough"].quantile(0.95))
        row["frac_in_window"] = float(((df["trough"] >= lo) & (df["trough"] <= hi)).mean())
        row["frac_below"] = float((df["trough"] < lo).mean())
        row["frac_above"] = float((df["trough"] > hi).mean())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="use the closed-form simulator")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply all sample sizes")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    sim = "fast" if args.fast else "slow"
    ddir, rdir = ROOT / "data" / sim, ROOT / "results" / sim
    ddir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)

    # one independent stream per file
    names = (["timing", "train", "caltest_source"]
             + [f"test_shift_{s:.2f}" for s in C.SEVERITIES if s > 0]
             + [f"unlabeled_shift_{s:.2f}" for s in C.SEVERITIES])
    streams = dict(zip(names, np.random.SeedSequence(C.MASTER_SEED).spawn(len(names))))
    rng = {k: np.random.default_rng(v) for k, v in streams.items()}
    size = lambda n: max(50, int(round(n * args.scale)))

    timing = time_simulator(sim, 300, rng["timing"])
    summary = []
    t_start = time.perf_counter()
    n_calls = 0

    jobs = [("train", 0.0, size(C.N_TRAIN)), ("caltest_source", 0.0, size(C.N_CALTEST_SOURCE))]
    jobs += [(f"test_shift_{s:.2f}", s, size(C.N_TEST_SHIFTED)) for s in C.SEVERITIES if s > 0]
    for name, s, n in jobs:
        df = label(sample_patients(n, s, rng[name]), sim, args.n_jobs)
        df["severity"] = s
        df["log_w_oracle"] = log_density_ratio(df, s)  # 0 for source files
        df.to_csv(ddir / f"{name}.csv.gz", index=False, float_format="%.10g")
        summary.append(summarize(name, df, s))
        n_calls += n
        print(f"{name}: n={n}", flush=True)
    timing["parallel_wall_s_all_labels"] = time.perf_counter() - t_start
    timing["n_labelled_total"] = n_calls

    for s in C.SEVERITIES:
        name = f"unlabeled_shift_{s:.2f}"
        df = sample_patients(size(C.N_UNLABELED), s, rng[name])[FEATURES]
        df["severity"] = s
        df.to_csv(ddir / f"{name}.csv.gz", index=False, float_format="%.10g")
        summary.append(summarize(name, df, s))

    # Kish effective sample size of the oracle weights on the source cal/test pool
    src = pd.read_csv(ddir / "caltest_source.csv.gz")
    for row in summary:
        w = np.exp(log_density_ratio(src, row["severity"]))
        row["oracle_ess_frac_on_source"] = float(w.sum() ** 2 / (len(w) * (w ** 2).sum()))
        row["oracle_w_mean_on_source"] = float(w.mean())   # should be close to 1
        row["oracle_w_max_on_source"] = float(w.max())

    pd.DataFrame(summary).to_csv(rdir / "population_summary.csv", index=False,
                                 float_format="%.5g")
    (rdir / "simulator_timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
