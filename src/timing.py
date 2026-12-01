"""Measure the wall-clock time of the slow simulator for every test patient.

Run:  python -m src.timing [--sim slow]

Each patient of the source cal/test pool and of the shifted test pools is simulated
again, single-threaded, and the time of that call is stored. The experiments use these
per-patient times to compute the measured simulator time of the deferred queries, so
the wall-clock results of RQ4 are sums of real timings rather than (fraction deferred)
x (mean time). The recomputed outputs are also checked against the stored labels.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .simulators import Regimen, simulate_fast, simulate_slow

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="slow")
    args = ap.parse_args()
    ddir, adir = ROOT / "data" / args.sim, ROOT / "artifacts" / args.sim
    adir.mkdir(parents=True, exist_ok=True)
    names = ["caltest_source"] + [f"test_shift_{s:.2f}" for s in C.SEVERITIES if s > 0]
    for name in names:
        df = pd.read_csv(ddir / f"{name}.csv.gz")
        arr = df[["cl", "v1", "v2", "q", "load_mg", "maint_mg", "interval_h"]].to_numpy()
        times, y = np.empty(len(arr)), np.empty(len(arr))
        for i, r in enumerate(arr):
            reg = Regimen(float(r[4]), float(r[5]), float(r[6]))
            t0 = time.perf_counter()
            out = simulate_slow(r[0], r[1], r[2], r[3], reg) if args.sim == "slow" \
                else simulate_fast(r[0], r[1], r[2], reg)
            times[i] = time.perf_counter() - t0
            y[i] = out[0]
        assert np.allclose(y, df["trough"].to_numpy(), rtol=1e-8), "labels not reproducible"
        np.save(adir / f"sim_times_{name}.npy", times)
        print(f"{name}: mean {times.mean() * 1e3:.3f} ms, total {times.sum():.1f} s", flush=True)


if __name__ == "__main__":
    main()
