"""Regenerate everything from scratch: data, models, experiments, figures, tables.

    python run_all.py            full run (slow ODE simulator, 100 resplits)
    python run_all.py --quick    smoke run (fast simulator, 5 resplits, small data)

Equivalent to `make all`. Steps can be run individually, see the Makefile.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time


def run(*args):
    cmd = [sys.executable, "-W", "ignore", *args]
    print("\n>>>", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"    done in {time.perf_counter() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    sim = "fast" if args.quick else "slow"
    if not args.skip_tests:
        run("-m", "pytest", "-q", "tests")
    run("-m", "src.data", *(["--fast"] if args.quick else []))
    run("-m", "src.models", "--sim", sim)
    run("-m", "src.timing", "--sim", sim)
    run("-m", "src.experiments", "--sim", sim, "--reps", "5" if args.quick else "100")
    run("-m", "src.oracle_check", "--sim", sim, "--reps", "100" if args.quick else "1500")
    run("-m", "src.analysis", "--sim", sim)
    # additional experiments: equal-error frontier, target calibration, pooling, more
    # accurate surrogates, risk-bound check; then fresh-data replicates
    run("-m", "src.revision", "--sim", sim, "--reps", "5" if args.quick else "100")
    run("-m", "src.replicates", "--sim", sim, "--k", "2" if args.quick else "5",
        "--reps", "3" if args.quick else "20")
    run("-m", "src.revision_analysis", "--sim", sim)


if __name__ == "__main__":
    main()
