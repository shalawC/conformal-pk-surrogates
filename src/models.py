"""Surrogates, difficulty models, quantile regressors and uncertainty baselines (Phase 3).

Run:  python -m src.models [--sim slow]

Everything here is fitted on the TRAINING file only. The training file is split once
(fixed seed) into
    fit  (70 %)  surrogates, quantile regressors, baselines
    aux  (30 %)  difficulty models sigma(x) for normalised scores (fitted on honest
                 out-of-sample residuals), and the threshold grid for Learn-then-Test.
No hyper-parameter search is performed: all settings below were fixed in advance, so
there is no model selection that could leak calibration or test data.

Outputs: artifacts/<sim>/preds_<dataset>.npz with, for every row of the data set,
    mu_<m>, sigma_<m>               m in {rf, gbm, mlp}: point prediction, difficulty
    cqr_lo_<a>, cqr_hi_<a>          raw quantile-regression band for alpha = a
    <b>_lo_<a>, <b>_hi_<a>          nominal (1-a) intervals of the baselines
                                    b in {ens, mcd, gp}
and artifacts/<sim>/model_timing.json (training and per-query prediction times).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# torch is imported after scikit-learn on purpose. On Windows, torch needs a recent
# Visual C++ runtime (msvcp140.dll >= 14.40). If the system copy is older, torch fails
# with "WinError 1114 ... c10.dll". scikit-learn ships and loads a current copy, which
# the process then reuses. The order is irrelevant on other platforms.
import torch  # noqa: E402

from . import config as C
from .population import FEATURES

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.01, 0.05, 0.1, 0.2)
SURROGATES = ("rf", "gbm", "mlp")
LOG_FEATURES = [f for f in FEATURES if f not in ("age", "male")]
SEED = C.MASTER_SEED + 1


# --------------------------------------------------------------------------------------
# Feature transform (fitted on the fit split only)
# --------------------------------------------------------------------------------------
class Transform:
    def fit(self, df: pd.DataFrame) -> "Transform":
        z = self._raw(df)
        self.mean, self.sd = z.mean(axis=0), z.std(axis=0)
        return self

    @staticmethod
    def _raw(df):
        z = df[FEATURES].to_numpy(dtype=float).copy()
        for j, f in enumerate(FEATURES):
            if f in LOG_FEATURES:
                z[:, j] = np.log(z[:, j])
        return z

    def __call__(self, df):
        return (self._raw(df) - self.mean) / self.sd


# --------------------------------------------------------------------------------------
# Neural networks (CPU, deterministic)
# --------------------------------------------------------------------------------------
class MLP(torch.nn.Module):
    def __init__(self, d_in, d_out=1, width=128, depth=3, dropout=0.0):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [torch.nn.Linear(d, width), torch.nn.SiLU()]
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            d = width
        layers.append(torch.nn.Linear(d, d_out))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(x, y, seed, d_out=1, dropout=0.0, epochs=300, batch=256, lr=2e-3):
    """d_out = 1: mean-squared error. d_out = 2: Gaussian negative log-likelihood with
    outputs (mean, log variance). Fixed number of epochs, cosine learning-rate decay."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    net = MLP(x.shape[1], d_out=d_out, dropout=dropout)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(xt) / batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            out = net(xt[idx])
            if d_out == 1:
                loss = torch.mean((out[:, 0] - yt[idx]) ** 2)
            else:
                mean, logvar = out[:, 0], out[:, 1].clamp(-12, 6)
                loss = torch.mean(0.5 * (logvar + (yt[idx] - mean) ** 2 / torch.exp(logvar)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict_mlp(net, x, train_mode=False):
    net.train(train_mode)
    out = net(torch.tensor(x, dtype=torch.float32)).numpy()
    net.eval()
    return out


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="slow")
    ap.add_argument("--target", default="trough")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ddir = ROOT / "data" / args.sim
    adir = ROOT / "artifacts" / args.sim
    adir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ddir / "train.csv.gz")
    perm = np.random.default_rng(SEED).permutation(len(train))
    n_fit = int(0.7 * len(train))
    fit, aux = train.iloc[perm[:n_fit]], train.iloc[perm[n_fit:]]
    tf = Transform().fit(fit)
    xf, xa = tf(fit), tf(aux)
    yf, ya = fit[args.target].to_numpy(), aux[args.target].to_numpy()
    lyf = np.log(yf)
    timing = {"n_fit": len(fit), "n_aux": len(aux)}

    # ---- surrogates: fitted on log(y), predictions returned on the original scale ----
    predictors = {}
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                               random_state=SEED).fit(xf, lyf)
    timing["train_s_rf"] = time.perf_counter() - t0
    predictors["rf"] = lambda x: np.exp(rf.predict(x))

    t0 = time.perf_counter()
    gbm = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                        random_state=SEED).fit(xf, lyf)
    timing["train_s_gbm"] = time.perf_counter() - t0
    predictors["gbm"] = lambda x: np.exp(gbm.predict(x))

    t0 = time.perf_counter()
    mlp = train_mlp(xf, lyf, SEED)
    timing["train_s_mlp"] = time.perf_counter() - t0
    predictors["mlp"] = lambda x: np.exp(predict_mlp(mlp, x)[:, 0])

    # ---- difficulty models: gradient boosting on log |residual| of the aux split ----
    sigma_models = {}
    for m in SURROGATES:
        res = np.abs(ya - predictors[m](xa))
        sm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                           random_state=SEED).fit(xa, np.log(res + 1e-6))
        sigma_models[m] = sm

    # ---- quantile regression on the original scale (CQR base, and QR-alone baseline) --
    qr = {}
    for a in ALPHAS:
        for name, q in (("lo", a / 2), ("hi", 1 - a / 2)):
            qr[(a, name)] = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=500, learning_rate=0.05,
                random_state=SEED).fit(xf, yf)

    # ---- baselines without guarantees ------------------------------------------------
    t0 = time.perf_counter()
    ens = [train_mlp(xf, lyf, SEED + 10 + k, d_out=2) for k in range(5)]
    timing["train_s_ens"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mcd = train_mlp(xf, lyf, SEED + 20, dropout=0.1)
    timing["train_s_mcd"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    gp_idx = np.random.default_rng(SEED + 30).choice(len(xf), 2000, replace=False)
    kernel = ConstantKernel(1.0) * RBF(np.ones(xf.shape[1]), (1e-2, 1e3)) + WhiteKernel(1e-3, (1e-8, 1e0))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=SEED).fit(
        xf[gp_idx], lyf[gp_idx])
    timing["train_s_gp"] = time.perf_counter() - t0
    timing["gp_n_train"] = 2000

    def baseline_bands(x):
        """Predictive mean and sd on the log scale for each baseline."""
        out = {}
        e = np.stack([predict_mlp(n, x) for n in ens])               # (5, n, 2)
        mean = e[:, :, 0].mean(axis=0)
        var = (np.exp(e[:, :, 1]) + e[:, :, 0] ** 2).mean(axis=0) - mean ** 2
        out["ens"] = (mean, np.sqrt(np.maximum(var, 1e-12)))
        torch.manual_seed(SEED + 21)
        d = np.stack([predict_mlp(mcd, x, train_mode=True)[:, 0] for _ in range(100)])
        out["mcd"] = (d.mean(axis=0), d.std(axis=0, ddof=1))
        gm, gs = [], []
        for i in range(0, len(x), 2000):
            a_, b_ = gp.predict(x[i:i + 2000], return_std=True)
            gm.append(a_)
            gs.append(b_)
        out["gp"] = (np.concatenate(gm), np.concatenate(gs))
        return out

    # ---- per-query prediction time (single thread batch of 5000 source patients) -----
    xs = tf(pd.read_csv(ddir / "caltest_source.csv.gz").iloc[:5000])
    for m in SURROGATES:
        reps = []
        for _ in range(5):
            t0 = time.perf_counter()
            predictors[m](xs)
            reps.append((time.perf_counter() - t0) / len(xs))
        timing[f"predict_s_per_query_{m}"] = float(np.median(reps))
    t0 = time.perf_counter()
    sigma_models["gbm"].predict(xs)
    timing["predict_s_per_query_sigma"] = (time.perf_counter() - t0) / len(xs)

    # ---- predictions for every labelled data set and for the aux split ---------------
    datasets = {"aux": aux, "caltest_source": pd.read_csv(ddir / "caltest_source.csv.gz")}
    for s in C.SEVERITIES:
        if s > 0:
            datasets[f"test_shift_{s:.2f}"] = pd.read_csv(ddir / f"test_shift_{s:.2f}.csv.gz")
    for name, df in datasets.items():
        x = tf(df)
        out = {"y": df[args.target].to_numpy()}
        for m in SURROGATES:
            out[f"mu_{m}"] = predictors[m](x)
            out[f"sigma_{m}"] = np.exp(sigma_models[m].predict(x))
        bands = baseline_bands(x)
        for a in ALPHAS:
            lo, hi = qr[(a, "lo")].predict(x), qr[(a, "hi")].predict(x)
            out[f"cqr_lo_{a}"], out[f"cqr_hi_{a}"] = np.minimum(lo, hi), np.maximum(lo, hi)
            z = norm.ppf(1 - a / 2)
            for b, (mean, sd) in bands.items():
                out[f"{b}_lo_{a}"], out[f"{b}_hi_{a}"] = np.exp(mean - z * sd), np.exp(mean + z * sd)
        np.savez_compressed(adir / f"preds_{name}.npz", **out)
        rmse = {m: float(np.sqrt(np.mean((out[f"mu_{m}"] - out["y"]) ** 2))) for m in SURROGATES}
        timing[f"rmse_{name}"] = rmse
        print(name, {k: round(v, 4) for k, v in rmse.items()}, flush=True)

    np.savez(adir / "transform.npz", mean=tf.mean, sd=tf.sd)
    (adir / "model_timing.json").write_text(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
