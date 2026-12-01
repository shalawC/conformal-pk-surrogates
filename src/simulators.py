"""PK simulators.

1. Fast, closed form (development and verification):
     - one_compartment_oral:      first-order absorption, multiple dosing
     - one_compartment_infusion:  zero-order IV infusion, multiple dosing
     - two_compartment_infusion_analytic: bi-exponential superposition; used as the
       verification oracle for the numerical simulator
2. Slow, numerical (the simulator a surrogate is meant to replace):
     - simulate_two_compartment_ode: two-compartment IV infusion model with a loading
       dose and repeated maintenance infusions, integrated segment by segment.

Honest note: the two-compartment model of Thomson et al. (2009) is linear, so it has an
analytic solution. We integrate it numerically on purpose, as a stand-in for simulators
that have none (PBPK, nonlinear elimination), and use the analytic solution only to
verify the solver. We did not add Michaelis-Menten elimination because vancomycin
elimination is linear and no published parameter values would support it.

Units: time h, amount mg, volume L, clearance L/h, concentration mg/L.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from . import config as C


# ======================================================================================
# Dosing schedule
# ======================================================================================
@dataclass(frozen=True)
class Regimen:
    """Loading infusion at t = 0, then maintenance infusions every `interval` hours,
    the first one at t = interval, up to (not including) t_end."""

    load_mg: float
    maint_mg: float
    interval_h: float
    t_end_h: float = C.T_END_H

    def doses(self) -> list[tuple[float, float, float]]:
        """List of (start time, amount, infusion duration)."""
        out = [(0.0, self.load_mg, infusion_duration_h(self.load_mg))]
        t = self.interval_h
        while t < self.t_end_h - 1e-9:
            out.append((t, self.maint_mg, infusion_duration_h(self.maint_mg)))
            t += self.interval_h
        return out


def infusion_duration_h(dose_mg: float) -> float:
    """Label rule: at most 10 mg/min, and at least 60 minutes."""
    return max(C.MIN_INFUSION_DURATION_H, dose_mg / (C.MAX_INFUSION_RATE_MG_PER_MIN * 60.0))


# ======================================================================================
# Fast closed-form simulators
# ======================================================================================
def one_compartment_oral(t, dose, ka, cl, v, tau=None, n_doses=1, f=1.0):
    """Concentration at time(s) t after oral doses at 0, tau, ..., (n_doses-1)*tau.

    One compartment, first-order absorption (rate ka, 1/h) and elimination (ke = cl/v).
    Closed form by superposition. Handles ka == ke by the limiting formula.
    Development utility only: vancomycin is not given orally for systemic effect, so
    this function is not used for any result in the paper.
    """
    t = np.asarray(t, dtype=float)
    ke = cl / v
    conc = np.zeros_like(t)
    for i in range(n_doses):
        td = t - (i * tau if tau is not None else 0.0)
        pos = td > 0
        tt = np.where(pos, td, 0.0)
        if abs(ka - ke) < 1e-10 * max(ka, ke):
            c = f * dose / v * ka * tt * np.exp(-ke * tt)
        else:
            c = f * dose * ka / (v * (ka - ke)) * (np.exp(-ke * tt) - np.exp(-ka * tt))
        conc += np.where(pos, c, 0.0)
    return conc


def _infusion_term(t, rate, lam, t_start, t_inf):
    """Response of a mode exp(-lam t) to a constant-rate input on [t_start, t_start+t_inf]."""
    td = t - t_start
    on = np.clip(td, 0.0, t_inf)          # time spent infusing so far
    after = np.clip(td - t_inf, 0.0, None)  # time since the end of infusion
    return np.where(td > 0, rate / lam * (1.0 - np.exp(-lam * on)) * np.exp(-lam * after), 0.0)


def one_compartment_infusion(t, cl, v, doses):
    """Concentration at time(s) t for a one-compartment model with IV infusions.

    doses: iterable of (start time, amount, duration).
    """
    t = np.asarray(t, dtype=float)
    ke = cl / v
    conc = np.zeros_like(t)
    for t0, amt, dur in doses:
        conc += _infusion_term(t, amt / dur, ke, t0, dur) / v
    return conc


def two_compartment_infusion_analytic(t, cl, v1, v2, q, doses):
    """Central concentration at time(s) t, two-compartment model, IV infusions.

    Standard bi-exponential solution: with k10 = cl/v1, k12 = q/v1, k21 = q/v2,
    alpha and beta are the roots of s^2 - (k10+k12+k21) s + k10 k21 = 0 and the unit
    impulse response is (A e^{-alpha t} + B e^{-beta t}) / v1 with
    A = (alpha - k21)/(alpha - beta), B = (k21 - beta)/(alpha - beta).
    """
    t = np.asarray(t, dtype=float)
    k10, k12, k21 = cl / v1, q / v1, q / v2
    s = k10 + k12 + k21
    disc = np.sqrt(s * s - 4.0 * k10 * k21)
    alpha, beta = 0.5 * (s + disc), 0.5 * (s - disc)
    a = (alpha - k21) / (alpha - beta)
    b = (k21 - beta) / (alpha - beta)
    conc = np.zeros_like(t)
    for t0, amt, dur in doses:
        rate = amt / dur
        conc += (a * _infusion_term(t, rate, alpha, t0, dur)
                 + b * _infusion_term(t, rate, beta, t0, dur)) / v1
    return conc


def simulate_fast(cl, v1, v2, regimen: Regimen):
    """Fast development simulator: one compartment with V = V1 + V2 (the steady-state
    volume), closed form. Returns (trough at t_end, AUC over the last 24 h)."""
    v = v1 + v2
    doses = regimen.doses()
    t_end = regimen.t_end_h
    trough = float(one_compartment_infusion(np.array([t_end]), cl, v, doses)[0])
    # AUC by mass balance: AUC(a,b) = (amount infused in (a,b) - [A(b) - A(a)]) / CL
    t_a = t_end - C.AUC_WINDOW_H
    c_a = float(one_compartment_infusion(np.array([t_a]), cl, v, doses)[0])
    infused = 0.0
    for t0, amt, dur in doses:
        overlap = max(0.0, min(t0 + dur, t_end) - max(t0, t_a))
        infused += amt * overlap / dur
    auc = (infused - v * (trough - c_a)) / cl
    return trough, auc


# ======================================================================================
# Slow numerical simulator
# ======================================================================================
def _rhs(_t, y, rate, k10, k12, k21, inv_v1):
    a1, a2 = y[0], y[1]
    return (rate - (k10 + k12) * a1 + k21 * a2, k12 * a1 - k21 * a2, a1 * inv_v1)


def simulate_two_compartment_ode(cl, v1, v2, q, regimen: Regimen, return_profile=False,
                                 method=C.ODE_METHOD, rtol=C.ODE_RTOL, atol=C.ODE_ATOL):
    """Numerically integrate the two-compartment IV infusion model.

    State: amount in central compartment, amount in peripheral compartment, running AUC
    of the central concentration. The infusion rate is piecewise constant, so the ODE is
    integrated separately on each interval between rate changes (no discontinuity is
    ever stepped over).

    Returns (trough at t_end, AUC over the last 24 h); with return_profile=True also
    returns (times, central concentrations) at the segment boundaries and solver steps.
    """
    doses = regimen.doses()
    t_end = regimen.t_end_h
    t_auc0 = t_end - C.AUC_WINDOW_H
    k10, k12, k21, inv_v1 = cl / v1, q / v1, q / v2, 1.0 / v1

    breaks = {0.0, t_end, t_auc0}
    for t0, _amt, dur in doses:
        breaks.add(t0)
        if t0 + dur < t_end:
            breaks.add(t0 + dur)
    breaks = sorted(b for b in breaks if 0.0 <= b <= t_end)

    y = np.zeros(3)
    auc_at_start = 0.0
    ts, cs = [0.0], [0.0]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        mid = 0.5 * (lo + hi)
        rate = sum(amt / dur for t0, amt, dur in doses if t0 <= mid < t0 + dur)
        sol = solve_ivp(_rhs, (lo, hi), y, method=method, rtol=rtol, atol=atol,
                        args=(rate, k10, k12, k21, inv_v1))
        if not sol.success:
            raise RuntimeError(f"ODE solver failed on [{lo}, {hi}]: {sol.message}")
        y = sol.y[:, -1]
        if return_profile:
            ts.extend(sol.t[1:].tolist())
            cs.extend((sol.y[0, 1:] * inv_v1).tolist())
        if abs(hi - t_auc0) < 1e-12:
            auc_at_start = y[2]
    trough = float(y[0] * inv_v1)
    auc24 = float(y[2] - auc_at_start)
    if return_profile:
        return trough, auc24, np.array(ts), np.array(cs)
    return trough, auc24


def simulate_slow(cl, v1, v2, q, regimen: Regimen):
    """The slow simulator used as ground truth throughout the project."""
    return simulate_two_compartment_ode(cl, v1, v2, q, regimen)
