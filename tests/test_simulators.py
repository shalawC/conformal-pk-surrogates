"""Tests for the simulators and the population sampler (Phase 2)."""
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from src import config as C
from src.population import (cockcroft_gault, guideline_loading_dose, guideline_maintenance,
                            log_density_ratio, sample_patients)
from src.simulators import (Regimen, infusion_duration_h, one_compartment_infusion,
                            one_compartment_oral, simulate_fast, simulate_slow,
                            simulate_two_compartment_ode, two_compartment_infusion_analytic)


def test_infusion_duration_label_rule():
    assert infusion_duration_h(500) == 1.0           # 50 min at 10 mg/min -> 60 min minimum
    assert infusion_duration_h(1500) == pytest.approx(2.5)


def test_regimen_schedule():
    d = Regimen(1500, 750, 12).doses()
    assert [x[0] for x in d] == [0, 12, 24, 36, 48, 60, 72, 84]
    assert d[0][1] == 1500 and all(x[1] == 750 for x in d[1:])
    assert [x[0] for x in Regimen(1000, 500, 48).doses()] == [0, 48]


def test_oral_matches_numerical_ode():
    ka, cl, v, dose, tau = 1.3, 4.0, 50.0, 500.0, 12.0
    ke = cl / v
    # integrate gut/central amounts with bolus into gut at each dose time
    y, t_now = np.array([dose, 0.0]), 0.0
    for k in range(1, 4):
        sol = solve_ivp(lambda t, y: (-ka * y[0], ka * y[0] - ke * y[1]),
                        (t_now, k * tau), y, rtol=1e-10, atol=1e-12)
        y, t_now = sol.y[:, -1], k * tau
        ref = y[1] / v
        got = one_compartment_oral(np.array([t_now]), dose, ka, cl, v, tau=tau, n_doses=k)[0]
        assert got == pytest.approx(ref, rel=1e-7)
        y = y + np.array([dose, 0.0])


def test_oral_ka_equals_ke_limit():
    cl, v = 5.0, 50.0
    a = one_compartment_oral(np.array([3.0]), 100, 0.1, cl, v)[0]
    b = one_compartment_oral(np.array([3.0]), 100, 0.1 * (1 + 1e-7), cl, v)[0]
    assert a == pytest.approx(b, rel=1e-5)


def test_one_compartment_infusion_steady_state():
    # continuous infusion -> Css = rate / CL
    cl, v = 3.0, 50.0
    c = one_compartment_infusion(np.array([2000.0]), cl, v, [(0.0, 60000.0, 3000.0)])[0]
    assert c == pytest.approx(20.0 / cl, rel=1e-9)


@pytest.mark.parametrize("cl,v1,v2,q,reg", [
    (2.99, 48.6, 52.7, 2.28, Regimen(1500, 750, 12)),
    (0.6, 30.0, 400.0, 0.7, Regimen(1000, 500, 48)),
    (9.0, 70.0, 8.0, 6.0, Regimen(2000, 1750, 12)),
    (1.5, 40.0, 60.0, 2.0, Regimen(1000, 750, 24)),
])
def test_ode_matches_analytic_two_compartment(cl, v1, v2, q, reg):
    trough, auc = simulate_two_compartment_ode(cl, v1, v2, q, reg)
    doses = reg.doses()
    f = lambda t: float(two_compartment_infusion_analytic(np.array([t]), cl, v1, v2, q, doses)[0])
    assert trough == pytest.approx(f(C.T_END_H), rel=1e-6)
    pts = sorted({t0 for t0, _, _ in doses} | {t0 + d for t0, _, d in doses})
    pts = [p for p in pts if C.T_END_H - 24 < p < C.T_END_H]
    auc_ref = quad(f, C.T_END_H - 24, C.T_END_H, points=pts, epsabs=1e-10, epsrel=1e-10, limit=200)[0]
    assert auc == pytest.approx(auc_ref, rel=1e-6)


def test_ode_reduces_to_one_compartment_when_q_is_zero():
    reg = Regimen(1500, 1000, 12)
    trough, _ = simulate_two_compartment_ode(3.0, 50.0, 40.0, 1e-12, reg)
    ref = one_compartment_infusion(np.array([C.T_END_H]), 3.0, 50.0, reg.doses())[0]
    assert trough == pytest.approx(ref, rel=1e-6)


def test_mass_balance_and_fast_auc():
    # fast simulator AUC (mass balance) equals numerical integration of its own profile
    reg = Regimen(1500, 750, 12)
    cl, v1, v2 = 3.0, 48.0, 52.0
    trough, auc = simulate_fast(cl, v1, v2, reg)
    f = lambda t: float(one_compartment_infusion(np.array([t]), cl, v1 + v2, reg.doses())[0])
    pts = [72.0, 73.25, 84.0, 85.25]
    assert auc == pytest.approx(quad(f, 72, 96, points=pts, epsabs=1e-10, epsrel=1e-10)[0], rel=1e-7)
    assert trough == pytest.approx(f(96.0))


def test_profile_is_nonnegative_and_trough_below_peak():
    trough, _, ts, cs = simulate_two_compartment_ode(2.99, 48.6, 52.7, 2.28,
                                                     Regimen(1500, 750, 12), return_profile=True)
    assert np.all(cs >= -1e-9) and trough < cs.max()


def test_cockcroft_gault_reference_value():
    # 60-year-old, 72 kg man, SCr 1.0 mg/dL (88.4 umol/L): (140-60)*72/(72*1) = 80 mL/min
    assert cockcroft_gault(60, 72, 1, 88.4) == pytest.approx(80.0)
    assert cockcroft_gault(60, 72, 0, 88.4) == pytest.approx(68.0)
    # floor at 60 umol/L
    assert cockcroft_gault(60, 72, 1, 30.0) == pytest.approx(cockcroft_gault(60, 72, 1, 60.0))


def test_guideline_tables():
    assert list(guideline_loading_dose(np.array([59.9, 60, 90, 90.1]))) == [1000, 1500, 1500, 2000]
    d, i = guideline_maintenance(np.array([19.9, 20, 29.9, 35, 40, 54.9, 55, 74.9, 75, 89.9, 90, 110, 110.1]))
    assert list(d) == [500, 500, 500, 750, 500, 500, 750, 750, 1000, 1000, 1250, 1250, 1500]
    assert list(i) == [48, 24, 24, 24, 12, 12, 12, 12, 12, 12, 12, 12, 12]


def test_sampler_reproducible_and_in_range():
    a = sample_patients(2000, 0.5, np.random.default_rng(1))
    b = sample_patients(2000, 0.5, np.random.default_rng(1))
    assert a.equals(b)
    assert a["age"].between(C.AGE_MIN, C.AGE_MAX).all()
    assert a["weight"].between(C.WEIGHT_MIN, C.WEIGHT_MAX).all()
    assert a["secr"].between(C.SECR_MIN, C.SECR_MAX).all()
    assert (a["cl"] > 0).all() and (a["maint_mg"] >= 250).all()
    assert set(a["interval_h"]) <= {12.0, 24.0, 48.0}


def test_shift_moves_renal_function_only_in_the_intended_direction():
    rng = np.random.default_rng(0)
    s0, s1 = sample_patients(20000, 0.0, rng), sample_patients(20000, 1.0, rng)
    assert s1["secr"].median() > 1.8 * s0["secr"].median()
    assert s1["clcr"].median() < 0.6 * s0["clcr"].median()
    assert abs(s1["weight"].median() - s0["weight"].median()) < 1.5   # weight not shifted
    assert abs(s1["male"].mean() - s0["male"].mean()) < 0.02


def test_oracle_density_ratio_is_a_valid_likelihood_ratio():
    """E_source[w] = 1 and E_source[w g(X)] = E_target[g(X)] for test functions g."""
    rng = np.random.default_rng(3)
    src = sample_patients(400_000, 0.0, rng)
    assert np.allclose(log_density_ratio(src, 0.0), 0.0)
    for s in (0.25, 0.5):
        tgt = sample_patients(200_000, s, rng)
        w = np.exp(log_density_ratio(src, s))
        assert w.mean() == pytest.approx(1.0, abs=0.02)
        for col in ("clcr", "cl", "age", "maint_mg"):
            assert (w * src[col]).mean() == pytest.approx(tgt[col].mean(), rel=0.02)


def test_simulate_slow_is_deterministic():
    reg = Regimen(1500, 750, 12)
    assert simulate_slow(3.0, 50, 50, 2.3, reg) == simulate_slow(3.0, 50, 50, 2.3, reg)
