"""Tests for the conformal quantile, the weighted quantile and the decision rules."""
import numpy as np
import pytest

from src.conformal import (conformal_quantile, intervals, kish_ess, make_base, scores,
                           weighted_conformal_quantile)
from src.decision import (ABOVE, BELOW, INSIDE, crc_threshold, decide, decision_metrics,
                          ltt_threshold, margins, rejection_sample, true_class)

WINDOW = (10.0, 15.0)


# ------------------------------------------------------------------ conformal quantile
def test_conformal_quantile_known_values():
    s = np.arange(1, 100)                       # n = 99
    assert conformal_quantile(s, 0.1) == 90     # ceil(100 * 0.9) = 90th smallest
    assert conformal_quantile(s, 0.05) == 95
    assert conformal_quantile(np.arange(1, 10), 0.05) == np.inf   # ceil(10*0.95)=10 > 9
    assert conformal_quantile(np.arange(1, 20), 0.05) == 19       # ceil(20*0.95)=19


def test_conformal_quantile_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(5, 400))
        alpha = float(rng.choice([0.05, 0.1, 0.2, 0.37]))
        s = rng.normal(size=n)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        expected = np.sort(s)[k - 1] if k <= n else np.inf
        assert conformal_quantile(s, alpha) == expected


# --------------------------------------------------------- weighted conformal quantile
def _weighted_quantile_brute(s, w, wt, alpha):
    order = np.argsort(s)
    p = np.append(w[order], wt) / (w.sum() + wt)
    vals = np.append(s[order], np.inf)
    return vals[np.argmax(np.cumsum(p) >= (1 - alpha) - 1e-12)]


def test_weighted_quantile_equals_unweighted_for_equal_weights():
    rng = np.random.default_rng(1)
    for n in [9, 19, 20, 99, 100, 199, 1000]:
        for alpha in [0.05, 0.1, 0.2]:
            s = rng.normal(size=n)
            q = weighted_conformal_quantile(s, np.full(n, 3.7), np.array([3.7]), alpha)[0]
            assert q == conformal_quantile(s, alpha)


def test_weighted_quantile_matches_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(100):
        n = int(rng.integers(5, 300))
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        s, w = rng.normal(size=n), rng.exponential(size=n)
        wt = rng.exponential(size=7) * rng.choice([0.1, 1, 30])
        got = weighted_conformal_quantile(s, w, wt, alpha)
        want = np.array([_weighted_quantile_brute(s, w, x, alpha) for x in wt])
        assert np.array_equal(got, want)


def test_weighted_quantile_is_scale_invariant_and_infinite_for_huge_test_weight():
    rng = np.random.default_rng(3)
    s, w, wt = rng.normal(size=50), rng.exponential(size=50), rng.exponential(size=5)
    a = weighted_conformal_quantile(s, w, wt, 0.1)
    b = weighted_conformal_quantile(s, 17 * w, 17 * wt, 0.1)
    assert np.array_equal(a, b)
    assert weighted_conformal_quantile(s, w, np.array([1e9]), 0.1)[0] == np.inf


def test_kish_ess():
    assert kish_ess(np.ones(50)) == pytest.approx(50)
    assert kish_ess(np.array([1.0, 0, 0, 0])) == pytest.approx(1)


# ------------------------------------------------------------- scores and intervals
def test_scores_and_intervals_are_consistent():
    rng = np.random.default_rng(4)
    mu, sig, y = rng.normal(size=100), rng.uniform(0.5, 2, size=100), rng.normal(size=100)
    for base in (make_base(mu=mu), make_base(mu=mu, sigma=sig),
                 make_base(q_lo=mu - 0.3, q_hi=mu + 0.4)):
        s = scores(base, y)
        lo, hi = intervals(base, s)          # threshold = own score -> y on the boundary
        assert np.allclose(np.minimum(np.abs(y - lo), np.abs(y - hi)), 0, atol=1e-9)
        lo, hi = intervals(base, s + 1e-6)
        assert np.all((y >= lo) & (y <= hi))
        lo, hi = intervals(base, s - 1e-6)
        assert not np.any((y >= lo) & (y <= hi))
    lo, hi = intervals(make_base(mu=mu), np.inf)
    assert np.all(np.isinf(lo)) and np.all(np.isinf(hi))


# --------------------------------------- coverage on exchangeable synthetic data
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_split_conformal_coverage_exchangeable(alpha):
    """Average coverage over many trials equals ceil((n+1)(1-alpha))/(n+1), up to
    Monte Carlo error; in particular it is at least 1 - alpha."""
    rng = np.random.default_rng(10)
    n, n_test, trials = 200, 200, 1000
    cov = np.empty(trials)
    for t in range(trials):
        x = rng.normal(size=n + n_test)
        y = 2 * x + rng.standard_t(df=3, size=n + n_test) * (1 + np.abs(x))
        base = make_base(mu=1.5 * x)                      # a deliberately imperfect model
        q = conformal_quantile(scores(base[:n], y[:n]), alpha)
        lo, hi = intervals(base[n:], q)
        cov[t] = np.mean((y[n:] >= lo) & (y[n:] <= hi))
    exact = np.ceil((n + 1) * (1 - alpha)) / (n + 1)
    assert cov.mean() == pytest.approx(exact, abs=0.004)
    assert cov.mean() >= 1 - alpha - 0.004


def test_weighted_conformal_restores_coverage_under_known_covariate_shift():
    """Source x ~ N(0,1), target x ~ N(1,1); noise grows with x, so unweighted split
    conformal under-covers on the target while the weighted version does not."""
    rng = np.random.default_rng(11)
    alpha, n, n_test, trials = 0.1, 500, 500, 400
    log_w = lambda x: x - 0.5                              # log N(1,1)/N(0,1)
    cov_u, cov_w = np.empty(trials), np.empty(trials)
    for t in range(trials):
        xc, xt = rng.normal(size=n), rng.normal(loc=1.0, size=n_test)
        f = lambda x: rng.normal(size=len(x)) * np.exp(0.5 * x)
        yc, yt = f(xc), f(xt)
        sc = scores(make_base(mu=np.zeros(n)), yc)
        base_t = make_base(mu=np.zeros(n_test))
        lo, hi = intervals(base_t, conformal_quantile(sc, alpha))
        cov_u[t] = np.mean((yt >= lo) & (yt <= hi))
        q = weighted_conformal_quantile(sc, np.exp(log_w(xc)), np.exp(log_w(xt)), alpha)
        lo, hi = intervals(base_t, q)
        cov_w[t] = np.mean((yt >= lo) & (yt <= hi))
    assert cov_u.mean() < 1 - alpha - 0.05
    assert cov_w.mean() >= 1 - alpha - 0.005
    assert cov_w.mean() < 1 - alpha + 0.03


# ------------------------------------------------------------------- decision rule
def test_true_class_and_margins():
    assert list(true_class([9.99, 10, 12, 15, 15.01], WINDOW)) == [BELOW, INSIDE, INSIDE, INSIDE, ABOVE]
    base = make_base(mu=np.array([7.0, 12.0, 14.0, 19.0, 10.0]))
    m, c = margins(base, WINDOW)
    assert np.allclose(m, [3.0, 2.0, 1.0, 4.0, 0.0])
    assert list(c[:4]) == [BELOW, INSIDE, INSIDE, ABOVE]
    # scale divides the margin
    m2, _ = margins(make_base(mu=np.array([7.0]), sigma=np.array([2.0])), WINDOW)
    assert m2[0] == pytest.approx(1.5)
    # a CQR band that straddles a boundary has negative margin -> never answered
    m3, _ = margins(make_base(q_lo=np.array([9.0]), q_hi=np.array([11.0])), WINDOW)
    assert m3[0] < 0 and not decide(m3, 0.0)[0]


def test_answering_is_equivalent_to_interval_inside_one_region():
    rng = np.random.default_rng(5)
    mu, sig = rng.uniform(2, 25, 2000), rng.uniform(0.2, 3, 2000)
    base = make_base(mu=mu, sigma=sig)
    m, c = margins(base, WINDOW)
    for q in [0.0, 0.3, 1.0, 2.5]:
        lo, hi = intervals(base, q)
        inside = (lo > 10) & (hi < 15)
        below, above = hi < 10, lo > 15
        ans = decide(m, q)
        assert np.array_equal(ans, inside | below | above)
        assert np.all(c[inside] == INSIDE) and np.all(c[below] == BELOW) and np.all(c[above] == ABOVE)


def test_decision_metrics():
    ans = np.array([True, True, False, True])
    cls = np.array([INSIDE, BELOW, INSIDE, ABOVE])
    y = np.array([12.0, 12.0, 30.0, 16.0])
    r = decision_metrics(ans, cls, y, WINDOW)
    assert r == {"wrong_rate": 0.25, "wrong_among_answered": pytest.approx(1 / 3), "defer_frac": 0.25}


def _crc_brute(m, e, alpha, w=None, wt=1.0):
    w = np.ones(len(m)) if w is None else w
    cands = np.concatenate([[0.0], np.sort(m[e & (m > 0)])])
    for lam in cands:
        risk = (np.sum(w * (e & (m > lam))) + wt) / (w.sum() + wt)
        if risk <= alpha + 1e-12:
            return lam
    return np.inf


def test_crc_threshold_matches_brute_force():
    rng = np.random.default_rng(6)
    for _ in range(200):
        n = int(rng.integers(5, 300))
        alpha = float(rng.choice([0.01, 0.05, 0.1, 0.2]))
        m = rng.normal(loc=0.5, size=n)
        e = rng.random(n) < rng.choice([0.02, 0.2, 0.6])
        assert crc_threshold(m, e, alpha) == _crc_brute(m, e, alpha)
        w, wt = rng.exponential(size=n), rng.exponential(size=4) * rng.choice([0.1, 1, 20])
        got = crc_threshold(m, e, alpha, w, wt)
        want = np.array([_crc_brute(m, e, alpha, w, x) for x in wt])
        assert np.array_equal(got, want)


def test_crc_threshold_never_exceeds_conformal_quantile():
    """A wrong answered point is always outside its interval, so the risk-calibrated
    threshold is at most the coverage-calibrated one (the CRC rule defers no more)."""
    rng = np.random.default_rng(7)
    for _ in range(100):
        n = int(rng.integers(20, 500))
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        y = rng.uniform(4, 22, n)
        base = make_base(mu=y + rng.normal(scale=rng.choice([0.3, 1.5, 4.0]), size=n))
        m, c = margins(base, WINDOW)
        e = c != true_class(y, WINDOW)
        s = scores(base, y)
        assert np.all(s[e & (m > 0)] >= m[e & (m > 0)] - 1e-12)
        assert crc_threshold(m, e, alpha) <= conformal_quantile(s, alpha)
        w, wt = rng.exponential(size=n), rng.exponential(size=5)
        assert np.all(crc_threshold(m, e, alpha, w, wt)
                      <= weighted_conformal_quantile(s, w, wt, alpha))


@pytest.mark.parametrize("alpha", [0.02, 0.05, 0.1])
def test_crc_rule_controls_wrong_decision_rate_exchangeable(alpha):
    rng = np.random.default_rng(12)
    n, n_test, trials = 300, 300, 600
    risk, defer = np.empty(trials), np.empty(trials)
    for t in range(trials):
        y = rng.uniform(4, 22, n + n_test)
        base = make_base(mu=y + rng.normal(scale=2.0, size=n + n_test))   # poor surrogate
        m, c = margins(base, WINDOW)
        e = c != true_class(y, WINDOW)
        lam = crc_threshold(m[:n], e[:n], alpha)
        r = decision_metrics(decide(m[n:], lam), c[n:], y[n:], WINDOW)
        risk[t], defer[t] = r["wrong_rate"], r["defer_frac"]
    assert risk.mean() <= alpha + 0.003
    assert risk.mean() >= alpha - 2.0 / (n + 1) - 0.003     # not vacuous (CRC lower bound)
    assert 0.0 < defer.mean() < 1.0


def test_weighted_crc_controls_risk_under_known_covariate_shift():
    rng = np.random.default_rng(13)
    alpha, n, n_test, trials = 0.1, 500, 500, 400
    risk_u, risk_w = np.empty(trials), np.empty(trials)

    def draw(loc, k):
        x = rng.normal(loc=loc, size=k)
        y = rng.uniform(4, 22, k)
        mu = y + rng.normal(size=k) * np.exp(0.6 * x)      # surrogate worse for large x
        return x, y, make_base(mu=mu)

    for t in range(trials):
        xc, yc, bc = draw(0.0, n)
        xt, yt, bt = draw(1.0, n_test)
        mc, cc = margins(bc, WINDOW)
        ec = cc != true_class(yc, WINDOW)
        mt, ct = margins(bt, WINDOW)
        risk_u[t] = decision_metrics(decide(mt, crc_threshold(mc, ec, alpha)), ct, yt, WINDOW)["wrong_rate"]
        lam = crc_threshold(mc, ec, alpha, np.exp(xc - 0.5), np.exp(xt - 0.5))
        risk_w[t] = decision_metrics(decide(mt, lam), ct, yt, WINDOW)["wrong_rate"]
    assert risk_u.mean() > alpha + 0.02          # the unweighted rule violates its budget
    assert risk_w.mean() <= alpha + 0.004


def test_ltt_selective_risk():
    rng = np.random.default_rng(14)
    alpha, delta, n, trials = 0.1, 0.1, 1000, 300
    grid = np.linspace(0, 6, 61)
    violations = 0
    for t in range(trials):
        y = rng.uniform(4, 22, n)
        base = make_base(mu=y + rng.normal(scale=2.0, size=n))
        m, c = margins(base, WINDOW)
        e = c != true_class(y, WINDOW)
        lam = ltt_threshold(m, e, alpha, delta, grid)
        assert np.isfinite(lam)
        # population selective risk at lam, by a large fresh sample
        y2 = rng.uniform(4, 22, 40000)
        b2 = make_base(mu=y2 + rng.normal(scale=2.0, size=40000))
        m2, c2 = margins(b2, WINDOW)
        r = decision_metrics(decide(m2, lam), c2, y2, WINDOW)["wrong_among_answered"]
        violations += r > alpha + 0.004
    assert violations / trials <= delta + 0.04


def test_ltt_returns_inf_when_nothing_can_be_certified():
    m, e = np.ones(5), np.zeros(5, bool)
    assert ltt_threshold(m, e, 0.1, 0.1, np.linspace(0, 0.9, 10)) == np.inf   # 0.9^5 > 0.1


def test_rejection_sample_reproduces_target_mean():
    rng = np.random.default_rng(15)
    x = rng.normal(size=400_000)
    w = np.exp(x - 0.5)                                     # target N(1, 1)
    keep = rejection_sample(np.minimum(w, 50.0), rng, w_max=50.0)
    assert x[keep].mean() == pytest.approx(1.0, abs=0.03)
