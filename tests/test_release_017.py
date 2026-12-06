"""Tests for 0.17.0: random starts in `fit_model`, and the pile-up of
independent photons in `expected_decay` and `fit_lifetime`."""
import warnings

import numpy as np
import pytest
from scipy import stats

import sparq
from sparq import HBTConfig, fit_model, g2_model
from sparq.lifetime import expected_decay, fit_lifetime

T_REP, TAU, T0, SIG = 50.0, 5.0, 3.0, 0.1


def _first_photons(rng, n, m_sig, m_bg, edges):
    """Brute force: every period gets Poisson numbers of decay photons
    (delays wrapped into the period, as for decays of earlier pulses) and
    background photons; only the first of each period is timed."""
    ks, kb = rng.poisson(m_sig, n), rng.poisson(m_bg, n)
    ts = np.mod(T0 + rng.exponential(TAU, ks.sum())
                + rng.normal(0.0, SIG, ks.sum()), T_REP)
    tb = rng.uniform(0.0, T_REP, kb.sum())
    cyc = np.r_[np.repeat(np.arange(n), ks), np.repeat(np.arange(n), kb)]
    t = np.r_[ts, tb]
    o = np.lexsort((t, cyc))
    cyc, t = cyc[o], t[o]
    first = np.r_[True, cyc[1:] != cyc[:-1]]
    return np.histogram(t[first], edges)[0]


def _edges(nb):
    e = np.linspace(0.0, T_REP, nb + 1)
    return e, 0.5 * (e[1:] + e[:-1])


def test_pile_up_formula_against_brute_force():
    rng = np.random.default_rng(5)
    e, c = _edges(250)
    n = 200000
    for m in (0.5, 2.0):
        h = _first_photons(rng, n, m, 0.02 * m, e)
        mu = expected_decay(c, m * n, TAU, T0, SIG, t_rep=T_REP,
                            background=0.02 * m * n / T_REP, n_cycles=n)
        ok = mu > 5
        chi = np.sum((h[ok] - mu[ok]) ** 2 / mu[ok])
        assert stats.chi2.sf(chi, ok.sum()) > 1e-3, m
        # the counts expected add up to the periods with a photon
        tot = 1.0 - np.exp(-1.02 * m)
        assert abs(mu.sum() / n - tot) < 1e-6


def test_pile_up_vanishes_for_many_periods():
    e, c = _edges(100)
    a = expected_decay(c, 1e4, TAU, T0, SIG, t_rep=T_REP, background=5.0)
    b = expected_decay(c, 1e4, TAU, T0, SIG, t_rep=T_REP, background=5.0,
                       n_cycles=1e12)
    assert np.allclose(a, b, rtol=1e-7)
    # reversed delays give the same counts, reversed
    r = expected_decay(c[::-1], 1e4, TAU, T0, SIG, t_rep=T_REP,
                       n_cycles=3e4)
    f = expected_decay(c, 1e4, TAU, T0, SIG, t_rep=T_REP, n_cycles=3e4)
    assert np.allclose(r[::-1], f, rtol=1e-13)


def test_fit_corrects_pile_up():
    rng = np.random.default_rng(6)
    e, c = _edges(250)
    n = 200000
    h = _first_photons(rng, n, 2.0, 0.04, e)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = fit_lifetime(c, h, t_rep=T_REP, interval=False)
        fit = fit_lifetime(c, h, t_rep=T_REP, n_cycles=n)
    assert plain["tau"][0] < 3.5 and plain["p_value"] < 1e-6
    assert fit["tau_lo"][0] <= TAU <= fit["tau_hi"][0]
    assert fit["p_value"] > 1e-3
    assert abs(fit["area"][0] / n - 2.0) < 0.05
    assert np.allclose(fit["mu"].sum(), h.sum(), rtol=1e-6)
    # reversed delays: the same fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rev = fit_lifetime(c[::-1], h[::-1], t_rep=T_REP, n_cycles=n)
    assert abs(rev["tau"][0] / fit["tau"][0] - 1) < 1e-5


def test_pile_up_refusals():
    e, c = _edges(50)
    h = np.full(50, 10)
    for bad in (0, -5.0, np.inf, True, 400):
        with pytest.raises(ValueError, match="n_cycles"):
            fit_lifetime(c, h, t_rep=T_REP, n_cycles=bad)
    with pytest.raises(ValueError, match="n_cycles"):
        expected_decay(c, 10.0, TAU, T0, n_cycles=np.nan)


def _example_10():
    cfg = HBTConfig(tau_max=10.05, n_bins=201, sigma_irf=0.05)
    truth = dict(omega=3.0, gamma=1.4, gamma_deph=0.1, delta=0.0)
    nodes, weights = cfg.bin_nodes()
    T, rate = 120.0, 2e5
    flat = (rate / 2) ** 2 * cfg.bin_width * 1e-9 * T
    mean = flat * (g2_model(nodes, "coherent", truth, cfg.sigma_irf,
                            rho2=0.9) @ weights)
    return np.random.default_rng(0).poisson(mean), T, rate, cfg


def test_random_starts():
    h, T, rate, cfg = _example_10()
    kw = dict(fixed=dict(delta=0.0), c0_prior=(1.0, 0.01))
    a = fit_model(h, T, rate, cfg, "coherent", **kw)
    b = fit_model(h, T, rate, cfg, "coherent", n_random=12, seed=3, **kw)
    # a model that fits: the best of the random starts is the default fit
    assert abs(a["deviance"] - b["deviance"]) < 1e-4
    assert b["n_starts"] == 6 + 12 and b["n_at_best"] >= 6
    assert len(b["deviances"]) <= 18 and b["deviances"][0] == \
        pytest.approx(b["deviance"])
    assert "n_starts" not in a
    # the badly fitting three-level model: the random starts find the
    # far better minimum that the default starts miss
    d = fit_model(h, T, rate, cfg, "three_level", c0_prior=(1.0, 0.01))
    r = fit_model(h, T, rate, cfg, "three_level", c0_prior=(1.0, 0.01),
                  n_random=200, seed=0)
    assert d["deviance"] > 340 and r["deviance"] < 313.6
    assert abs(r["g2_0"] - 0.68) < 0.01
    r2 = fit_model(h, T, rate, cfg, "three_level", c0_prior=(1.0, 0.01),
                   n_random=200, seed=0)
    assert r2["deviance"] == r["deviance"]          # seeded
    for bad in (-1, 2.5, True):
        with pytest.raises(ValueError, match="n_random"):
            fit_model(h, T, rate, cfg, "three_level", n_random=bad)


def test_version():
    assert sparq.__version__ == "0.17.0"
