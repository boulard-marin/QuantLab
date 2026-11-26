"""Tests des outils mathématiques du laboratoire : chaque formule du README est vérifiée ici."""

import numpy as np
import pytest

from research.lab import sim, stats


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_variance_ratio_marche_aleatoire(rng):
    x = rng.standard_normal(20_000)
    for q in (2, 5, 20):
        vr, z = stats.variance_ratio(x, q)
        assert abs(vr - 1) < 0.05
        assert abs(z) < 3


def test_variance_ratio_detecte_retour_moyenne(rng):
    e = rng.standard_normal(20_001)
    x = e[1:] - 0.5 * e[:-1]          # MA(1) négatif : autocorrélation −0,4
    vr, z = stats.variance_ratio(x, 2)
    assert vr == pytest.approx(1 - 0.4, abs=0.03)
    assert z < -10


def test_distribution_stationnaire_vecteur_propre():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    pi = stats.stationary_distribution(P)
    assert pi == pytest.approx([5 / 6, 1 / 6])
    assert pi @ P == pytest.approx(pi)


def test_matrice_de_transition_stochastique(rng):
    s = rng.integers(0, 3, 1000)
    counts, P = stats.transition_matrix(s, 3)
    assert counts.sum() == 999
    assert P.sum(axis=1) == pytest.approx(np.ones(3))


def test_moments_gbm_annexe_c7(rng):
    mu, sigma, T = 0.1, 0.3, 1.0
    logS = sim.gbm_log_paths(mu, sigma, 50, 200_000, T / 50, rng).sum(axis=1)
    ST = np.exp(logS)
    assert ST.mean() == pytest.approx(np.exp(mu * T), rel=0.01)
    assert np.median(ST) == pytest.approx(np.exp((mu - sigma ** 2 / 2) * T), rel=0.01)
    assert ST.var() == pytest.approx(np.exp(2 * mu * T) * (np.exp(sigma ** 2 * T) - 1), rel=0.03)


def test_variation_quadratique_marche_renormalisee(rng):
    t, z = sim.scaled_random_walk(1000, 2.0, rng)
    assert np.sum(np.diff(z) ** 2) == pytest.approx(2.0)   # [z]_t = t, sans espérance


def test_kelly_discret_maximum():
    p, b = 0.45, 2.0
    f = np.linspace(0, 0.9, 90_001)
    g = sim.kelly_growth_discrete(f, p, b)
    assert f[np.nanargmax(g)] == pytest.approx(sim.kelly_fraction_discrete(p, b), abs=1e-4)
    assert sim.kelly_fraction_discrete(1 / 3, 2.0) == pytest.approx(0.0)


def test_merton_parabole():
    mu, r, s = 0.10, 0.02, 0.2
    pi = sim.merton_fraction(mu, r, s)
    assert pi == pytest.approx(2.0)
    g = sim.merton_growth(np.array([pi, 2 * pi]), mu, r, s)
    assert g[1] == pytest.approx(r)      # à 2π*, la croissance retombe au taux sans risque


def test_barriere_martingale_et_derive(rng):
    assert sim.barrier_hit_probability(2.0, 1.0, 0.0, 1.0) == pytest.approx(1 / 3)
    nu, s2, up, dn = 0.05, 1.0, 2.0, 1.0
    p = sim.barrier_hit_probability(up, dn, nu, s2)
    assert 1 / 3 < p < 1
    # Monte-Carlo fin : brownien avec dérive, pas de temps 1e-3
    n, dt = 4000, 1e-3
    x = np.zeros(n)
    alive = np.ones(n, bool)
    win = np.zeros(n, bool)
    for _ in range(200_000):
        if not alive.any():
            break
        x[alive] += nu * dt + np.sqrt(s2 * dt) * rng.standard_normal(alive.sum())
        win |= alive & (x >= up)
        alive &= (x < up) & (x > -dn)
    assert win.mean() == pytest.approx(p, abs=0.03)


def test_sharpe_deflate_monotone(rng):
    x = rng.normal(0.0004, 0.01, 1500)
    d1 = stats.deflated_sharpe(x, 1, 0.1)[0]
    d100 = stats.deflated_sharpe(x, 100, 0.1)[0]
    assert d100 < d1
    assert stats.expected_max_sharpe(1, 0.1) == 0.0


def test_bootstrap_stationnaire_indices(rng):
    ix = stats.stationary_bootstrap_indices(500, 20, rng)
    assert ix.min() >= 0 and ix.max() < 500
    runs = np.mean(np.diff(ix) == 1)
    assert 0.9 < runs < 1.0            # ≈ 1 − 1/20 de continuations de blocs


def test_max_drawdown():
    lr = np.log([2.0, 0.5, 1.5])       # capital 1 → 2 → 1 → 1.5
    assert stats.max_drawdown(lr) == pytest.approx(-0.5)
