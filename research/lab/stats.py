"""Statistiques du laboratoire — implémentations explicites, testées.

Chaque fonction est écrite « à la main » (NumPy/SciPy seulement) pour que la
formule soit lisible dans le code et vérifiable par les tests unitaires.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sst

EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------

def describe_returns(r: np.ndarray, periods: int = 252) -> dict:
    """Moments, test de Jarque-Bera et queues comparées à la loi normale."""
    r = np.asarray(r, dtype=float)
    n = r.size
    mu, sd = r.mean(), r.std(ddof=1)
    z = (r - mu) / sd
    jb, jb_p = sst.jarque_bera(r)
    n_tail4 = int((np.abs(z) > 4).sum())
    expected_tail4 = float(n * 2 * sst.norm.sf(4))
    return {
        "n": n,
        "mean_daily": float(mu),
        "std_daily": float(sd),
        "mean_ann": float(mu * periods),
        "vol_ann": float(sd * np.sqrt(periods)),
        "skew": float(sst.skew(r)),
        "excess_kurtosis": float(sst.kurtosis(r)),
        "jarque_bera": float(jb),
        "jarque_bera_p": float(jb_p),
        "min": float(r.min()),
        "max": float(r.max()),
        "n_abs_z_gt4": n_tail4,
        "expected_abs_z_gt4_normal": expected_tail4,
    }


def max_drawdown(log_returns: np.ndarray) -> float:
    """Pire perte pic-creux (fraction négative) d'une suite de log-rendements."""
    eq = np.exp(np.cumsum(np.asarray(log_returns, dtype=float)))
    eq = np.concatenate([[1.0], eq])
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def drawdown_series(log_returns: pd.Series) -> pd.Series:
    eq = np.exp(log_returns.cumsum())
    return eq / np.maximum(eq.cummax(), 1.0) - 1.0


# ---------------------------------------------------------------------------
# Dépendance temporelle
# ---------------------------------------------------------------------------

def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    """Autocorrélation empirique ρ̂(k), k = 1..nlags (estimateur biaisé usuel)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    denom = np.dot(x, x)
    return np.array([np.dot(x[k:], x[:-k]) / denom for k in range(1, nlags + 1)])


def ljung_box(x: np.ndarray, lags: int) -> tuple[float, float]:
    """Q = n(n+2) Σ ρ̂(k)²/(n−k) ~ χ²(lags) sous l'hypothèse d'absence d'autocorrélation."""
    n = len(x)
    rho = acf(x, lags)
    q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, lags + 1)))
    return float(q), float(sst.chi2.sf(q, lags))


def variance_ratio(r: np.ndarray, q: int) -> tuple[float, float]:
    """Test de Lo & MacKinlay (1988) : VR(q) et statistique z* robuste à l'hétéroscédasticité.

    Sous une marche aléatoire, Var(r_t + … + r_{t−q+1}) = q·Var(r_t), donc VR(q) = 1.
    VR < 1 : retour à la moyenne ; VR > 1 : persistance (momentum).
    """
    r = np.asarray(r, dtype=float)
    T = r.size
    mu = r.mean()
    e = r - mu
    var1 = np.dot(e, e) / T
    sums = np.convolve(r, np.ones(q), mode="valid")  # sommes glissantes de q rendements
    varq = np.mean((sums - q * mu) ** 2) / q
    vr = varq / var1
    e2 = e ** 2
    denom = np.dot(e, e) ** 2
    theta = 0.0
    for j in range(1, q):
        delta_j = np.dot(e2[j:], e2[:-j]) / denom * T
        theta += (2 * (q - j) / q) ** 2 * delta_j
    z_star = (vr - 1) / np.sqrt(theta / T)
    return float(vr), float(z_star)


# ---------------------------------------------------------------------------
# Chaînes de Markov
# ---------------------------------------------------------------------------

def transition_matrix(states: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Comptes N[i, j] des transitions i → j et matrice stochastique P = N / N·1."""
    s = np.asarray(states, dtype=int)
    counts = np.zeros((k, k))
    np.add.at(counts, (s[:-1], s[1:]), 1)
    P = counts / counts.sum(axis=1, keepdims=True)
    return counts, P


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """π tel que πᵀ = πᵀP : vecteur propre de Pᵀ associé à la valeur propre 1."""
    w, v = np.linalg.eig(P.T)
    i = int(np.argmin(np.abs(w - 1.0)))
    pi = np.real(v[:, i])
    return pi / pi.sum()


def independence_chi2(counts: np.ndarray) -> tuple[float, float, int]:
    """Test χ² d'indépendance entre l'état d'aujourd'hui et celui de demain."""
    chi2, p, dof, _ = sst.chi2_contingency(counts, correction=False)
    return float(chi2), float(p), int(dof)


# ---------------------------------------------------------------------------
# Ratio de Sharpe et inférence
# ---------------------------------------------------------------------------

def sharpe(excess: np.ndarray, periods: int = 252) -> float:
    excess = np.asarray(excess, dtype=float)
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def probabilistic_sharpe(excess: np.ndarray, sr_benchmark_ann: float = 0.0,
                         periods: int = 252) -> float:
    """PSR de Bailey & López de Prado (2012) : P[SR vrai > SR*] corrigé de l'asymétrie
    et de l'épaisseur des queues. Calcul en fréquence quotidienne."""
    x = np.asarray(excess, dtype=float)
    n = x.size
    sr = x.mean() / x.std(ddof=1)
    sr_star = sr_benchmark_ann / np.sqrt(periods)
    g3 = sst.skew(x)
    g4 = sst.kurtosis(x, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(sst.norm.cdf((sr - sr_star) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max des SR de N essais sans talent] (Bailey & López de Prado, 2014)."""
    if n_trials <= 1:
        return 0.0
    a = sst.norm.ppf(1 - 1 / n_trials)
    b = sst.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b))


def deflated_sharpe(excess: np.ndarray, n_trials: int, var_sr_ann: float,
                    periods: int = 252) -> tuple[float, float]:
    """DSR = PSR évalué au seuil SR₀ = E[max SR] des N essais. Renvoie (DSR, SR₀ annualisé)."""
    sr0_ann = expected_max_sharpe(n_trials, var_sr_ann)
    return probabilistic_sharpe(excess, sr0_ann, periods), sr0_ann


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Indices du bootstrap stationnaire de Politis & Romano (1994).

    Des blocs de longueur géométrique (moyenne ``mean_block``) sont recollés :
    la dépendance courte (grappes de volatilité) est préservée dans chaque bloc.
    """
    p = 1.0 / mean_block
    restart = rng.random(n) < p
    restart[0] = True
    t = np.arange(n)
    block_start_t = np.maximum.accumulate(np.where(restart, t, 0))  # début du bloc courant
    starts = rng.integers(n, size=n)                                # origine tirée par bloc
    return (starts[block_start_t] + (t - block_start_t)) % n


def spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    return float(sst.spearmanr(x, y).statistic)


def required_days(sr_ann: float, alpha: float = 0.05, power: float = 0.80,
                  periods: int = 252) -> float:
    """Nombre de jours pour détecter un Sharpe annuel ``sr_ann`` (test bilatéral)."""
    sr_d = sr_ann / np.sqrt(periods)
    z = sst.norm.ppf(1 - alpha / 2) + sst.norm.ppf(power)
    return float((z / sr_d) ** 2)
