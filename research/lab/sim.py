"""Simulations : marche aléatoire, mouvement brownien, GBM, Kelly, barrières.

Référence mathématique : Rao & Jelvis (2023), *Foundations of Reinforcement
Learning with Applications in Finance*, annexe C (calcul stochastique) et
chapitres 7–8 (utilité, problème de Merton).
"""

from __future__ import annotations

import numpy as np


def scaled_random_walk(n: int, horizon: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """z⁽ⁿ⁾_t = Z_{nt}/√n (annexe C.2) : marche ±1 accélérée n fois et réduite de √n."""
    steps = int(n * horizon)
    y = rng.choice([-1.0, 1.0], size=steps)
    z = np.concatenate([[0.0], np.cumsum(y)]) / np.sqrt(n)
    t = np.arange(steps + 1) / n
    return t, z


def gbm_log_paths(mu: float, sigma: float, n_steps: int, n_paths: int,
                  dt: float, rng: np.random.Generator) -> np.ndarray:
    """Log-incréments exacts d'un GBM dS = μS dt + σS dz (annexe C.7) :

    d(log S) = (μ − σ²/2) dt + σ dz   (lemme d'Itô appliqué à log S).
    Renvoie une matrice (n_paths, n_steps) de log-rendements.
    """
    z = rng.standard_normal((n_paths, n_steps))
    return (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z


def kelly_growth_discrete(f: np.ndarray, p: float, b: float) -> np.ndarray:
    """g(f) = p·ln(1 + b f) + (1 − p)·ln(1 − f) : croissance log par pari (Kelly, 1956)."""
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return p * np.log1p(b * f) + (1 - p) * np.log1p(-f)


def kelly_fraction_discrete(p: float, b: float) -> float:
    """f* = p − (1 − p)/b, maximiseur de g(f)."""
    return p - (1 - p) / b


def merton_growth(pi: np.ndarray, mu: float, r: float, sigma: float) -> np.ndarray:
    """Croissance de log W pour une fraction constante π (Rao & Jelvis §7.8) :

    E[d log W]/dt = r + π(μ − r) − π²σ²/2.
    """
    pi = np.asarray(pi, dtype=float)
    return r + pi * (mu - r) - 0.5 * pi ** 2 * sigma ** 2


def merton_fraction(mu: float, r: float, sigma: float, gamma: float = 1.0) -> float:
    """π* = (μ − r)/(γσ²) ; γ = 1 (utilité log) donne la fraction de Kelly."""
    return (mu - r) / (gamma * sigma ** 2)


def barrier_hit_probability(up: float, down: float, nu: float, sigma2: float) -> float:
    """P(atteindre +up avant −down) pour un brownien X_t = ν t + σ z_t partant de 0.

    Fonction d'échelle s(x) = exp(−2νx/σ²) : P = (s(0) − s(−d)) / (s(u) − s(−d)).
    Sans dérive (ν = 0, martingale) on retrouve le théorème d'arrêt : P = d/(u + d).
    """
    if abs(nu) < 1e-15:
        return down / (up + down)
    k = 2 * nu / sigma2
    return float((1 - np.exp(k * down)) / (np.exp(-k * up) - np.exp(k * down)))
