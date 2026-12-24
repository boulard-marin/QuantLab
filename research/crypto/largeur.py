"""Largeur effective : combien de paris vraiment différents dans un panneau d'actifs ?"""

from __future__ import annotations

import numpy as np


def largeur_equicorrelee(n: int, rho: float) -> float:
    """B_eff = B / (1 + (B−1)ρ). Vingt actifs corrélés à 0,3 n'en valent que trois."""
    return n / (1.0 + (n - 1) * rho)


def largeur_commune(correlations: np.ndarray) -> float:
    """B² / Σ R : un même signal joué sur tous les actifs."""
    return correlations.shape[0] ** 2 / float(correlations.sum())


def largeur_specifique(correlations_residuelles: np.ndarray) -> float:
    """B² / Σ R² : des signaux propres à chaque actif, une fois le marché retiré."""
    r = correlations_residuelles
    return r.shape[0] ** 2 / float((r ** 2).sum())


def largeur_portefeuille(poids: np.ndarray, covariance: np.ndarray) -> float:
    """tr Σ / E[u'Σu], u = w/‖w‖ : largeur du portefeuille réellement tenu.

    `poids` a la forme (jours, actifs). Rien n'est centré dans le temps : centrer
    effacerait la part stable d'un pari persistant et surestimerait la largeur.
    """
    u = poids / np.linalg.norm(poids, axis=1, keepdims=True)
    return float(np.trace(covariance) / np.einsum("ti,ij,tj->t", u, covariance, u).mean())
