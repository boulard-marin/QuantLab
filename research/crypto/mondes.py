"""Essayer la procédure sur un marché inventé où l'on SAIT qu'il n'y a rien à trouver."""

from __future__ import annotations

import numpy as np

from research.crypto import dependance, long_court


def monde_capm(n_jours: int, n_actifs: int, sharpe_marche: float,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rendements = bêta × marché + bruit. Seul le bêta est rémunéré : aucun autre effet."""
    betas = rng.uniform(0.5, 1.5, n_actifs)
    vol_marche, vol_propre = 0.035, 0.04
    derive = sharpe_marche * vol_marche / np.sqrt(365)
    marche = rng.normal(derive, vol_marche, n_jours)
    bruit = rng.normal(0, vol_propre, (n_jours, n_actifs))
    return marche[:, None] * betas + bruit, betas


def taux_de_fausses_alertes(sharpe_marche: float, repliques: int, graine: int,
                            n_jours: int = 1400, n_actifs: int = 28) -> float:
    """Part des mondes vides où un signal lié au bêta serait déclaré « découvert » à 5 %."""
    rng = np.random.default_rng(graine)
    alertes = 0
    for _ in range(repliques):
        r, betas = monde_capm(n_jours, n_actifs, sharpe_marche, rng)
        w = long_court.poids_de_rang(betas)
        e = r - r.mean(axis=1, keepdims=True)
        ic = (e @ w) / (np.linalg.norm(w) * np.linalg.norm(e, axis=1))
        alertes += ic.mean() / dependance.erreur_type_hac(ic, 10) > 1.645
    return alertes / repliques
