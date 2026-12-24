"""Mesurer une moyenne quand les observations se ressemblent d'un jour à l'autre."""

from __future__ import annotations

import numpy as np


def erreur_type_hac(x: np.ndarray, retards: int) -> float:
    """Erreur-type de Newey-West d'une moyenne, poids de Bartlett."""
    e = np.asarray(x, float) - np.mean(x)
    n = len(e)
    s = float(e @ e)
    for j in range(1, retards + 1):
        s += 2.0 * (1.0 - j / (retards + 1.0)) * float(e[j:] @ e[:-j])
    return float(np.sqrt(s) / n)


def bootstrap_par_blocs(x: np.ndarray, bloc: int, tirages: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Moyennes rééchantillonnées par blocs mobiles : la mémoire courte est conservée."""
    x = np.asarray(x, float)
    n, k = len(x), int(np.ceil(len(x) / bloc))
    debuts = rng.integers(0, n - bloc + 1, size=(tirages, k))
    indices = (debuts[:, :, None] + np.arange(bloc)).reshape(tirages, -1)[:, :n]
    return x[indices].mean(axis=1)


def variance_long_terme_ar1(phi: float) -> float:
    """(1+φ)/(1−φ) : facteur de gonflement de la variance d'une moyenne AR(1)."""
    return (1.0 + phi) / (1.0 - phi)


def observations_effectives(n: int, facteur: float) -> float:
    """N / facteur : ce que valent n jours quand la série se répète."""
    return n / facteur
