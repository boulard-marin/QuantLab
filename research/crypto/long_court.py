"""Portefeuille long-court par rangs, et l'identité qui relie prévision et gain."""

from __future__ import annotations

import numpy as np


def poids_de_rang(signal: np.ndarray) -> np.ndarray:
    """1 $ à l'achat, 1 $ à la vente ; poids proportionnels au rang centré du signal."""
    rang = np.argsort(np.argsort(signal)).astype(float)
    w = rang - rang.mean()
    return 2.0 * w / np.abs(w).sum()


def ic_transversal(poids: np.ndarray, rendements: np.ndarray) -> float:
    """Corrélation entre les poids de la veille et les rendements du jour."""
    e = rendements - rendements.mean()
    return float(poids @ e / (np.linalg.norm(poids) * np.linalg.norm(e)))


def decomposer(poids: np.ndarray, rendements: np.ndarray) -> tuple[float, float, float]:
    """(gain, IC, M) avec gain = IC × M exactement, M = ‖w‖·‖R − R̄‖."""
    e = rendements - rendements.mean()
    m = float(np.linalg.norm(poids) * np.linalg.norm(e))
    return float(poids @ rendements), ic_transversal(poids, rendements), m


def rotation(poids_hier: np.ndarray, poids_aujourdhui: np.ndarray) -> float:
    """Σ|Δw| : notionnel échangé, donc base des frais."""
    return float(np.abs(poids_aujourdhui - poids_hier).sum())


def portefeuille_chevauchant(poids: np.ndarray, detention: int) -> np.ndarray:
    """Moyenne des `detention` derniers portefeuilles : on n'en renouvelle qu'une part par jour."""
    return np.stack([poids[max(0, t - detention + 1): t + 1].mean(axis=0)
                     for t in range(len(poids))])
