"""Plancher de détection : le plus petit effet que N observations savent montrer."""

from __future__ import annotations

import math

from scipy import stats


def z_total(alpha: float = 0.05, puissance: float = 0.80, n_tests: int = 1) -> float:
    """z_α + z_β, unilatéral, avec correction de Bonferroni pour `n_tests` essais."""
    return float(stats.norm.ppf(1 - alpha / n_tests) + stats.norm.ppf(puissance))


def plancher(n_jours: int, largeur: float = 1.0, n_tests: int = 1) -> float:
    """z / √(N·B) : corrélation minimale détectable à 80 % de puissance."""
    return z_total(n_tests=n_tests) / math.sqrt(n_jours * largeur)


def requis(seuil: float, n_jours: int, largeur: float = 1.0, n_tests: int = 1) -> float:
    """Pour prouver la rentabilité, il faut dépasser le seuil ET le bruit de mesure."""
    return seuil + plancher(n_jours, largeur, n_tests)


def annees_requises(ratio_information: float) -> float:
    """(z/IR)² : années nécessaires pour établir un ratio d'information annuel."""
    return (z_total() / ratio_information) ** 2


def risque_de_fausse_decouverte(n_essais: int, alpha: float = 0.05) -> float:
    """1 − (1−α)^n : au moins un faux positif après n essais indépendants."""
    return 1.0 - (1.0 - alpha) ** n_essais
