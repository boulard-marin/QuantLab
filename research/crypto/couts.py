"""Seuil de rentabilité : la prévision minimale qui paie ses propres frais."""

from __future__ import annotations

import math

KAPPA_GAUSSIEN = math.sqrt(2.0 / math.pi)   # E|f| / écart-type(f) pour une prévision gaussienne


def seuil_un_actif(cout_par_cote: float, q: float, sigma: float,
                   kappa: float = KAPPA_GAUSSIEN) -> float:
    """ρ* = 2cq / (κσ) : corrélation sous laquelle un signal ±1 perd de l'argent.

    `q` est la probabilité que la position s'inverse d'un jour à l'autre.
    """
    if cout_par_cote < 0 or not 0 <= q <= 1 or sigma <= 0 or kappa <= 0:
        raise ValueError("paramètres sans signification économique")
    return 2.0 * cout_par_cote * q / (kappa * sigma)


def frequence_inversion(phi: float) -> float:
    """q = arccos(φ)/π pour une prévision gaussienne AR(1) d'autocorrélation φ."""
    return math.acos(phi) / math.pi


def seuil_long_court(cout_par_cote: float, rotation: float, multiplicateur: float) -> float:
    """IC* = c·τ / E[M] : corrélation transversale sous laquelle un long-court perd."""
    if cout_par_cote < 0 or rotation < 0 or multiplicateur <= 0:
        raise ValueError("paramètres sans signification économique")
    return cout_par_cote * rotation / multiplicateur
