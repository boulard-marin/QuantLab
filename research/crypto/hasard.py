"""Le bon adversaire : un signal tiré au sort, aussi investi et aussi actif que la stratégie."""

from __future__ import annotations

import numpy as np


def signal_aleatoire_apparie(n: int, exposition: float, rotation: float,
                             rng: np.random.Generator) -> np.ndarray:
    """Chaîne de Markov 0/1 de même exposition `e` et de même rotation `τ`.

    Impossible si τ > 2·min(e, 1−e) : on refuse, plutôt que de rendre un faux témoin.
    """
    if not 0 < exposition < 1:
        raise ValueError("exposition strictement entre 0 et 1")
    if not 0 <= rotation <= 2 * min(exposition, 1 - exposition):
        raise ValueError("aucun signal ne peut avoir cette exposition et cette rotation")
    sortie = rotation / (2 * exposition)
    entree = rotation / (2 * (1 - exposition))
    tirages = rng.random(n)
    s = np.empty(n)
    s[0] = float(rng.random() < exposition)
    for t in range(1, n):
        s[t] = float(tirages[t] >= sortie) if s[t - 1] else float(tirages[t] < entree)
    return s


def p_valeur(observe: float, nul: np.ndarray) -> float:
    """Part des tirages au moins aussi bons, avec le +1 qui interdit p = 0."""
    return (1 + int(np.sum(nul >= observe))) / (len(nul) + 1)
