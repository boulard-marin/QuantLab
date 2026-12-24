"""Décision séquentielle en miniature : valeur, contrôle, exécution d'un ordre, utilité."""

from __future__ import annotations

import numpy as np


def valeur_exacte(P: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    """V = (I − γP)⁻¹ R : valeur d'un processus de Markov à récompense, sans itération."""
    return np.linalg.solve(np.eye(len(R)) - gamma * P, R)


def iteration_de_valeur(P: np.ndarray, R: np.ndarray, gamma: float,
                        tolerance: float = 1e-10) -> tuple[np.ndarray, np.ndarray, int]:
    """V ← max_a {R(s,a) + γ Σ P(s'|s,a) V(s')}. `P` : (actions, états, états).

    On s'arrête quand la borne de Banach γ/(1−γ)·‖ΔV‖ garantit l'erreur demandée.
    """
    if not 0 <= gamma < 1:
        raise ValueError("la convergence exige γ < 1")
    V, tours = np.zeros(P.shape[1]), 0
    while True:
        Q = R.T + gamma * np.einsum("ast,t->as", P, V)
        nouveau, tours = Q.max(axis=0), tours + 1
        if gamma / (1 - gamma) * np.abs(nouveau - V).max() < tolerance:
            return nouveau, Q.argmax(axis=0), tours
        V = nouveau


def vendre_en_plusieurs_fois(quantite: int, periodes: int, impact_temporaire: float,
                             impact_permanent: float) -> tuple[list[int], float]:
    """Découpage optimal d'une vente, par induction rétrograde.

    Vendre n titres coûte `impact_temporaire·n²` tout de suite, et abaisse de
    `impact_permanent·n` le prix de tout ce qui reste à vendre.
    """
    cout = np.array([impact_temporaire * r ** 2 for r in range(quantite + 1)], float)
    choix = [np.arange(quantite + 1)]                    # dernier pas : on solde tout
    for _ in range(periodes - 1):
        suivant, cout, action = cout, np.empty(quantite + 1), np.empty(quantite + 1, int)
        for reste in range(quantite + 1):
            n = np.arange(reste + 1)
            total = impact_temporaire * n ** 2 + impact_permanent * n * (reste - n) + suivant[reste - n]
            action[reste], cout[reste] = int(total.argmin()), float(total.min())
        choix.append(action)
    plan, reste = [], quantite
    for action in reversed(choix):
        plan.append(int(action[reste]))
        reste -= plan[-1]
    return plan, float(cout[quantite])


def equivalent_certain_cara(mu: float, sigma: float, aversion: float) -> float:
    """x_CE = μ − aσ²/2 : montant sûr qui vaut un gain gaussien, pour une aversion `a`."""
    return mu - aversion * sigma ** 2 / 2
