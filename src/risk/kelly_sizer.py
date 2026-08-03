"""
kelly_sizer.py
==============
Critère de Kelly Fractionnel (Quarter-Kelly) pour le sizing dynamique.

Mapping probabilité XGBoost → micro-lots XTB
-------------------------------------------
  54% ≤ p < 57%  →  0.01 lot  (Levier 1:1,  exposition 1× capital)
  57% ≤ p < 60%  →  0.02 lots (Levier 1:2,  exposition 2× capital)
  p  ≥ 60%       →  0.03 lots (Levier 1:3,  exposition 3× capital)
  p  < 54%       →  0.00 lot  (CASH — en dessous du seuil de confiance)

Pourquoi Quarter-Kelly ?
-----------------------
Kelly complet = f = (p × b - q) / b  (b = ratio gain/perte)
Ce fraction maximise la croissance géométrique du capital à long terme.
En pratique, on applique f/4 (Quarter-Kelly) pour réduire la variance
et éviter les drawdowns excessifs liés aux erreurs d'estimation.
"""

import numpy as np
from typing import Tuple


class KellyPositionSizer:
    """
    Sizing dynamique des positions via le Critère de Kelly Fractionnel.

    Parameters
    ----------
    capital : float
        Capital disponible en euros (défaut: 1000€ pour micro-lots XTB).
    kelly_fraction : float
        Fraction de Kelly appliquée (défaut: 0.25 = Quarter-Kelly).
    confidence_threshold : float
        Seuil minimum de probabilité pour trader (défaut: 0.54).

    Attributes
    ----------
    LOT_TABLE : list of tuples
        Mapping (prob_min, prob_max, n_lots) selon le cahier des charges.
    """

    # Mapping fixe probabilité → micro-lots (cahier des charges exact)
    LOT_TABLE = [
        (0.60, 1.00, 0.03),   # p ≥ 60% → 0.03 lots (Levier 1:3)
        (0.57, 0.60, 0.02),   # 57–59%  → 0.02 lots (Levier 1:2)
        (0.54, 0.57, 0.01),   # 54–56%  → 0.01 lot  (Levier 1:1)
    ]

    def __init__(
        self,
        capital: float = 1000.0,
        kelly_fraction: float = 0.25,
        confidence_threshold: float = 0.54,
    ):
        self.capital = capital
        self.kelly_fraction = kelly_fraction
        self.confidence_threshold = confidence_threshold

    # ------------------------------------------------------------------
    # Méthode principale : nombre de micro-lots
    # ------------------------------------------------------------------

    def get_lots(self, prob: float) -> float:
        """
        Retourne le nombre de micro-lots XTB selon la probabilité XGBoost.

        Parameters
        ----------
        prob : float
            Probabilité de hausse prédite par XGBoost (entre 0 et 1).

        Returns
        -------
        float
            Nombre de micro-lots à ouvrir (0.01, 0.02, 0.03 ou 0.00).
        """
        if prob < self.confidence_threshold:
            return 0.00  # En dessous du seuil → CASH, aucune position

        for prob_min, prob_max, lots in self.LOT_TABLE:
            if prob_min <= prob < prob_max:
                return lots

        # p ≥ 1.00 → sécurité (ne devrait pas arriver)
        return 0.03

    def get_leverage(self, prob: float) -> str:
        """Retourne le levier sous forme lisible (ex: '1:2')."""
        lots = self.get_lots(prob)
        mapping = {0.00: "CASH", 0.01: "1:1", 0.02: "1:2", 0.03: "1:3"}
        return mapping.get(lots, "N/A")

    def get_verdict(self, prob: float) -> str:
        """Retourne 'BUY' ou 'CASH' selon la probabilité."""
        return "BUY" if prob >= self.confidence_threshold else "CASH"

    # ------------------------------------------------------------------
    # Kelly théorique (pour diagnostique)
    # ------------------------------------------------------------------

    def get_kelly_fraction_theoretical(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
    ) -> float:
        """
        Calcule la fraction de Kelly complète (théorique, pour analyse).

        Formule : f = (p × b - q) / b
        Où :
            p = taux de succès (win_rate)
            q = taux d'échec (1 - win_rate)
            b = ratio gain moyen / perte moyenne (avg_win / avg_loss)

        Parameters
        ----------
        win_rate : float
            Taux de succès observé (entre 0 et 1).
        avg_win : float
            Gain moyen en % (ex: 0.012 = 1.2%).
        avg_loss : float
            Perte moyenne en % (valeur positive, ex: 0.008 = 0.8%).

        Returns
        -------
        float
            Fraction de Kelly (entre 0 et 1, ou négatif si edge < 0).
        """
        if avg_loss == 0:
            return 0.0
        b = avg_win / avg_loss
        p = win_rate
        q = 1.0 - win_rate
        kelly_full = (p * b - q) / b
        return round(kelly_full, 4)

    def get_quarter_kelly(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
    ) -> float:
        """Quarter-Kelly = Kelly complet / 4 (plus conservateur)."""
        return round(
            self.get_kelly_fraction_theoretical(win_rate, avg_win, avg_loss)
            * self.kelly_fraction,
            4,
        )

    # ------------------------------------------------------------------
    # Rapport complet
    # ------------------------------------------------------------------

    def full_report(self, prob: float) -> dict:
        """
        Retourne un dictionnaire complet du sizing pour une probabilité donnée.

        Parameters
        ----------
        prob : float
            Probabilité XGBoost de hausse.

        Returns
        -------
        dict
        """
        lots = self.get_lots(prob)
        return {
            "probability":  round(prob * 100, 2),
            "verdict":      self.get_verdict(prob),
            "lots":         lots,
            "leverage":     self.get_leverage(prob),
            "exposure_eur": round(lots * self.capital, 2) if lots > 0 else 0.0,
            "kelly_fraction": self.kelly_fraction,
            "confidence_threshold": self.confidence_threshold,
        }
