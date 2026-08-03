"""
atr_risk_manager.py
====================
Gestion des niveaux de sortie (Stop-Loss / Take-Profit) basés sur l'ATR.

Logique Risk/Reward
-------------------
  Stop-Loss   = Prix_entrée - 1.0 × ATR_14   (risque 1R)
  Take-Profit = Prix_entrée + 2.0 × ATR_14   (gain 2R)

  Ratio R:R = 1:2 → nécessite un Win Rate > 33.3% pour être rentable.
  Avec un Win Rate cible de 54-60% (XGBoost), le ratio est très favorable.

Note : Cet ATR est brut (en points de prix), PAS normalisé par le Close.
L'ATR_14_norm du module features est normalisé (pour les features ML).
"""

import numpy as np
import pandas as pd
from typing import Tuple


class ATRRiskManager:
    """
    Calcule les niveaux Stop-Loss et Take-Profit basés sur l'ATR 14.

    Parameters
    ----------
    sl_multiplier : float
        Multiplicateur ATR pour le Stop-Loss (défaut: 1.0 → SL = -1× ATR).
    tp_multiplier : float
        Multiplicateur ATR pour le Take-Profit (défaut: 2.0 → TP = +2× ATR).
    period : int
        Période de l'ATR (défaut: 14 jours).

    Examples
    --------
    >>> atr_mgr = ATRRiskManager(sl_multiplier=1.0, tp_multiplier=2.0)
    >>> df = pd.read_csv("data/raw/nasdaq100_historical.csv", ...)
    >>> atr_val = atr_mgr.compute_atr(df)
    >>> sl, tp = atr_mgr.get_levels(close=19_500.0, atr_raw=atr_val.iloc[-1])
    >>> print(f"SL: {sl:.2f}  TP: {tp:.2f}")
    """

    def __init__(
        self,
        sl_multiplier: float = 1.0,
        tp_multiplier: float = 2.0,
        period: int = 14,
    ):
        self.sl_multiplier = sl_multiplier
        self.tp_multiplier = tp_multiplier
        self.period = period

    # ------------------------------------------------------------------
    # Calcul ATR brut (en valeur absolue de prix)
    # ------------------------------------------------------------------

    def compute_atr(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule l'ATR brut (en points) sur `period` barres.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame avec colonnes ['High', 'Low', 'Close'].

        Returns
        -------
        pd.Series
            ATR brut (non normalisé) en valeur absolue de prix.
        """
        high_low = df["High"] - df["Low"]
        high_prev_close = (df["High"] - df["Close"].shift(1)).abs()
        low_prev_close  = (df["Low"]  - df["Close"].shift(1)).abs()

        true_range = pd.concat(
            [high_low, high_prev_close, low_prev_close], axis=1
        ).max(axis=1)

        # EWM (identique à la formule Wilder) — cohérent avec feature_engineering.py
        atr = true_range.ewm(span=self.period, adjust=False).mean()
        atr.name = f"ATR_{self.period}"
        return atr

    # ------------------------------------------------------------------
    # Niveaux SL / TP
    # ------------------------------------------------------------------

    def get_levels(
        self, close: float, atr_raw: float
    ) -> Tuple[float, float]:
        """
        Retourne les niveaux Stop-Loss et Take-Profit pour un BUY.

        Parameters
        ----------
        close : float
            Prix de clôture / prix d'entrée de la position.
        atr_raw : float
            Valeur ATR brute (en points de prix).

        Returns
        -------
        Tuple[float, float]
            (stop_loss, take_profit) en valeur absolue de prix.
        """
        stop_loss   = close - self.sl_multiplier * atr_raw
        take_profit = close + self.tp_multiplier * atr_raw
        return round(stop_loss, 2), round(take_profit, 2)

    def get_risk_points(self, atr_raw: float) -> float:
        """Risque en points (1R = sl_multiplier × ATR)."""
        return round(self.sl_multiplier * atr_raw, 2)

    def get_reward_points(self, atr_raw: float) -> float:
        """Gain potentiel en points (2R = tp_multiplier × ATR)."""
        return round(self.tp_multiplier * atr_raw, 2)

    # ------------------------------------------------------------------
    # Rapport niveau complet
    # ------------------------------------------------------------------

    def full_report(
        self, close: float, atr_raw: float, asset_name: str = "NASDAQ 100"
    ) -> dict:
        """
        Retourne un dictionnaire complet des niveaux de risque.

        Parameters
        ----------
        close : float
            Prix d'entrée.
        atr_raw : float
            ATR brut en points.
        asset_name : str
            Nom de l'actif pour l'affichage.

        Returns
        -------
        dict
        """
        sl, tp = self.get_levels(close, atr_raw)
        risk_pts   = self.get_risk_points(atr_raw)
        reward_pts = self.get_reward_points(atr_raw)

        return {
            "asset":            asset_name,
            "entry_price":      round(close, 2),
            "atr_14_raw":       round(atr_raw, 2),
            "stop_loss":        sl,
            "take_profit":      tp,
            "risk_points":      risk_pts,
            "reward_points":    reward_pts,
            "risk_reward_ratio": f"1:{self.tp_multiplier / self.sl_multiplier:.1f}",
            "sl_pct":           round(-risk_pts / close * 100, 3),
            "tp_pct":           round(reward_pts / close * 100, 3),
        }
