"""
kelly_sizer.py
==============
Critère de Kelly Fractionnel pour le sizing dynamique des positions.

AUDIT 2026-08 — AXE 3 : Sizing Kelly dynamique
------------------------------------------------
La version originale (méthode `get_lots`, conservée ci-dessous pour
compatibilité ascendante) n'était PAS un Kelly dynamique : c'est une table
de correspondance probabilité -> lots figée en dur (0.01/0.02/0.03), qui ne
réagit ni au ratio risque/récompense réel de la position (SL/TP ATR), ni à
l'edge statistique effectivement mesuré par le modèle. Deux signaux à 54.1%
et 59.9% de probabilité recevaient quasiment la même taille alors que leur
edge diffère du simple au triple.

La nouvelle méthode `get_dynamic_lots` calcule le Critère de Kelly
Fractionnel (Half-Kelly ou Quarter-Kelly) à partir de la probabilité
prédite ET du ratio Risk/Reward réellement utilisé (b = TP_mult / SL_mult,
généralement 2.0 avec le réglage ATR 1x/2x de ce projet) :

    f*          = p - (1 - p) / b        (fraction de Kelly plein, forme
                                            équivalente à (p*b - q)/b pour un
                                            pari binaire gain=b / perte=1)
    f_fraction  = f* × kelly_multiplier   (0.50 = Half-Kelly, 0.25 = Quarter-Kelly)
    exposition  = capital × f_fraction    (bornée à [0, exposition_max])

Le sizing n'augmente l'exposition que si p ≥ min_probability (58-60% par
défaut, conformément au cahier des charges) : en dessous, l'edge est jugé
trop incertain pour justifier de sortir du mode conservateur.
"""

import numpy as np
from typing import Optional, Tuple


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

    # Fractions Kelly standard (multiplicateur appliqué au Kelly plein f*)
    KELLY_MULTIPLIERS = {"full": 1.00, "half": 0.50, "quarter": 0.25}

    def __init__(
        self,
        capital: float = 1000.0,
        kelly_fraction: float = 0.25,
        confidence_threshold: float = 0.54,
        dynamic_min_probability: float = 0.58,
        dynamic_kelly_variant: str = "half",
        risk_reward_ratio: float = 2.0,
        lot_step: float = 0.01,
        max_lots: float = 0.10,
    ):
        self.capital = capital
        self.kelly_fraction = kelly_fraction
        self.confidence_threshold = confidence_threshold

        # --- Paramètres du sizing dynamique (Axe 3, audit 2026-08) ---
        # dynamic_min_probability : seuil (58-60% cahier des charges) en
        #   dessous duquel on n'augmente PAS l'exposition dynamiquement — on
        #   retombe alors sur le comportement conservateur (get_lots / CASH).
        # dynamic_kelly_variant   : "half" (0.50) ou "quarter" (0.25). Le
        #   Half-Kelly est utilisé par défaut car il n'est activé que sur des
        #   signaux déjà filtrés à haute confiance (p >= 58-60%) ; en dessous
        #   de ce seuil on n'utilise pas le Kelly dynamique du tout, donc le
        #   risque de sur-exposition sur un edge mal estimé est déjà limité
        #   par le filtre de confiance en amont.
        # risk_reward_ratio       : b = TP_multiplier / SL_multiplier (2.0
        #   avec le réglage ATR 1x SL / 2x TP par défaut de ce projet).
        # lot_step / max_lots     : granularité et plafond XTB (micro-lots).
        self.dynamic_min_probability = dynamic_min_probability
        if dynamic_kelly_variant not in self.KELLY_MULTIPLIERS:
            raise ValueError(
                f"dynamic_kelly_variant doit être parmi {list(self.KELLY_MULTIPLIERS)}, "
                f"reçu: {dynamic_kelly_variant!r}"
            )
        self.dynamic_kelly_variant = dynamic_kelly_variant
        self.risk_reward_ratio = risk_reward_ratio
        self.lot_step = lot_step
        self.max_lots = max_lots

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
    # Sizing Kelly DYNAMIQUE (Axe 3, audit 2026-08)
    # ------------------------------------------------------------------

    def get_kelly_fraction_dynamic(
        self,
        prob: float,
        risk_reward_ratio: Optional[float] = None,
    ) -> float:
        """
        Fraction de Kelly pleine f* pour un pari binaire (gain=b, perte=1).

        Formule : f* = p - (1 - p) / b
        (équivalente à f* = (p*b - q) / b avec q = 1-p, la forme classique
        du Critère de Kelly pour un pari à deux issues.)

        Parameters
        ----------
        prob : float
            Probabilité de hausse prédite par le modèle (0-1).
        risk_reward_ratio : float, optional
            b = TP_multiplier / SL_multiplier. Si None, utilise
            self.risk_reward_ratio (2.0 par défaut : SL=1xATR, TP=2xATR).

        Returns
        -------
        float
            Fraction de Kelly pleine, clampée à [0, 1]. Un edge négatif
            (p trop faible pour ce ratio R:R) retourne 0.0 (ne jamais parier
            un edge négatif, même fractionné).
        """
        b = risk_reward_ratio if risk_reward_ratio is not None else self.risk_reward_ratio
        if b <= 0:
            raise ValueError("risk_reward_ratio doit être strictement positif.")
        q = 1.0 - prob
        f_full = prob - q / b
        return float(np.clip(f_full, 0.0, 1.0))

    def get_dynamic_exposure_fraction(
        self,
        prob: float,
        risk_reward_ratio: Optional[float] = None,
        kelly_variant: Optional[str] = None,
    ) -> float:
        """
        Fraction du capital à exposer (Half-Kelly ou Quarter-Kelly),
        appliquée uniquement si `prob >= dynamic_min_probability`.

        Returns
        -------
        float
            Fraction de capital à exposer, dans [0, 1]. 0.0 si
            `prob < dynamic_min_probability` (edge jugé trop incertain pour
            sortir du mode conservateur).
        """
        if prob < self.dynamic_min_probability:
            return 0.0

        variant = kelly_variant or self.dynamic_kelly_variant
        multiplier = self.KELLY_MULTIPLIERS[variant]
        f_full = self.get_kelly_fraction_dynamic(prob, risk_reward_ratio)
        return float(f_full * multiplier)

    def get_dynamic_lots(
        self,
        prob: float,
        risk_reward_ratio: Optional[float] = None,
        kelly_variant: Optional[str] = None,
        fallback_to_fixed_table: bool = True,
    ) -> float:
        """
        Nombre de micro-lots XTB via Kelly Fractionnel dynamique.

        Comportement :
          - prob < confidence_threshold           -> 0.00 (CASH)
          - confidence_threshold <= prob < dynamic_min_probability
                -> repli sur la table fixe `get_lots()` si
                   `fallback_to_fixed_table=True` (comportement conservateur
                   identique à l'ancien système sur les signaux "moyens"),
                   sinon 0.00.
          - prob >= dynamic_min_probability (58-60% par défaut)
                -> sizing Kelly dynamique : exposition = capital x fraction
                   Kelly, convertie en micro-lots (arrondi au lot_step
                   inférieur, plafonné à max_lots).

        Returns
        -------
        float
            Nombre de micro-lots (multiple de `lot_step`, borné à
            [0, max_lots]).
        """
        if prob < self.confidence_threshold:
            return 0.00

        if prob < self.dynamic_min_probability:
            return self.get_lots(prob) if fallback_to_fixed_table else 0.00

        fraction = self.get_dynamic_exposure_fraction(prob, risk_reward_ratio, kelly_variant)
        exposure_eur = fraction * self.capital

        # Conversion exposition EUR -> micro-lots XTB. Le contrat exact
        # (valeur point / lot) dépend de l'instrument ; en l'absence de cette
        # donnée en amont, on utilise la même convention que le reste du
        # projet (exposition = lots x capital, cf. daily_signal_xtb.py /
        # PaperBroker) pour rester cohérent avec le sizing fixe existant.
        lots_raw = exposure_eur / self.capital if self.capital > 0 else 0.0

        # Arrondi au pas de lot inférieur (on ne sur-expose jamais par
        # arrondi), puis clamp à [lot_step, max_lots].
        lots = np.floor(lots_raw / self.lot_step) * self.lot_step
        lots = float(np.clip(lots, self.lot_step, self.max_lots))
        return round(lots, 2)

    def get_dynamic_leverage_str(self, prob: float, risk_reward_ratio: Optional[float] = None) -> str:
        """Levier lisible pour le sizing dynamique (ex: 'Kelly 1:2.3')."""
        lots = self.get_dynamic_lots(prob, risk_reward_ratio)
        if lots == 0.0:
            return "CASH"
        leverage_x = lots / self.lot_step
        return f"Kelly 1:{leverage_x:.1f}"

    def full_report_dynamic(
        self,
        prob: float,
        risk_reward_ratio: Optional[float] = None,
        kelly_variant: Optional[str] = None,
    ) -> dict:
        """
        Rapport complet du sizing Kelly dynamique pour une probabilité donnée.

        Combine le verdict, la fraction de Kelly plein, la fraction
        fractionnée réellement appliquée (Half/Quarter), le nombre de
        micro-lots et l'exposition EUR résultante — utilisé par le tableau
        de bord (`live_signal_high_pnl.py`, Axe 4 de l'audit).
        """
        variant = kelly_variant or self.dynamic_kelly_variant
        b = risk_reward_ratio if risk_reward_ratio is not None else self.risk_reward_ratio

        f_full = self.get_kelly_fraction_dynamic(prob, b)
        f_applied = self.get_dynamic_exposure_fraction(prob, b, variant)
        lots = self.get_dynamic_lots(prob, b, variant)
        is_dynamic_active = prob >= self.dynamic_min_probability

        return {
            "probability":        round(prob * 100, 2),
            "verdict":            self.get_verdict(prob),
            "risk_reward_ratio":  b,
            "kelly_variant":      variant if is_dynamic_active else "table-fixe",
            "kelly_full_fraction":       round(f_full, 4),
            "kelly_applied_fraction":    round(f_applied, 4),
            "dynamic_sizing_active": is_dynamic_active,
            "lots":               lots,
            "exposure_eur":       round(f_applied * self.capital, 2) if is_dynamic_active else round(lots * self.capital, 2),
            "dynamic_min_probability": self.dynamic_min_probability,
        }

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
