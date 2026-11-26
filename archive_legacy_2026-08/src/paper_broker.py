"""
paper_broker.py
===============
Broker fictif (Paper Trading) — QuantLab.

Simule un portefeuille virtuel 100% autonome sur le NASDAQ 100.
Persistance JSON dans data/paper_portfolio.json.

LOGIQUE MÉTIER
--------------
  Capital initial  : 1 000 €
  Levier XTB       : 1:2 (Exposition = Capital × 2 = 2 000 €)
  PnL par trade    : (ΔPrix / Prix_entrée) × Exposition_EUR
  Position         : une seule à la fois (LONG uniquement)

  Règles de gestion :
  ┌──────────────────────────────────────────────────────────┐
  │ Signal BUY  + aucune position → Ouvrir LONG              │
  │ Signal BUY  + position ouverte → Maintenir (hold)        │
  │ Signal CASH + position ouverte → Clôturer au Close       │
  │ SL touché pendant la journée   → Clôturer au SL          │
  │ TP touché pendant la journée   → Clôturer au TP          │
  └──────────────────────────────────────────────────────────┘
"""

import json
import os
from pathlib import Path
from datetime import datetime
from typing import Optional


# ---------------------------------------------------------------------------
# Chemin par défaut
# ---------------------------------------------------------------------------
_PROJECT_ROOT   = Path(__file__).resolve().parent.parent
PORTFOLIO_PATH  = _PROJECT_ROOT / "data" / "paper_portfolio.json"

# Statuts de clôture
CLOSE_SIGNAL  = "SIGNAL_CASH"
CLOSE_SL      = "STOP_LOSS"
CLOSE_TP      = "TAKE_PROFIT"


# ---------------------------------------------------------------------------
# Classe principale
# ---------------------------------------------------------------------------

class PaperBroker:
    """
    Broker fictif de Paper Trading pour le NASDAQ 100.

    Parameters
    ----------
    portfolio_path : Path | str
        Chemin vers le fichier JSON de persistance.
    initial_capital : float
        Capital de départ (défaut: 1 000 €).
    leverage : float
        Multiplicateur d'exposition (défaut: 2.0 → Levier 1:2).
    """

    def __init__(
        self,
        portfolio_path: Path = PORTFOLIO_PATH,
        initial_capital: float = 1_000.0,
        leverage: float = 2.0,
    ):
        self.portfolio_path  = Path(portfolio_path)
        self.initial_capital = initial_capital
        self.leverage        = leverage
        self.portfolio       = self._load_or_init()

    # ------------------------------------------------------------------
    # Persistance JSON
    # ------------------------------------------------------------------

    def _load_or_init(self) -> dict:
        """Charge le portefeuille depuis le JSON ou l'initialise."""
        self.portfolio_path.parent.mkdir(parents=True, exist_ok=True)

        if self.portfolio_path.exists():
            with open(self.portfolio_path, "r", encoding="utf-8") as f:
                return json.load(f)

        # Premier lancement → création du portefeuille vierge
        portfolio = {
            "initial_capital":  self.initial_capital,
            "capital":          self.initial_capital,
            "leverage":         self.leverage,
            "created_at":       datetime.now().strftime("%Y-%m-%d %H:%M"),
            "last_updated":     datetime.now().strftime("%Y-%m-%d %H:%M"),
            "position":         None,
            "trades":           [],
            "stats": {
                "total_trades":   0,
                "winning_trades": 0,
                "losing_trades":  0,
                "total_pnl_eur":  0.0,
            },
        }
        self._save(portfolio)
        return portfolio

    def _save(self, portfolio: Optional[dict] = None) -> None:
        """Sauvegarde le portefeuille en JSON (indenté)."""
        p = portfolio or self.portfolio
        p["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(self.portfolio_path, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Gestion de position
    # ------------------------------------------------------------------

    def open_position(
        self,
        date: str,
        entry_price: float,
        sl: float,
        tp: float,
        prob: float,
        lots: float,
        symbol: str = "QQQ",
        exposure_eur: Optional[float] = None,
    ) -> dict:
        """
        Ouvre une position LONG.

        BUGFIX (audit 2026-08, Axe 3) : avant cette version, l'exposition
        était TOUJOURS `capital_actuel x leverage`, quel que soit `lots`
        (le paramètre Kelly n'était stocké que comme métadonnée d'affichage
        et n'affectait jamais le PnL simulé). Le paper trading ne reflétait
        donc jamais le sizing Kelly annoncé dans le tableau de bord. On
        accepte maintenant une `exposure_eur` explicite (calculée en amont
        par KellyPositionSizer.full_report_dynamic) ; à défaut, on retombe
        sur l'ancien comportement `capital x leverage` pour compatibilité
        ascendante avec les appelants qui ne la fournissent pas encore.

        Parameters
        ----------
        date         : str   — Date d'entrée (YYYY-MM-DD).
        entry_price  : float — Prix de clôture.
        sl           : float — Stop-Loss.
        tp           : float — Take-Profit.
        prob         : float — Probabilité XGBoost (0–1).
        lots         : float — Micro-lots Kelly (métadonnée d'affichage).
        symbol       : str   — Actif tradé (ex: 'QQQ').
        exposure_eur : float, optional — Exposition réelle en EUR, calculée
                       par le sizing Kelly dynamique. Si None, retombe sur
                       capital_actuel x leverage (ancien comportement).
        """
        if self.portfolio["position"] is not None:
            return {"action": "HOLD", "reason": "Position déjà ouverte"}

        if exposure_eur is not None:
            exposure = round(max(0.0, exposure_eur), 2)
        else:
            exposure = round(self.portfolio["capital"] * self.leverage, 2)

        position = {
            "symbol":        symbol,
            "entry_date":    date,
            "entry_price":   entry_price,
            "sl":            sl,
            "tp":            tp,
            "exposure_eur":  exposure,
            "lots_kelly":    lots,
            "prob_entry":    round(prob * 100, 2),
            "leverage":      self.leverage,
        }
        self.portfolio["position"] = position
        self._save()

        return {"action": "OPEN", "position": position}

    def close_position(
        self,
        date: str,
        exit_price: float,
        reason: str = CLOSE_SIGNAL,
    ) -> dict:
        """
        Clôture la position ouverte et enregistre le trade.

        Parameters
        ----------
        date       : str   — Date de clôture.
        exit_price : float — Prix de sortie NASDAQ 100.
        reason     : str   — Raison (SIGNAL_CASH, STOP_LOSS, TAKE_PROFIT).

        Returns
        -------
        dict — Résumé du trade fermé avec PnL.
        """
        pos = self.portfolio["position"]
        if pos is None:
            return {"action": "NONE", "reason": "Aucune position ouverte"}

        entry      = pos["entry_price"]
        exposure   = pos["exposure_eur"]
        pnl_pct    = (exit_price - entry) / entry
        pnl_eur    = round(pnl_pct * exposure, 2)
        pnl_pct_r  = round(pnl_pct * 100, 3)

        # Mise à jour du capital
        old_capital = self.portfolio["capital"]
        new_capital = round(old_capital + pnl_eur, 2)
        self.portfolio["capital"] = new_capital

        # Enregistrement du trade
        trade = {
            "id":           len(self.portfolio["trades"]) + 1,
            "entry_date":   pos["entry_date"],
            "exit_date":    date,
            "entry_price":  entry,
            "exit_price":   exit_price,
            "exposure_eur": exposure,
            "pnl_eur":      pnl_eur,
            "pnl_pct":      pnl_pct_r,
            "result":       "WIN" if pnl_eur > 0 else "LOSS",
            "close_reason": reason,
            "prob_entry":   pos.get("prob_entry", 0),
        }
        self.portfolio["trades"].append(trade)

        # Statistiques
        stats = self.portfolio["stats"]
        stats["total_trades"]   += 1
        stats["total_pnl_eur"]  = round(stats["total_pnl_eur"] + pnl_eur, 2)
        if pnl_eur > 0:
            stats["winning_trades"] += 1
        else:
            stats["losing_trades"]  += 1

        # Fermeture de la position
        self.portfolio["position"] = None
        self._save()

        return {"action": "CLOSE", "trade": trade, "new_capital": new_capital}

    def check_sl_tp(
        self,
        date: str,
        high: float,
        low: float,
    ) -> Optional[dict]:
        """
        Vérifie si le SL ou TP a été touché pendant la journée.
        Priorité au SL en cas de gap extrême.

        Parameters
        ----------
        date : str   — Date de la bougie.
        high : float — Haut de journée NASDAQ 100.
        low  : float — Bas de journée NASDAQ 100.

        Returns
        -------
        dict si une clôture a eu lieu, None sinon.
        """
        pos = self.portfolio["position"]
        if pos is None:
            return None

        sl = pos["sl"]
        tp = pos["tp"]

        # SL touché (priorité)
        if low <= sl:
            return self.close_position(date, sl, reason=CLOSE_SL)

        # TP touché
        if high >= tp:
            return self.close_position(date, tp, reason=CLOSE_TP)

        return None

    # ------------------------------------------------------------------
    # Mise à jour quotidienne unifiée
    # ------------------------------------------------------------------

    def update(
        self,
        date: str,
        close: float,
        high: float,
        low: float,
        signal: str,
        sl: float,
        tp: float,
        prob: float,
        lots: float,
        symbol: str = "QQQ",
        exposure_eur: Optional[float] = None,
    ) -> dict:
        """
        Point d'entrée principal — appelé une fois par jour à 21h55.

        Séquence :
          1. Vérifier SL/TP sur la bougie du jour (si position ouverte)
          2. Si toujours ouvert : vérifier signal CASH → clôturer
          3. Si signal BUY et aucune position : ouvrir
          4. Retourner le résumé complet

        Parameters
        ----------
        date   : str   — Date (YYYY-MM-DD).
        close  : float — Prix de clôture.
        high   : float — Haut du jour.
        low    : float — Bas du jour.
        signal : str   — 'BUY' ou 'CASH'.
        sl     : float — Stop-Loss calculé par ATRRiskManager.
        tp     : float — Take-Profit calculé par ATRRiskManager.
        prob   : float — Probabilité XGBoost (0–1).
        lots   : float — Micro-lots Kelly (métadonnée d'affichage).
        symbol : str   — Actif ('QQQ').
        exposure_eur : float, optional — Exposition réelle Kelly dynamique
                       (voir `open_position`). Si None, ancien comportement.

        Returns
        -------
        dict — Actions réalisées + état du portefeuille.
        """
        events = []

        # --- Étape 1 : Vérification SL/TP ---
        sl_tp_result = self.check_sl_tp(date, high, low)
        if sl_tp_result:
            events.append(sl_tp_result)

        # --- Étape 2 : Signal CASH → clôturer si toujours ouvert ---
        if signal == "CASH" and self.portfolio["position"] is not None:
            close_result = self.close_position(date, close, reason=CLOSE_SIGNAL)
            events.append(close_result)

        # --- Étape 3 : Signal BUY → ouvrir si pas de position ---
        if signal == "BUY" and self.portfolio["position"] is None:
            open_result = self.open_position(
                date, close, sl, tp, prob, lots, symbol=symbol, exposure_eur=exposure_eur
            )
            events.append(open_result)

        return {
            "date":      date,
            "signal":    signal,
            "events":    events,
            "portfolio": self.get_summary(close),
        }

    # ------------------------------------------------------------------
    # Résumé et métriques
    # ------------------------------------------------------------------

    def get_summary(self, current_price: Optional[float] = None) -> dict:
        """
        Retourne un résumé complet du portefeuille.

        Parameters
        ----------
        current_price : float, optional
            Prix courant pour calculer le PnL latent.
        """
        p          = self.portfolio
        capital    = p["capital"]
        init_cap   = p["initial_capital"]
        stats      = p["stats"]
        pos        = p["position"]
        trades     = p["trades"]

        total_pnl_pct = round((capital - init_cap) / init_cap * 100, 2)
        win_rate      = (
            round(stats["winning_trades"] / stats["total_trades"] * 100, 1)
            if stats["total_trades"] > 0 else 0.0
        )

        # PnL latent si position ouverte
        latent_pnl_eur = 0.0
        latent_pnl_pct = 0.0
        if pos is not None and current_price is not None:
            latent_pnl_pct = (current_price - pos["entry_price"]) / pos["entry_price"]
            latent_pnl_eur = round(latent_pnl_pct * pos["exposure_eur"], 2)
            latent_pnl_pct = round(latent_pnl_pct * 100, 3)

        return {
            "capital":         capital,
            "initial_capital": init_cap,
            "total_pnl_eur":   round(capital - init_cap + latent_pnl_eur, 2),
            "total_pnl_pct":   total_pnl_pct,
            "total_trades":    stats["total_trades"],
            "winning_trades":  stats["winning_trades"],
            "losing_trades":   stats["losing_trades"],
            "win_rate":        win_rate,
            "position":        pos,
            "latent_pnl_eur":  latent_pnl_eur,
            "latent_pnl_pct":  latent_pnl_pct,
            "last_trades":     trades[-5:] if trades else [],
        }

    def is_invested(self) -> bool:
        """True si une position est actuellement ouverte."""
        return self.portfolio["position"] is not None
