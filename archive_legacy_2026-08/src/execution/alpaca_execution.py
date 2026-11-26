"""
alpaca_execution.py
====================
Module d'exécution Alpaca Paper Trading — QuantLab.

Connecte notre pipeline d'inférence XGBoost au compte Paper Trading
Alpaca via l'API REST officielle (SDK alpaca-py).

ACTIF TRADÉ : QQQ (Invesco QQQ Trust — ETF répliquant le NASDAQ 100)
  - Disponible sur Alpaca (NYSE Arca) avec accès pre/post-market
  - Corrélation avec ^NDX > 0.999 → signal XGBoost directement transférable
  - Prix QQQ ≈ NDX / 40 (ratio stable historiquement)
  - Volume journalier > 50M shares → liquidité excellente

CONVERSION ATR NDX → QQQ
  Le SL/TP est calculé en % depuis les niveaux NDX puis appliqué au prix QQQ :
    sl_pct = ATR_14_NDX / Close_NDX     (ex: 647 / 28106 = 2.30%)
    tp_pct = 2 × ATR_14_NDX / Close_NDX (ex: 2 × 647 / 28106 = 4.61%)
    QQQ_SL = QQQ_price × (1 - sl_pct)
    QQQ_TP = QQQ_price × (1 + tp_pct)

SIZING (Levier 1:2)
  exposure_usd = capital_usd × leverage  (ex: 1100 × 2 = 2200 USD)
  n_shares     = floor(exposure_usd / QQQ_price)

ORDRES BRACKET
  Un seul ordre Market avec stop_loss + take_profit intégrés.
  Alpaca exécute automatiquement la jambe gagnante/perdante.
"""

import os
import math
import logging
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Chargement sécurisé des variables d'environnement
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    _ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE)
        _DOTENV_LOADED = True
    else:
        _DOTENV_LOADED = False
except ImportError:
    _DOTENV_LOADED = False
    # python-dotenv absent → lire directement les variables d'environnement système

# ---------------------------------------------------------------------------
# Import SDK Alpaca (alpaca-py)
# ---------------------------------------------------------------------------
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import (
        MarketOrderRequest,
        TakeProfitRequest,
        StopLossRequest,
        GetOrdersRequest,
    )
    from alpaca.trading.enums import (
        OrderSide,
        TimeInForce,
        OrderClass,
        QueryOrderStatus,
    )
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestTradeRequest
    _ALPACA_SDK_AVAILABLE = True
except ImportError:
    _ALPACA_SDK_AVAILABLE = False

logger = logging.getLogger("alpaca_execution")


# ---------------------------------------------------------------------------
# Classe principale
# ---------------------------------------------------------------------------

class AlpacaExecution:
    """
    Exécution Paper Trading via l'API Alpaca.

    Lit les credentials depuis le fichier .env (ALPACA_API_KEY,
    ALPACA_SECRET_KEY, ALPACA_BASE_URL).

    Parameters
    ----------
    capital_usd : float
        Capital virtuel en USD à simuler (défaut: 1100 USD ≈ 1000 EUR).
    leverage : float
        Levier d'exposition (défaut: 2.0 → exposition = capital × 2).
    symbol : str
        Ticker Alpaca à trader (défaut: 'QQQ').
    debug : bool
        Si True, affiche les détails des requêtes API.

    Attributes
    ----------
    is_connected : bool
        True si la connexion à l'API est établie et validée.
    """

    def __init__(
        self,
        capital_usd: float  = None,
        leverage: float     = None,
        symbol: str         = None,
        debug: bool         = None,
    ):
        # Lecture des variables d'environnement (priorité : paramètre > .env > défaut)
        self.api_key    = os.getenv("ALPACA_API_KEY", "")
        self.secret_key = os.getenv("ALPACA_SECRET_KEY", "")
        self.base_url   = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
        self.symbol     = symbol or os.getenv("ALPACA_SYMBOL", "QQQ")
        self.capital    = capital_usd or float(os.getenv("ALPACA_CAPITAL_USD", "1100.0"))
        self.leverage   = leverage or float(os.getenv("ALPACA_LEVERAGE", "2.0"))
        self.debug      = debug if debug is not None else (
            os.getenv("ALPACA_DEBUG", "false").lower() == "true"
        )

        self._client     : Optional[TradingClient]            = None
        self._data_client: Optional[StockHistoricalDataClient] = None
        self.is_connected: bool = False

        # Vérification pré-vol
        if not _ALPACA_SDK_AVAILABLE:
            logger.warning(
                "[Alpaca] SDK 'alpaca-py' non installe. "
                "Executer : pip install alpaca-py python-dotenv"
            )
            return

        if not self.api_key or not self.secret_key or self.api_key.startswith("VOTRE_") or self.secret_key.startswith("VOTRE_"):
            # Credentials par défaut non configurés
            return

        self._connect()

    # ------------------------------------------------------------------
    # Connexion
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """Initialise le client Alpaca et valide la connexion."""
        try:
            self._client = TradingClient(
                api_key=self.api_key,
                secret_key=self.secret_key,
                paper=True,
            )
            self._data_client = StockHistoricalDataClient(
                api_key=self.api_key,
                secret_key=self.secret_key,
            )
            # Test de connexion : récupération du compte
            account = self._client.get_account()
            self.is_connected = True

            if self.debug:
                logger.info(
                    f"[Alpaca] Connexion OK — Compte Paper : "
                    f"Solde {float(account.portfolio_value):,.2f} USD | "
                    f"Achat power {float(account.buying_power):,.2f} USD"
                )
        except Exception as e:
            logger.error(f"[Alpaca] Echec de connexion : {e}")
            self.is_connected = False

    # ------------------------------------------------------------------
    # Informations compte
    # ------------------------------------------------------------------

    def get_account_info(self) -> dict:
        """
        Retourne les informations du compte Paper Trading.

        Returns
        -------
        dict avec 'portfolio_value', 'cash', 'buying_power', 'pnl_total'.
        """
        self._assert_connected()
        acc = self._client.get_account()
        portfolio = float(acc.portfolio_value)
        cash      = float(acc.cash)
        equity    = float(acc.equity)
        last_eq   = float(acc.last_equity)

        return {
            "portfolio_value": portfolio,
            "cash":            cash,
            "equity":          equity,
            "buying_power":    float(acc.buying_power),
            "pnl_today":       round(equity - last_eq, 2),
            "pnl_total":       round(equity - float(acc.initial_capital
                                                     if hasattr(acc, "initial_capital")
                                                     else last_eq), 2),
        }

    def get_position(self) -> Optional[dict]:
        """
        Retourne la position ouverte sur le symbole configuré, ou None.

        Returns
        -------
        dict avec 'qty', 'avg_entry_price', 'market_value', 'unrealized_pl'.
        """
        self._assert_connected()
        try:
            pos = self._client.get_open_position(self.symbol)
            return {
                "symbol":          pos.symbol,
                "qty":             int(pos.qty),
                "avg_entry_price": float(pos.avg_entry_price),
                "market_value":    float(pos.market_value),
                "unrealized_pl":   float(pos.unrealized_pl),
                "unrealized_plpc": float(pos.unrealized_plpc) * 100,
                "side":            pos.side.value,
            }
        except Exception:
            return None  # Pas de position ouverte

    def get_latest_price(self) -> Optional[float]:
        """Retourne le dernier prix coté du symbole (QQQ)."""
        self._assert_connected()
        try:
            req  = StockLatestTradeRequest(symbol_or_symbols=self.symbol)
            data = self._data_client.get_stock_latest_trade(req)
            return float(data[self.symbol].price)
        except Exception as e:
            logger.warning(f"[Alpaca] Impossible de recuperer le prix de {self.symbol}: {e}")
            return None

    # ------------------------------------------------------------------
    # Calcul du sizing QQQ depuis les niveaux NDX
    # ------------------------------------------------------------------

    def compute_qqq_order(
        self,
        ndx_close: float,
        ndx_sl:    float,
        ndx_tp:    float,
        qqq_price: Optional[float] = None,
    ) -> dict:
        """
        Convertit les niveaux NDX en ordre QQQ exécutable.

        Le SL/TP est traduit en % depuis NDX puis appliqué au prix QQQ.
        Le nombre de shares est calculé depuis l'exposition notionnelle.

        Parameters
        ----------
        ndx_close : float — Prix de clôture NDX (ex: 28 106).
        ndx_sl    : float — Stop-Loss NDX (ex: 27 458.7).
        ndx_tp    : float — Take-Profit NDX (ex: 29 401.7).
        qqq_price : float, optional — Prix QQQ actuel (récupéré si None).

        Returns
        -------
        dict avec 'shares', 'qqq_price', 'qqq_sl', 'qqq_tp',
                  'exposure_usd', 'sl_pct', 'tp_pct'.
        """
        # Récupération du prix QQQ si non fourni
        if qqq_price is None:
            qqq_price = self.get_latest_price()
        if qqq_price is None or qqq_price <= 0:
            raise ValueError("Prix QQQ indisponible — marche ferme ou connexion perdue.")

        # Conversion NDX → % → QQQ
        sl_pct = (ndx_close - ndx_sl) / ndx_close   # ex: 0.0230 (2.30%)
        tp_pct = (ndx_tp - ndx_close) / ndx_close   # ex: 0.0461 (4.61%)

        qqq_sl = round(qqq_price * (1 - sl_pct), 2)
        qqq_tp = round(qqq_price * (1 + tp_pct), 2)

        # Exposition notionnelle et nombre de shares
        exposure_usd = self.capital * self.leverage
        n_shares     = max(1, math.floor(exposure_usd / qqq_price))

        return {
            "shares":       n_shares,
            "qqq_price":    round(qqq_price, 2),
            "qqq_sl":       qqq_sl,
            "qqq_tp":       qqq_tp,
            "exposure_usd": round(n_shares * qqq_price, 2),
            "sl_pct":       round(sl_pct * 100, 3),
            "tp_pct":       round(tp_pct * 100, 3),
        }

    # ------------------------------------------------------------------
    # Exécution des ordres
    # ------------------------------------------------------------------

    def submit_bracket_order(
        self,
        ndx_close: float,
        ndx_sl:    float,
        ndx_tp:    float,
        prob:      float,
    ) -> dict:
        """
        Soumet un ordre bracket Market BUY sur QQQ.

        L'ordre comprend :
          - Market Order (côté achat, exécution immédiate)
          - Stop-Loss (automatique si prix descend sous qqq_sl)
          - Take-Profit (automatique si prix monte au-dessus de qqq_tp)

        Parameters
        ----------
        ndx_close : float — Clôture NDX pour calcul des %.
        ndx_sl    : float — Stop-Loss en points NDX.
        ndx_tp    : float — Take-Profit en points NDX.
        prob      : float — Probabilité XGBoost (pour le log).

        Returns
        -------
        dict avec les détails de l'ordre soumis.
        """
        self._assert_connected()

        # Vérifier si une position est déjà ouverte
        existing = self.get_position()
        if existing is not None:
            msg = (f"[Alpaca] Position deja ouverte sur {self.symbol} "
                   f"({existing['qty']} shares @ {existing['avg_entry_price']:.2f}) — "
                   f"Ordre annule.")
            logger.info(msg)
            return {"status": "SKIPPED", "reason": "Position already open",
                    "position": existing}

        # Calcul du sizing QQQ
        order_params = self.compute_qqq_order(ndx_close, ndx_sl, ndx_tp)
        n_shares  = order_params["shares"]
        qqq_sl    = order_params["qqq_sl"]
        qqq_tp    = order_params["qqq_tp"]
        qqq_price = order_params["qqq_price"]

        if self.debug:
            logger.info(
                f"[Alpaca] Ordre : BUY {n_shares}x {self.symbol} @ ~{qqq_price:.2f} | "
                f"SL={qqq_sl:.2f} ({order_params['sl_pct']:.2f}%) | "
                f"TP={qqq_tp:.2f} ({order_params['tp_pct']:.2f}%) | "
                f"XGBoost prob={prob*100:.1f}%"
            )

        # Construction de la requête bracket
        order_request = MarketOrderRequest(
            symbol=self.symbol,
            qty=n_shares,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=qqq_tp),
            stop_loss=StopLossRequest(stop_price=qqq_sl),
        )

        # Soumission
        order = self._client.submit_order(order_request)

        result = {
            "status":       "SUBMITTED",
            "order_id":     str(order.id),
            "symbol":       self.symbol,
            "qty":          n_shares,
            "qqq_price_ref":qqq_price,
            "qqq_sl":       qqq_sl,
            "qqq_tp":       qqq_tp,
            "sl_pct":       order_params["sl_pct"],
            "tp_pct":       order_params["tp_pct"],
            "exposure_usd": order_params["exposure_usd"],
            "xgb_prob":     round(prob * 100, 2),
            "order_class":  "BRACKET",
        }
        logger.info(
            f"[Alpaca] [OK] Ordre BRACKET soumis : #{order.id[:8]}... | "
            f"{n_shares}x {self.symbol} | SL={qqq_sl:.2f} | TP={qqq_tp:.2f}"
        )
        return result

    def close_all_positions(self) -> dict:
        """
        Clôture toutes les positions ouvertes et annule tous les ordres
        en attente sur le symbole configuré.

        Returns
        -------
        dict avec 'positions_closed', 'orders_cancelled'.
        """
        self._assert_connected()
        results = {"positions_closed": [], "orders_cancelled": []}

        # Annulation des ordres en attente
        try:
            cancel_statuses = self._client.cancel_orders()
            results["orders_cancelled"] = [str(s) for s in cancel_statuses]
            if self.debug and cancel_statuses:
                logger.info(f"[Alpaca] {len(cancel_statuses)} ordres annules.")
        except Exception as e:
            logger.warning(f"[Alpaca] Annulation ordres : {e}")

        # Clôture des positions
        try:
            close_response = self._client.close_all_positions(cancel_orders=True)
            results["positions_closed"] = [str(r) for r in (close_response or [])]
            logger.info(
                f"[Alpaca] [OK] Positions cloturees : "
                f"{len(results['positions_closed'])} positions."
            )
        except Exception as e:
            logger.warning(f"[Alpaca] Cloture positions : {e}")

        return results

    # ------------------------------------------------------------------
    # Point d'entrée unifié — appelé par live_signal_high_pnl.py
    # ------------------------------------------------------------------

    def execute_signal(
        self,
        signal:    str,
        ndx_close: float,
        ndx_sl:    float,
        ndx_tp:    float,
        prob:      float,
    ) -> dict:
        """
        Execute le signal XGBoost sur le compte Alpaca Paper.

        BUY  → Soumet un ordre bracket Market sur QQQ
        CASH → Clôture toutes les positions et annule les ordres

        Parameters
        ----------
        signal    : str   — 'BUY' ou 'CASH'.
        ndx_close : float — Clôture NDX pour les calculs de %.
        ndx_sl    : float — Stop-Loss en points NDX.
        ndx_tp    : float — Take-Profit en points NDX.
        prob      : float — Probabilité XGBoost (0–1).

        Returns
        -------
        dict — Résultat de l'exécution.
        """
        if not self.is_connected:
            return {"status": "ERROR", "reason": "Non connecte a Alpaca"}

        if signal == "BUY":
            return self.submit_bracket_order(ndx_close, ndx_sl, ndx_tp, prob)
        elif signal == "CASH":
            return self.close_all_positions()
        else:
            return {"status": "ERROR", "reason": f"Signal inconnu : {signal}"}

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _assert_connected(self) -> None:
        """Lève une exception si la connexion n'est pas établie."""
        if not self.is_connected:
            raise ConnectionError(
                "[Alpaca] Non connecte. Verifier les credentials dans .env."
            )

    def __repr__(self) -> str:
        status = "CONNECTED" if self.is_connected else "DISCONNECTED"
        return (f"AlpacaExecution({status} | {self.symbol} | "
                f"capital={self.capital:.0f}USD | leverage={self.leverage:.1f}x)")
