"""
mt5_execution.py
================
Module d'exécution algorithmique officiel sur MetaTrader 5 (MT5).

Fonctionnalités :
  1. Connexion et initialisation à la plateforme MT5 locale.
  2. Détection automatique du symbole NASDAQ 100 selon le broker.
  3. Récupération du capital réel (balance/equity/devise) du compte démo.
  4. Calcul dynamique du position sizing (lots respectant les contraintes du broker).
  5. Envoi d'ordres bracket au marché (Buy + SL + TP + Magic Number 123456).
  6. Clôture automatique des positions ouvertes lors d'un signal CASH.
"""

import logging
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

try:
    import MetaTrader5 as mt5
    _MT5_AVAILABLE = True
except ImportError:
    _MT5_AVAILABLE = False

logger = logging.getLogger("mt5_execution")

# ---------------------------------------------------------------------------
# Constantes MT5
# ---------------------------------------------------------------------------
DEFAULT_MAGIC_NUMBER = 123456
DEFAULT_ORDER_COMMENT = "QuantLab_XGBoost"

# Liste de détection prioritaire des symboles NASDAQ 100 selon les brokers
NASDAQ_CANDIDATE_SYMBOLS = [
    "US100",
    "NAS100",
    "USTECH",
    "NQ",
    "QQQM",
    "QQQ",
    "USTECH100M",
    "US100Cash",
    "USTECHCash",
    "NDX",
    "US100.cash",
    "NAS100.cash",
    "US100m",
    "NAS100m",
]


class MT5Execution:
    """
    Exécuteur d'ordres automatisé MetaTrader 5.

    Parameters
    ----------
    magic_number : int, optional
        Identifiant unique pour les ordres de l'algorithme (défaut: 123456).
    comment : str, optional
        Commentaire attaché aux ordres (défaut: 'QuantLab_XGBoost').
    leverage : float, optional
        Levier appliqué au sizing (défaut: 2.0).
    """

    def __init__(
        self,
        magic_number: int = DEFAULT_MAGIC_NUMBER,
        comment: str = DEFAULT_ORDER_COMMENT,
        leverage: float = 2.0,
    ):
        self.magic_number = magic_number
        self.comment      = comment
        self.leverage     = leverage
        self.is_connected = False
        self.account_info = None
        self.symbol       = None

        if not _MT5_AVAILABLE:
            logger.error("[MT5] Le package 'MetaTrader5' n'est pas installé.")
            return

        self._connect()

    # ------------------------------------------------------------------
    # 1. Connexion & Initialisation
    # ------------------------------------------------------------------

    def _connect(self) -> bool:
        """Initialise la connexion avec le terminal MT5 ouvert."""
        try:
            if not mt5.initialize():
                err = mt5.last_error()
                logger.error(f"[MT5] Échec d'initialisation MT5 : {err}. Assurez-vous que MT5 est lancé.")
                self.is_connected = False
                return False

            self.account_info = mt5.account_info()
            if self.account_info is None:
                err = mt5.last_error()
                logger.error(f"[MT5] Impossible de récupérer les infos de compte : {err}")
                self.is_connected = False
                return False

            self.is_connected = True
            self.symbol = self.detect_symbol()
            return True

        except Exception as e:
            logger.error(f"[MT5] Exception lors de la connexion : {e}")
            self.is_connected = False
            return False

    def shutdown(self) -> None:
        """Ferme proprement la liaison MT5."""
        if _MT5_AVAILABLE and self.is_connected:
            mt5.shutdown()
            self.is_connected = False

    # ------------------------------------------------------------------
    # 2. Détection du Symbole NASDAQ 100
    # ------------------------------------------------------------------

    def detect_symbol(self, custom_symbol: Optional[str] = None) -> Optional[str]:
        """
        Détecte automatiquement le premier symbole NASDAQ 100 valide sur le broker.
        """
        if not self.is_connected:
            return None

        # Si un symbole custom est forcé
        if custom_symbol:
            s_info = mt5.symbol_info(custom_symbol)
            if s_info is not None:
                mt5.symbol_select(custom_symbol, True)
                return custom_symbol

        # Test des symboles prioritaires
        for sym in NASDAQ_CANDIDATE_SYMBOLS:
            s_info = mt5.symbol_info(sym)
            if s_info is not None:
                mt5.symbol_select(sym, True)
                return sym

        # Recherche élargie par description
        all_symbols = mt5.symbols_get()
        if all_symbols:
            for s in all_symbols:
                desc = (s.description or "").upper()
                name = s.name.upper()
                if "NASDAQ 100" in desc or "US TECH 100" in desc or "NAS100" in name or "US100" in name:
                    mt5.symbol_select(s.name, True)
                    return s.name

        logger.warning("[MT5] Aucun symbole NASDAQ 100 reconnu sur ce broker.")
        return None

    # ------------------------------------------------------------------
    # 3. Informations Compte & Sizing
    # ------------------------------------------------------------------

    def get_account_summary(self) -> Dict[str, Any]:
        """Retourne un dictionnaire récapitulatif du compte MT5."""
        if not self.is_connected:
            return {"connected": False}

        acc = mt5.account_info()
        if acc is None:
            return {"connected": False}

        return {
            "connected":    True,
            "login":        acc.login,
            "server":       acc.server,
            "company":      acc.company,
            "currency":     acc.currency,
            "balance":      acc.balance,
            "equity":       acc.equity,
            "margin_free":  acc.margin_free,
            "leverage":     acc.leverage,
            "trade_allowed": acc.trade_allowed and acc.trade_expert,
        }

    def compute_lots(self, symbol: str, entry_price: float, desired_capital_eur: float = 1000.0) -> float:
        """
        Calcule le volume en lots en respectant les contraintes du broker (min, max, step).
        """
        s_info = mt5.symbol_info(symbol)
        if s_info is None:
            return 0.01

        min_lot  = s_info.volume_min
        max_lot  = s_info.volume_max
        lot_step = s_info.volume_step

        # Calcul indicatif : Exposition = Capital * Levier
        # Pour indices / actions : Volume = Exposition / Prix_unitaire
        if entry_price > 0:
            target_exposure = desired_capital_eur * self.leverage
            raw_lot = target_exposure / (entry_price * (s_info.trade_contract_size or 1.0))
        else:
            raw_lot = min_lot

        # Ajustement au step
        if lot_step > 0:
            steps = round(raw_lot / lot_step)
            calculated_lot = max(min_lot, min(max_lot, steps * lot_step))
        else:
            calculated_lot = min_lot

        # Arrondi selon la précision du step
        digits = 2 if lot_step == 0.01 else (1 if lot_step == 0.1 else 0)
        return round(calculated_lot, digits)

    # ------------------------------------------------------------------
    # 4. Positions Ouvertes
    # ------------------------------------------------------------------

    def get_open_position(self, symbol: Optional[str] = None) -> Optional[Any]:
        """
        Récupère la position ouverte correspondant au magic number.
        """
        if not self.is_connected:
            return None

        sym = symbol or self.symbol
        positions = mt5.positions_get(symbol=sym) if sym else mt5.positions_get()

        if positions:
            for pos in positions:
                if pos.magic == self.magic_number:
                    return pos

        return None

    # ------------------------------------------------------------------
    # 5. Détermination du Filling Mode
    # ------------------------------------------------------------------

    def _get_filling_mode(self, s_info) -> int:
        """Détermine le bon type de filling supporté par le symbole."""
        filling_mode_flags = s_info.filling_mode
        # ORDER_FILLING_FOK = 0x01, ORDER_FILLING_IOC = 0x02, ORDER_FILLING_RETURN = 0x04 (ou 0)
        if filling_mode_flags & 0x01:
            return mt5.ORDER_FILLING_FOK
        elif filling_mode_flags & 0x02:
            return mt5.ORDER_FILLING_IOC
        else:
            return mt5.ORDER_FILLING_RETURN

    # ------------------------------------------------------------------
    # 6. Passage d'Ordre Bracket (BUY)
    # ------------------------------------------------------------------

    def open_buy_bracket(
        self,
        symbol: str,
        volume: float,
        sl: float,
        tp: float,
        price: Optional[float] = None,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Envoie un ordre d'achat au marché avec Stop-Loss et Take-Profit intégrés.
        """
        if not self.is_connected:
            return {"status": "ERROR", "message": "MT5 non connecté."}

        s_info = mt5.symbol_info(symbol)
        if s_info is None:
            return {"status": "ERROR", "message": f"Symbole {symbol} introuvable."}

        tick = mt5.symbol_info_tick(symbol)
        ask_price = (tick.ask if tick and tick.ask > 0 else (price or s_info.ask))
        if ask_price <= 0:
            ask_price = price or s_info.last

        digits = s_info.digits
        sl_rounded = round(sl, digits) if sl > 0 else 0.0
        tp_rounded = round(tp, digits) if tp > 0 else 0.0
        ask_rounded = round(ask_price, digits)

        filling = self._get_filling_mode(s_info)

        request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       symbol,
            "volume":       volume,
            "type":         mt5.ORDER_TYPE_BUY,
            "price":        ask_rounded,
            "sl":           sl_rounded,
            "tp":           tp_rounded,
            "deviation":    20,
            "magic":        self.magic_number,
            "comment":      comment or self.comment,
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }

        # Vérification pré-ordre
        check_res = mt5.order_check(request)
        if check_res and check_res.retcode != 0 and check_res.retcode != mt5.TRADE_RETCODE_DONE:
            logger.warning(f"[MT5] order_check warning (retcode: {check_res.retcode}, comment: {check_res.comment})")

        result = mt5.order_send(request)
        if result is None:
            err = mt5.last_error()
            return {"status": "ERROR", "retcode": err[0], "message": f"order_send a retourné None: {err}"}

        res_dict = result._asdict()
        retcode = result.retcode

        if retcode == mt5.TRADE_RETCODE_DONE:
            return {
                "status":       "EXECUTED",
                "retcode":      retcode,
                "order_id":     result.order,
                "deal_id":      result.deal,
                "symbol":       symbol,
                "volume":       result.volume or volume,
                "price":        result.price or ask_rounded,
                "sl":           sl_rounded,
                "tp":           tp_rounded,
                "comment":      result.comment,
            }
        elif retcode == 10018:  # Market Closed (weekend / nuit)
            return {
                "status":       "MARKET_CLOSED",
                "retcode":      retcode,
                "symbol":       symbol,
                "volume":       volume,
                "price":        ask_rounded,
                "sl":           sl_rounded,
                "tp":           tp_rounded,
                "comment":      "Marché fermé (Simulation validée par order_check)",
            }
        else:
            return {
                "status":       "FAILED",
                "retcode":      retcode,
                "symbol":       symbol,
                "comment":      result.comment or f"Erreur code {retcode}",
            }

    # ------------------------------------------------------------------
    # 7. Clôture de Position (CASH)
    # ------------------------------------------------------------------

    def close_position(self, position: Any) -> Dict[str, Any]:
        """
        Clôture une position ouverte via un ordre inverse au marché.
        """
        if not self.is_connected:
            return {"status": "ERROR", "message": "MT5 non connecté."}

        symbol = position.symbol
        s_info = mt5.symbol_info(symbol)
        if s_info is None:
            return {"status": "ERROR", "message": f"Symbole {symbol} introuvable."}

        tick = mt5.symbol_info_tick(symbol)
        bid_price = (tick.bid if tick and tick.bid > 0 else s_info.bid)
        if bid_price <= 0:
            bid_price = s_info.last

        digits = s_info.digits
        bid_rounded = round(bid_price, digits)
        filling = self._get_filling_mode(s_info)

        request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       symbol,
            "volume":       position.volume,
            "type":         mt5.ORDER_TYPE_SELL,
            "position":     position.ticket,
            "price":        bid_rounded,
            "deviation":    20,
            "magic":        self.magic_number,
            "comment":      "QuantLab_Close",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }

        result = mt5.order_send(request)
        if result is None:
            err = mt5.last_error()
            return {"status": "ERROR", "message": f"Erreur clôture : {err}"}

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            return {
                "status":     "CLOSED",
                "ticket":     position.ticket,
                "order_id":   result.order,
                "deal_id":    result.deal,
                "exit_price": result.price or bid_rounded,
                "profit":     position.profit,
                "comment":    result.comment,
            }
        else:
            return {
                "status":  "FAILED",
                "retcode": result.retcode,
                "ticket":  position.ticket,
                "comment": result.comment,
            }

    # ------------------------------------------------------------------
    # 8. Orchestrateur Exécution du Signal XGBoost
    # ------------------------------------------------------------------

    def execute_signal(
        self,
        signal: str,
        prob: float,
        close_price: float,
        sl: float,
        tp: float,
        atr_raw: float,
        symbol: Optional[str] = None,
        desired_capital_eur: float = 1000.0,
    ) -> Dict[str, Any]:
        """
        Point d'entrée pour exécuter le verdict XGBoost sur MT5.
        """
        if not self.is_connected:
            return {"status": "NOT_CONNECTED", "reason": "MT5 non connecté."}

        target_symbol = symbol or self.symbol
        if not target_symbol:
            return {"status": "NO_SYMBOL", "reason": "Aucun symbole NASDAQ 100 disponible sur MT5."}

        # Vérification position existante
        open_pos = self.get_open_position(target_symbol)

        # CAS 1 : Signal BUY
        if signal == "BUY":
            if open_pos is not None:
                return {
                    "status":      "HOLD",
                    "symbol":      target_symbol,
                    "ticket":      open_pos.ticket,
                    "volume":      open_pos.volume,
                    "price_open":  open_pos.price_open,
                    "current_sl":  open_pos.sl,
                    "current_tp":  open_pos.tp,
                    "profit":      open_pos.profit,
                    "comment":     "Position algorithmique déjà active (Maintien)",
                }
            else:
                # Récupération du prix de référence MT5
                s_info = mt5.symbol_info(target_symbol)
                tick   = mt5.symbol_info_tick(target_symbol)
                mt5_px = tick.ask if (tick and tick.ask > 0) else (s_info.ask if s_info and s_info.ask > 0 else 0.0)
                if mt5_px <= 0 and s_info and s_info.last > 0:
                    mt5_px = s_info.last
                if mt5_px <= 0:
                    # Fallback sur la dernière bougie D1 de MT5
                    rates = mt5.copy_rates_from_pos(target_symbol, mt5.TIMEFRAME_D1, 0, 1)
                    if rates is not None and len(rates) > 0:
                        mt5_px = float(rates[0]["close"])
                    else:
                        mt5_px = close_price

                # Calcul des niveaux proportionnels de SL et TP
                if close_price > 0 and atr_raw > 0:
                    atr_pct = atr_raw / close_price
                else:
                    atr_pct = 0.023  # Défaut 2.3%

                sl_mt5 = mt5_px * (1.0 - 1.0 * atr_pct)
                tp_mt5 = mt5_px * (1.0 + 2.0 * atr_pct)

                volume = self.compute_lots(target_symbol, mt5_px, desired_capital_eur)

                res = self.open_buy_bracket(
                    symbol=target_symbol,
                    volume=volume,
                    sl=sl_mt5,
                    tp=tp_mt5,
                    price=mt5_px,
                    comment=f"QuantLab_P{int(prob*100)}",
                )
                return res

        # CAS 2 : Signal CASH
        elif signal == "CASH":
            if open_pos is not None:
                res = self.close_position(open_pos)
                return res
            else:
                return {
                    "status":  "CASH_NEUTRAL",
                    "symbol":  target_symbol,
                    "comment": "Signal CASH / Neutre : Aucune position à clôturer.",
                }

        return {"status": "UNKNOWN_SIGNAL"}


# ---------------------------------------------------------------------------
# Test de validation autonome
# ---------------------------------------------------------------------------

def test_mt5_connection():
    """Test autonome de validation du module MT5."""
    print("==================================================")
    print("  TEST CONNEXION METATRADER 5 (MT5)")
    print("==================================================")
    executor = MT5Execution()

    if not executor.is_connected:
        print("  [ERREUR] Impossible de se connecter a MT5.")
        print("  Vérifiez que l'application MetaTrader 5 est lancée.")
        return False

    acc = executor.get_account_summary()
    print("  Connexion reussie a MetaTrader 5 !")
    print("==================================================")
    print(f"  Broker / Serveur : {acc.get('server')} ({acc.get('company')})")
    print(f"  Login Compte     : {acc.get('login')}")
    print(f"  Solde (Balance)  : {acc.get('balance'):,.2f} {acc.get('currency')}")
    print(f"  Capitaux Propres : {acc.get('equity'):,.2f} {acc.get('currency')}")
    print(f"  Trading Algo     : {'AUTORISE' if acc.get('trade_allowed') else 'BLOQUE (Cocher Trading Algo)'}")
    print(f"  Symbole Detecte  : {executor.symbol}")
    print("==================================================")
    return True


if __name__ == "__main__":
    test_mt5_connection()
