"""
twelvedata_fetcher.py
=====================
Fournisseur de données temps réel et historiques via Twelve Data API.

Permet de :
  1. Récupérer le cours de clôture exact et les données live à 21h55 (0 retard).
  2. Télécharger les séries temporelles daily / intraday pour le calcul des indicateurs.
  3. Sécuriser les appels avec un fallback automatique vers yfinance / cache local.

Actif principal : QQQ (ETF Invesco QQQ Trust — NASDAQ 100).
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Tuple

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# Chargement du fichier .env
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    _ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE)
except ImportError:
    pass

logger = logging.getLogger("twelvedata_fetcher")

# ---------------------------------------------------------------------------
# Constantes Twelve Data
# ---------------------------------------------------------------------------
TWELVEDATA_BASE_URL = "https://api.twelvedata.com"
DEFAULT_SYMBOL      = "QQQ"


class TwelveDataFetcher:
    """
    Client de récupération de données de marché via Twelve Data API.

    Parameters
    ----------
    api_key : str, optional
        Clé API Twelve Data. Si non fournie, lit TWELVEDATA_API_KEY dans .env.
    symbol : str, optional
        Symbole par défaut (défaut: 'QQQ').
    timeout : int, optional
        Timeout des requêtes HTTP en secondes (défaut: 15s).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        symbol: Optional[str] = None,
        timeout: int = 15,
    ):
        self.api_key = (api_key if api_key is not None else os.getenv("TWELVEDATA_API_KEY", "")).strip()
        self.symbol  = (symbol if symbol is not None else os.getenv("TWELVEDATA_SYMBOL", DEFAULT_SYMBOL)).strip()
        self.timeout = timeout

        if not self.api_key or self.api_key.startswith("VOTRE_"):
            logger.warning(
                "[TwelveData] TWELVEDATA_API_KEY manquante ou invalide dans le fichier .env."
            )

    @property
    def is_configured(self) -> bool:
        """Vérifie si une clé API est renseignée."""
        return bool(self.api_key and not self.api_key.startswith("VOTRE_"))

    # ------------------------------------------------------------------
    # 1. Quote Temps Réel
    # ------------------------------------------------------------------

    def get_quote(self, symbol: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Récupère la cotation temps réel (quote) pour un symbole donné.

        Returns
        -------
        dict avec keys: symbol, name, datetime, open, high, low, close,
                        volume, previous_close, percent_change, is_market_open.
        """
        if not self.is_configured:
            logger.warning("[TwelveData] Clé API non configurée.")
            return None

        sym = symbol or self.symbol
        url = f"{TWELVEDATA_BASE_URL}/quote"
        params = {
            "symbol": sym,
            "apikey": self.api_key,
        }

        try:
            resp = requests.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") == "error" or "code" in data:
                logger.error(f"[TwelveData] Erreur API Quote ({sym}): {data.get('message')}")
                return None

            return {
                "symbol":          data.get("symbol", sym),
                "name":            data.get("name", ""),
                "exchange":        data.get("exchange", ""),
                "currency":        data.get("currency", "USD"),
                "datetime":        data.get("datetime", ""),
                "timestamp":       int(data.get("timestamp", 0)) if data.get("timestamp") else None,
                "open":            float(data["open"]) if data.get("open") is not None else None,
                "high":            float(data["high"]) if data.get("high") is not None else None,
                "low":             float(data["low"]) if data.get("low") is not None else None,
                "close":           float(data["close"]) if data.get("close") is not None else None,
                "volume":          float(data["volume"]) if data.get("volume") is not None else 0.0,
                "previous_close":  float(data["previous_close"]) if data.get("previous_close") is not None else None,
                "percent_change":  float(data["percent_change"]) if data.get("percent_change") is not None else 0.0,
                "is_market_open":  bool(data.get("is_market_open", False)),
            }
        except Exception as e:
            logger.error(f"[TwelveData] Exception lors de get_quote({sym}): {e}")
            return None

    # ------------------------------------------------------------------
    # 2. Séries Temporelles Historiques (Daily / Intraday)
    # ------------------------------------------------------------------

    def get_time_series(
        self,
        symbol: Optional[str] = None,
        interval: str = "1day",
        outputsize: int = 5000,
    ) -> Optional[pd.DataFrame]:
        """
        Télécharge la série temporelle historique pour un symbole.

        Parameters
        ----------
        symbol : str, optional
            Ticker (ex: 'QQQ').
        interval : str, optional
            Intervalle ('1day', '1h', '5min', etc.).
        outputsize : int, optional
            Nombre de bougies (jusqu'à 5000).

        Returns
        -------
        pd.DataFrame avec DatetimeIndex trié par date croissante,
        colonnes ['Open', 'High', 'Low', 'Close', 'Volume'].
        """
        if not self.is_configured:
            logger.warning("[TwelveData] Clé API non configurée.")
            return None

        sym = symbol or self.symbol
        url = f"{TWELVEDATA_BASE_URL}/time_series"
        params = {
            "symbol": sym,
            "interval": interval,
            "outputsize": min(outputsize, 5000),
            "apikey": self.api_key,
        }

        try:
            resp = requests.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") == "error" or "code" in data:
                logger.error(f"[TwelveData] Erreur Time Series ({sym}): {data.get('message')}")
                return None

            values = data.get("values", [])
            if not values:
                logger.warning(f"[TwelveData] Aucune valeur retournée pour {sym}.")
                return None

            df = pd.DataFrame(values)
            df["datetime"] = pd.to_datetime(df["datetime"])
            df.set_index("datetime", inplace=True)
            df.index.name = "Date"
            df.sort_index(inplace=True)

            # Conversion des colonnes en float standard
            col_map = {
                "open":   "Open",
                "high":   "High",
                "low":    "Low",
                "close":  "Close",
                "volume": "Volume",
            }
            df.rename(columns=col_map, inplace=True)
            for c in ["Open", "High", "Low", "Close", "Volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")

            df.dropna(subset=["Close"], inplace=True)
            return df

        except Exception as e:
            logger.error(f"[TwelveData] Exception lors de get_time_series({sym}): {e}")
            return None

    # ------------------------------------------------------------------
    # 3. Chargement combiné sécurisé pour le pipeline live
    # ------------------------------------------------------------------

    def fetch_market_data(
        self,
        symbol: Optional[str] = None,
        lookback_years: int = 7,
        fallback_yfinance: bool = True,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Récupère les données de marché les plus fraîches possibles.
        
        Priorité :
          1. Twelve Data Time Series (QQQ, 5000 jours) + vérification Quote Live
          2. Fallback yfinance (^NDX ou QQQ)
          3. Fallback CSV local

        Returns
        -------
        (df_market, source_name)
        """
        sym = symbol or self.symbol

        # Tentative 1 : Twelve Data
        if self.is_configured:
            try:
                df_td = self.get_time_series(symbol=sym, interval="1day", outputsize=5000)
                if df_td is not None and not df_td.empty and len(df_td) >= 200:
                    # Vérifier si on a un quote live plus récent pour aujourd'hui
                    quote = self.get_quote(symbol=sym)
                    if quote and quote.get("close") is not None and quote.get("datetime"):
                        q_date = pd.to_datetime(quote["datetime"]).date()
                        last_df_date = df_td.index[-1].date()
                        
                        # Si le quote du jour n'est pas encore dans le time_series daily ou est en cours
                        if q_date >= last_df_date:
                            row_data = {
                                "Open":   quote["open"] or quote["close"],
                                "High":   quote["high"] or quote["close"],
                                "Low":    quote["low"] or quote["close"],
                                "Close":  quote["close"],
                                "Volume": quote.get("volume", 0.0),
                            }
                            # Met à jour la dernière bougie ou ajoute la nouvelle
                            df_td.loc[pd.to_datetime(quote["datetime"])] = row_data
                            df_td.sort_index(inplace=True)

                    return df_td.tail(lookback_years * 252), f"Twelve Data ({sym})"
            except Exception as e:
                logger.warning(f"[TwelveData] Echec chargement Twelve Data : {e}")

        # Tentative 2 : Fallback yfinance
        # BUGFIX (audit 2026-08) : le fallback téléchargeait systématiquement "^NDX"
        # (échelle ~28 000 pts) au lieu du symbole réellement demandé (`sym`, ex. "QQQ"
        # ~700 $). Résultat : en l'absence de clé Twelve Data valide, tout le pipeline
        # "QQQ" (live_signal_high_pnl.py, PaperBroker) recevait des prix à l'échelle de
        # l'indice NDX -> ATR, SL/TP, PnL et exposition EUR totalement corrompus, et le
        # position sizing devenait incohérent avec le reste du portefeuille (voir
        # data/paper_portfolio.json : position ouverte à 28 274 alors que les trades
        # clôturés sont bien à l'échelle QQQ ~700). On utilise désormais `sym`.
        if fallback_yfinance:
            try:
                import yfinance as yf
                start = pd.Timestamp.now() - pd.DateOffset(years=lookback_years)
                df_yf = yf.download(
                    sym,
                    start=start.strftime("%Y-%m-%d"),
                    auto_adjust=True,
                    progress=False,
                )
                if not df_yf.empty:
                    if isinstance(df_yf.columns, pd.MultiIndex):
                        df_yf.columns = df_yf.columns.droplevel(1)
                    df_yf = df_yf[["Open", "High", "Low", "Close", "Volume"]].copy()
                    df_yf.index.name = "Date"
                    df_yf.dropna(subset=["Close"], inplace=True)
                    return df_yf, f"yfinance ({sym} - Fallback)"
            except Exception as e:
                logger.warning(f"[TwelveData] Echec fallback yfinance : {e}")

        # Tentative 3 : Fallback CSV local
        # BUGFIX (audit 2026-08) : ce CSV est construit à partir de ^NDX (échelle indice,
        # ~28 000 pts). Il ne doit JAMAIS servir de fallback pour un symbole à l'échelle
        # ETF/action (ex. QQQ ~700$) sous peine de reproduire le bug de scale-mismatch
        # corrigé ci-dessus. On ne l'utilise que si le symbole demandé est bien l'indice.
        project_root = Path(__file__).resolve().parent.parent.parent
        is_index_symbol = sym.upper().replace("^", "") in ("NDX", "GSPC", "SPX")
        csv_path = project_root / "data" / "raw" / "nasdaq100_historical.csv"
        if is_index_symbol and csv_path.exists():
            df_csv = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
            df_csv.sort_index(inplace=True)
            return df_csv.tail(lookback_years * 252), "CSV Local (Fallback, ^NDX)"

        raise RuntimeError(
            "Impossible de récupérer les données de marché pour "
            f"'{sym}' (Twelve Data indisponible, yfinance en échec, et aucun CSV local "
            "à la bonne échelle). Configurez TWELVEDATA_API_KEY dans .env."
        )


# ---------------------------------------------------------------------------
# Test de connexion standalone (conforme au snippet utilisateur)
# ---------------------------------------------------------------------------

def test_connection():
    """Test autonome de validation de l'API Twelve Data."""
    fetcher = TwelveDataFetcher()

    print("==================================================")
    print("  TEST CONNEXION TWELVE DATA API")
    print("==================================================")

    if not fetcher.is_configured:
        print("  [ERREUR] TWELVEDATA_API_KEY non configuree dans le .env !")
        return False

    quote = fetcher.get_quote("QQQ")
    if not quote:
        print("  [ERREUR] Impossible de recuperer le quote QQQ.")
        return False

    print("  Connexion reussie a l'API Twelve Data !")
    print("==================================================")
    print(f"Actif             : {quote.get('name')} ({quote.get('symbol')})")
    print(f"Dernier Prix Live : {quote.get('close')} $")
    print(f"Plus Haut du Jour : {quote.get('high')} $")
    print(f"Plus Bas du Jour  : {quote.get('low')} $")
    print(f"Ouverture         : {quote.get('open')} $")
    print(f"Variation         : {quote.get('percent_change'):+.2f}%")
    print(f"Horodatage        : {quote.get('datetime')}")
    print(f"Marche Ouvert     : {'OUI' if quote.get('is_market_open') else 'NON (Post/Pre-Market)'}")
    print("==================================================")
    return True


if __name__ == "__main__":
    test_connection()
