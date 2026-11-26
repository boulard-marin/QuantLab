"""
feature_engineering.py
=======================
Pipeline de features enrichies pour QuantLab.
Produit 18 features depuis un DataFrame OHLCV brut (13 historiques + 5 v2).

Features:
    Originales (7): Log_Return, Vol_10d, Vol_20d, Vol_50d,
                    Momentum_20, Momentum_50, Range_Ratio
    Enrichies  (6): RSI_14, MACD_Signal, ATR_14_norm,
                    ZScore_Return, Volume_Ratio, Market_Regime
    V2 - Axe 1 Audit 2026-08 (5) :
        Volume_Vol_Interaction, Vol_Regime_Pctile, ATR_Expansion,
        Momentum_Accel, VIX_Proxy_Z

Rationale des features V2
--------------------------
Ces 5 features ciblent explicitement les angles morts identifiés dans
l'audit : la capacité du modèle à distinguer les régimes "calmes"
(mean-reversion) des régimes "de cascade" (momentum/crash) et à détecter
les impulsions de volume avant qu'elles ne se traduisent en mouvement de
prix. Voir docs/AUDIT_QUANTLAB_2026.md, section Axe 1.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers techniques
# ---------------------------------------------------------------------------

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calcule le RSI (Relative Strength Index) sur `period` barres."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd_signal(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """Retourne la ligne Signal du MACD normalisée par le prix."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    # Histogramme normalisé par le prix pour comparaison cross-actifs
    return (macd_line - signal_line) / series


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range normalisé par le Close (ATR%)."""
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift(1)).abs()
    low_close = (df['Low'] - df['Close'].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.ewm(span=period, adjust=False).mean()
    return atr / df['Close']


def _zscore(series: pd.Series, window: int = 20) -> pd.Series:
    """Z-Score glissant sur `window` barres."""
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std.replace(0, np.nan)


def _volume_ratio(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Volume courant / moyenne mobile du volume (proxy de pression)."""
    if 'Volume' not in df.columns:
        return pd.Series(np.nan, index=df.index)
    avg_vol = df['Volume'].rolling(window).mean()
    return df['Volume'] / avg_vol.replace(0, np.nan)


def _market_regime(df: pd.DataFrame, sma_period: int = 200) -> pd.Series:
    """Régime Bull (1) / Bear (0) basé sur SMA 200."""
    sma = df['Close'].rolling(sma_period).mean()
    return (df['Close'] > sma).astype(int)


# ---------------------------------------------------------------------------
# Helpers techniques — Features V2 (Axe 1, audit 2026-08)
# ---------------------------------------------------------------------------

def _volume_vol_interaction(volume_ratio: pd.Series, vol_20d: pd.Series) -> pd.Series:
    """
    Interaction Volume x Volatilité.

    Un pic de volume (Volume_Ratio > 1) combiné à une volatilité déjà élevée
    (Vol_20d) est un signal beaucoup plus fort de retournement/accélération
    qu'un pic de volume isolé en marché calme. XGBoost capture nativement
    les interactions entre variables via ses splits successifs, mais leur
    fournir le produit explicitement accélère la convergence et réduit la
    profondeur d'arbre nécessaire (cohérent avec max_depth=3 anti-overfitting).
    """
    return volume_ratio.fillna(1.0) * vol_20d


def _vol_regime_percentile(vol_20d: pd.Series, window: int = 252) -> pd.Series:
    """
    Percentile rang (0-1) de la volatilité réalisée 20j sur 1 an glissant.

    Proxy de "régime VIX" construit uniquement à partir des données OHLCV déjà
    disponibles (pas de nouvelle dépendance externe fragile pour le script
    live 21h55). Proche de 1.0 = régime de stress/forte vol (haut du VIX
    historique) ; proche de 0.0 = régime calme (bas du VIX historique).
    """
    return vol_20d.rolling(window, min_periods=60).rank(pct=True)


def _atr_expansion(atr_norm: pd.Series, window: int = 50) -> pd.Series:
    """
    Ratio d'expansion de l'ATR : ATR courant / ATR moyen sur `window` jours.

    > 1.3  : la volatilité est en expansion rapide -> régime de cascade
             probable (momentum, corrélations qui explosent, stop-loss en
             chaîne). Le modèle doit apprendre à faire confiance au momentum
             plutôt qu'au mean-reversion dans ce régime.
    < 0.8  : la volatilité se contracte -> régime calme, propice au
             mean-reversion (RSI, Z-Score) qui domine le reste du temps.
    """
    baseline = atr_norm.rolling(window, min_periods=20).mean()
    return atr_norm / baseline.replace(0, np.nan)


def _momentum_acceleration(momentum_20: pd.Series, lag: int = 5) -> pd.Series:
    """
    Accélération du momentum : variation du Momentum_20 sur `lag` jours.

    Un momentum élevé mais qui décélère (accélération négative) précède
    souvent un essoufflement / retournement. Un momentum qui s'accélère à la
    hausse est un filtre d'impulsion classique (breakout confirmé plutôt que
    faux signal). Complémentaire à Momentum_20/50 qui ne capturent que le
    niveau, pas la dérivée.
    """
    return momentum_20 - momentum_20.shift(lag)


def _vix_proxy_zscore(atr_expansion: pd.Series, window: int = 252) -> pd.Series:
    """
    Z-Score du régime de volatilité — proxy "VIX" interne au marché tradé.

    Standardise `ATR_Expansion` sur une fenêtre d'un an pour obtenir un score
    comparable à travers le temps et les actifs (indépendant du niveau de prix
    ou du régime de vol moyen d'une période donnée). Un Z-Score > 2 est
    l'équivalent d'un "VIX > 30" relatif à l'actif tradé lui-même : la
    stratégie peut s'en servir comme filtre de coupe-circuit (voir
    Axe 3 / gestion du risque dans le rapport d'audit).
    """
    mean = atr_expansion.rolling(window, min_periods=60).mean()
    std = atr_expansion.rolling(window, min_periods=60).std()
    return (atr_expansion - mean) / std.replace(0, np.nan)


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def build_feature_set(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """
    Calcule l'ensemble complet des 13 indicateurs techniques.

    Parameters
    ----------
    df : pd.DataFrame
        Données OHLCV avec colonnes ['Open', 'High', 'Low', 'Close', 'Volume'].
    is_training : bool
        Si True, calcule et droppe les NaN sur la Target (pour l'entraînement).
        Si False, conserve la dernière bougie live pour l'inférence temps réel.

    Returns
    -------
    pd.DataFrame
        DataFrame enrichi avec les features.
    """
    out = df.copy()

    # ----- Features originales (7) -----
    out['Log_Return'] = np.log(out['Close'] / out['Close'].shift(1))
    out['Vol_10d'] = out['Log_Return'].rolling(10).std() * np.sqrt(252)
    out['Vol_20d'] = out['Log_Return'].rolling(20).std() * np.sqrt(252)
    out['Vol_50d'] = out['Log_Return'].rolling(50).std() * np.sqrt(252)
    out['SMA_20'] = out['Close'].rolling(20).mean()
    out['SMA_50'] = out['Close'].rolling(50).mean()
    out['Momentum_20'] = out['Close'] / out['SMA_20']
    out['Momentum_50'] = out['Close'] / out['SMA_50']
    out['Range_Ratio'] = (out['High'] - out['Low']) / out['Close']

    # ----- Features enrichies (6) -----
    out['RSI_14'] = _rsi(out['Close'], 14)
    out['MACD_Signal'] = _macd_signal(out['Close'])
    out['ATR_14_norm'] = _atr(out, 14)
    out['ZScore_Return'] = _zscore(out['Log_Return'], 20)
    out['Volume_Ratio'] = _volume_ratio(out, 20)
    out['Market_Regime'] = _market_regime(out, 200)

    # ----- Features V2 — Axe 1 audit 2026-08 (5) -----
    out['Volume_Vol_Interaction'] = _volume_vol_interaction(out['Volume_Ratio'], out['Vol_20d'])
    out['Vol_Regime_Pctile'] = _vol_regime_percentile(out['Vol_20d'], window=252)
    out['ATR_Expansion'] = _atr_expansion(out['ATR_14_norm'], window=50)
    out['Momentum_Accel'] = _momentum_acceleration(out['Momentum_20'], lag=5)
    out['VIX_Proxy_Z'] = _vix_proxy_zscore(out['ATR_Expansion'], window=252)

    # ----- Target (décalage vers le futur) -----
    out['Target_Return_1d'] = out['Log_Return'].shift(-1)
    out['Target_Binary'] = (out['Target_Return_1d'] > 0).astype(int)

    if is_training:
        out.dropna(inplace=True)
    else:
        # En mode inférence, on ne droppe que si une feature explicative est NaN.
        # On vérifie sur FEATURES_V2_ALL (18) et non plus seulement FEATURES_ENRICHED
        # (13) : sinon la dernière bougie live pourrait être conservée alors que les
        # nouvelles features V2 (qui ont un warmup plus long, ~252j pour
        # Vol_Regime_Pctile/VIX_Proxy_Z) sont encore NaN, et un modèle entraîné avec
        # les features V2 recevrait silencieusement des NaN en production.
        out.dropna(subset=FEATURES_V2_ALL, inplace=True)

    return out


# ---------------------------------------------------------------------------
# Liste des features exportée
# ---------------------------------------------------------------------------

FEATURES_BASE = [
    'Log_Return', 'Vol_10d', 'Vol_20d', 'Vol_50d',
    'Momentum_20', 'Momentum_50', 'Range_Ratio'
]

FEATURES_ENRICHED = FEATURES_BASE + [
    'RSI_14', 'MACD_Signal', 'ATR_14_norm',
    'ZScore_Return', 'Volume_Ratio', 'Market_Regime'
]

# Nouvelles features V2 (Axe 1, audit 2026-08) — voir helpers ci-dessus.
FEATURES_V2 = [
    'Volume_Vol_Interaction', 'Vol_Regime_Pctile', 'ATR_Expansion',
    'Momentum_Accel', 'VIX_Proxy_Z',
]

# Ensemble complet (18) — à utiliser pour tout nouvel entraînement.
# FEATURES_ENRICHED (13) reste inchangé pour ne pas casser les modèles .pkl
# déjà entraînés/sauvegardés (ils embarquent leur propre liste `features`
# dans le pickle et ne dépendent donc pas de cette constante au chargement).
FEATURES_V2_ALL = FEATURES_ENRICHED + FEATURES_V2
