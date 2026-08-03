"""
feature_engineering.py
=======================
Pipeline de features enrichies pour QuantLab.
Produit 13 features depuis un DataFrame OHLCV brut.

Features:
    Originales (7): Log_Return, Vol_10d, Vol_20d, Vol_50d,
                    Momentum_20, Momentum_50, Range_Ratio
    Enrichies  (6): RSI_14, MACD_Signal, ATR_14_norm,
                    ZScore_Return, Volume_Ratio, Market_Regime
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

    # ----- Target (décalage vers le futur) -----
    out['Target_Return_1d'] = out['Log_Return'].shift(-1)
    out['Target_Binary'] = (out['Target_Return_1d'] > 0).astype(int)

    if is_training:
        out.dropna(inplace=True)
    else:
        # En mode inférence, on ne droppe que si une feature explicative est NaN
        out.dropna(subset=FEATURES_ENRICHED, inplace=True)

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
