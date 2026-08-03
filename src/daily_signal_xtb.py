# -*- coding: utf-8 -*-
"""
daily_signal_xtb.py
====================
Signal quotidien NASDAQ 100 - Mode Semi-Automatique XTB (xStation 5)
Version : 2.0 - Architecture simplifiee, zero dependance broker externe.

Dépendances : yfinance, xgboost, pandas, numpy
Modèle      : models/saved_models/xgb_nasdaq_latest.pkl
              (ou data/processed/xgb_nasdaq_latest.pkl en fallback)

Usage
-----
    python src/daily_signal_xtb.py

Pipeline :
  1. Télécharge l'historique frais du NASDAQ 100 via yfinance (QQQ)
  2. Calcule les 13 features techniques (build_feature_set)
  3. Charge le modèle XGBoost entraîné
  4. Calcule la probabilité de rebond → verdict BUY / CASH
  5. Calcule l'ATR(14) brut et les niveaux SL / TP exacts
  6. Affiche le rapport d'action pour xStation 5 (niveaux à copier-coller)
  7. Journalise le signal dans data/daily_signals_history.json
"""

import sys
import os
import json
import pickle
import warnings
from pathlib import Path
from datetime import datetime

# Force UTF-8 sur stdout/stderr pour eviter cp1252 sur Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chemins du projet
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH     = str(PROJECT_ROOT / "src")

# Recherche du modèle dans les deux emplacements possibles
MODEL_PATHS = [
    PROJECT_ROOT / "models" / "saved_models" / "xgb_nasdaq_latest.pkl",
    PROJECT_ROOT / "data"   / "processed"    / "xgb_nasdaq_latest.pkl",
]

HISTORY_FILE = PROJECT_ROOT / "data" / "daily_signals_history.json"

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from features.feature_engineering import build_feature_set, FEATURES_ENRICHED

# ---------------------------------------------------------------------------
# Paramètres Stratégie
# ---------------------------------------------------------------------------
CONFIDENCE_THRESH = 0.54     # Seuil BUY minimum
CAPITAL_EUR       = 1_000.0  # Capital de référence en EUR
SYMBOL_YF         = "^NDX"   # Indice NASDAQ 100 brut (~28 000 pts) - yfinance
SYMBOL_XTB        = "US100"  # Ticker dans xStation 5

# Mapping probabilité -> micro-lots XTB
# 0.01 lot par défaut, 0.02 si proba > 58% (Levier 1:2 XTB minimum)
LOT_TABLE = [
    (0.58, 1.00, 0.02),   # proba > 58% -> 0.02 lots
    (0.54, 0.58, 0.01),   # 54% <= p < 58% -> 0.01 lot
]


# ---------------------------------------------------------------------------
# Couleurs ANSI Terminal
# ---------------------------------------------------------------------------
class C:
    GREEN   = "\033[92m"
    RED     = "\033[91m"
    YELLOW  = "\033[93m"
    CYAN    = "\033[96m"
    MAGENTA = "\033[95m"
    WHITE   = "\033[97m"
    BOLD    = "\033[1m"
    RESET   = "\033[0m"
    DIM     = "\033[2m"


def clr(text: str, *codes) -> str:
    return "".join(codes) + str(text) + C.RESET


def sep(char="-", width=62) -> str:
    return clr(char * width, C.DIM)


def hdr(title: str, width=62) -> str:
    inner = f"  {title}  "
    pad   = (width - len(inner)) // 2
    line  = "-" * pad + inner + "-" * (width - pad - len(inner))
    return clr(line, C.CYAN, C.BOLD)


def row(label: str, value: str, val_color: str = C.WHITE) -> str:
    return f"  {clr(label + ' :', C.DIM):<34}{clr(value, val_color, C.BOLD)}"


# ---------------------------------------------------------------------------
# 1. Téléchargement des données (yfinance)
# ---------------------------------------------------------------------------

def fetch_market_data(symbol: str = SYMBOL_YF, lookback_years: int = 7) -> pd.DataFrame:
    """
    Télécharge l'historique OHLCV via yfinance.
    Retourne un DataFrame [Open, High, Low, Close, Volume].
    """
    print(clr(f"  [yfinance] Téléchargement {symbol} ({lookback_years} ans)...", C.DIM))

    end_dt   = datetime.today()
    start_dt = end_dt.replace(year=end_dt.year - lookback_years)

    ticker = yf.Ticker(symbol)
    df = ticker.history(
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
    )

    if df.empty:
        raise ValueError(f"yfinance : aucune donnée pour {symbol}.")

    df.index = pd.to_datetime(df.index).tz_localize(None)

    # Normalisation colonnes (yfinance renvoie parfois MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # ^NDX n'a pas de volume reel -> on remplace les zeros par NaN
    if "Volume" in df.columns and df["Volume"].sum() == 0:
        df["Volume"] = float("nan")

    df.dropna(subset=["Close"], inplace=True)

    print(clr(
        f"  [OK] {len(df)} barres chargées "
        f"({df.index[0].date()} -> {df.index[-1].date()})",
        C.GREEN,
    ))
    return df


# ---------------------------------------------------------------------------
# 2. ATR brut (en points absolus de prix)
# ---------------------------------------------------------------------------

def compute_atr_raw(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR Wilder en valeur absolue de prix (EWM span=period)."""
    hl  = df["High"] - df["Low"]
    hpc = (df["High"] - df["Close"].shift(1)).abs()
    lpc = (df["Low"]  - df["Close"].shift(1)).abs()
    tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    atr.name = f"ATR_{period}"
    return atr


# ---------------------------------------------------------------------------
# 3. Chargement du modèle XGBoost
# ---------------------------------------------------------------------------

def load_model() -> tuple:
    """
    Charge le modèle XGBoost sauvegardé.
    Retourne (model, features_list, trained_on_str).
    """
    model_path = None
    for path in MODEL_PATHS:
        if path.exists():
            model_path = path
            break

    if model_path is None:
        raise FileNotFoundError(
            "Modele introuvable. Chemins recherches :\n"
            + "\n".join(f"  - {p}" for p in MODEL_PATHS)
            + "\n\nEntraine d'abord le modele avec :\n"
            + "  python src/models/xgb_walkforward.py"
        )

    print(clr(f"  [Modele] {model_path.relative_to(PROJECT_ROOT)}", C.DIM))
    with open(model_path, "rb") as f:
        saved = pickle.load(f)

    model      = saved["model"]
    features   = saved.get("features", FEATURES_ENRICHED)
    trained_on = saved.get("trained_on", "N/A")
    print(clr(f"  [OK] Modele charge (entraine le : {trained_on})", C.GREEN))
    return model, features, trained_on


# ---------------------------------------------------------------------------
# 4. Sizing XTB
# ---------------------------------------------------------------------------

def get_lots(prob: float) -> float:
    """Retourne le nombre de micro-lots selon la probabilité."""
    if prob < CONFIDENCE_THRESH:
        return 0.00
    for p_min, p_max, lots in LOT_TABLE:
        if p_min <= prob < p_max:
            return lots
    return LOT_TABLE[0][2]  # securite p >= 1.0


def get_verdict(prob: float) -> str:
    return "BUY" if prob >= CONFIDENCE_THRESH else "CASH"


# ---------------------------------------------------------------------------
# 5. Journalisation JSON
# ---------------------------------------------------------------------------

def log_signal(record: dict) -> None:
    """Ajoute le signal du jour dans data/daily_signals_history.json."""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    history: list = []
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except (json.JSONDecodeError, ValueError):
            history = []

    # Evite doublon meme jour
    today   = record["date"]
    history = [h for h in history if h.get("date") != today]
    history.append(record)
    history.sort(key=lambda x: x["date"])

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(clr(
        f"  [OK] Signal journalise -> {HISTORY_FILE.relative_to(PROJECT_ROOT)}",
        C.DIM,
    ))


# ---------------------------------------------------------------------------
# 6. Rapport d'action XTB (terminal)
# ---------------------------------------------------------------------------

def print_xtb_report(
    date_str:   str,
    close:      float,
    high:       float,
    low:        float,
    atr_raw:    float,
    prob:       float,
    verdict:    str,
    sl:         float,
    tp:         float,
    lots:       float,
    trained_on: str = "N/A",
) -> None:
    """Affiche le rapport complet d'action XTB dans le terminal."""

    W   = 62
    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    sig_color  = C.GREEN if verdict == "BUY" else C.RED
    prob_color = (
        C.GREEN  if prob >= 0.58 else
        C.YELLOW if prob >= CONFIDENCE_THRESH else
        C.RED
    )

    sl_pct  = (close - sl) / close * 100
    tp_pct  = (tp - close) / close * 100
    exp_eur = lots * CAPITAL_EUR * 2  # Levier 1:2

    lines = [
        "",
        clr("=" * W, C.CYAN),
        clr("  QuantLab  |  Signal XTB Semi-Automatique  |  NASDAQ 100", C.BOLD, C.WHITE),
        clr(f"  {now}  |  Source : yfinance ({SYMBOL_YF} -> US100)", C.DIM),
        clr("=" * W, C.CYAN),
        "",

        # --- Section Marche ---
        hdr("MARCHE DU JOUR -- ^NDX / US100 (~28 000 pts)", W),
        row("Actif  yfinance / XTB",  f"{SYMBOL_YF}  /  {SYMBOL_XTB}"),
        row("Date bougie analysee",   date_str),
        row("Cloture ^NDX (pts)",     f"{close:,.2f} pts"),
        row("Haut / Bas du jour",     f"{high:,.2f}  /  {low:,.2f} pts"),
        row("ATR(14) brut",           f"{atr_raw:,.2f} pts  ({atr_raw/close*100:.2f}% du close)"),
        "",

        # --- Signal XGBoost ---
        hdr("SIGNAL XGBOOST", W),
        row("Modele entraine le",      trained_on),
        row("Probabilite de rebond",   f"{prob*100:.1f}%", prob_color),
        row("Seuil activation BUY",    f"{CONFIDENCE_THRESH*100:.0f}%", C.DIM),
        row("Verdict",
            "[BUY]  LONG US100" if verdict == "BUY" else "[CASH] Aucune position",
            sig_color),
        "",
    ]

    # --- Bloc BUY ---
    if verdict == "BUY":
        lines += [
            hdr("ACTION MANUELLE  --  COPIER DANS xSTATION 5", W),
            sep("-", W),
            row("  Actif a chercher",         f"{SYMBOL_XTB}", C.YELLOW),
            row("  Action",                   "ACHETER  (LONG)", C.GREEN),
            row("  Volume",                   f"{lots:.2f} micro-lots", C.GREEN),
            row("  Prix indicatif ^NDX",       f"{close:,.2f} pts"),
            sep("-", W),
            row("  STOP-LOSS  (SL) -- saisir",
                f"{sl:,.2f} pts   (-{sl_pct:.2f}%  = -{atr_raw:,.0f} pts)",
                C.RED),
            row("  TAKE-PROFIT (TP) -- saisir",
                f"{tp:,.2f} pts   (+{tp_pct:.2f}%  = +{atr_raw*2:,.0f} pts)",
                C.GREEN),
            sep("-", W),
            row("  Exposition totale",         f"~{exp_eur:,.0f} EUR  (Levier 1:2 XTB)", C.YELLOW),
            row("  Ratio Risque / Recompense", "1 : 2   (SL = 1xATR  /  TP = 2xATR)"),
            "",
        ]

        if lots == 0.02:
            lines += [
                clr(
                    f"  [!] SIGNAL FORT  (proba > 58%)  -->  Volume 0.02 lots recommande",
                    C.MAGENTA, C.BOLD,
                ),
                "",
            ]

    # --- Bloc CASH ---
    else:
        lines += [
            hdr("ACTION MANUELLE  --  DECISION DU JOUR", W),
            sep("─", W),
            clr("  CASH  --  NE RIEN OUVRIR AUJOURD'HUI", C.RED, C.BOLD),
            "",
            clr(f"  Probabilite ({prob*100:.1f}%) inferieure au seuil ({CONFIDENCE_THRESH*100:.0f}%).", C.DIM),
            clr("  Edge insuffisant -- rester liquide.", C.DIM),
            clr("  Si une position est encore ouverte depuis hier,", C.DIM),
            clr("  fermer manuellement dans xStation 5.", C.DIM),
            "",
        ]

    # --- Memo calculs ---
    lines += [
        hdr("MEMO CALCULS SL / TP", W),
        row("SL = ^NDX Close - 1xATR",
            f"{close:,.2f} - {atr_raw:,.2f} = {sl:,.2f} pts", C.RED),
        row("TP = ^NDX Close + 2xATR",
            f"{close:,.2f} + {2*atr_raw:,.2f} = {tp:,.2f} pts", C.GREEN),
        row("Risque max (1R)",
            f"~{CAPITAL_EUR * sl_pct / 100:.0f} EUR  ({sl_pct:.2f}%)", C.RED),
        row("Gain potentiel (2R)",
            f"~{CAPITAL_EUR * tp_pct / 100:.0f} EUR  ({tp_pct:.2f}%)", C.GREEN),
        row("Journal signals",
            str(HISTORY_FILE.relative_to(PROJECT_ROOT))),
        "",
        clr("=" * W, C.CYAN),
        "",
    ]

    # Encode-safe print (Windows cp1252 fallback)
    output = "\n".join(str(ln) for ln in lines)
    print(output)


# ---------------------------------------------------------------------------
# 7. Pipeline Principal
# ---------------------------------------------------------------------------

def run() -> dict:
    """Execute le pipeline complet et genere le rapport XTB."""

    print(f"\n{clr('=' * 62, C.CYAN)}")
    print(clr("  QuantLab  --  daily_signal_xtb.py  --  v2.0", C.BOLD))
    print(clr("  Mode : Semi-Automatique XTB | Zero dependance broker", C.DIM))
    print(f"{clr('=' * 62, C.CYAN)}\n")

    # === [1] Données marché ===
    print(clr("[1/4] Telechargement donnees marche (yfinance)...", C.WHITE))
    df_raw = fetch_market_data(SYMBOL_YF, lookback_years=7)

    # === [2] Feature Engineering ===
    print(clr("[2/4] Calcul des 13 features techniques...", C.WHITE))
    df = build_feature_set(df_raw, is_training=False)

    # === [3] Modele + Inférence ===
    print(clr("[3/4] Chargement modele XGBoost + inference...", C.WHITE))
    model, features_used, trained_on = load_model()

    features_available = [f for f in features_used if f in df.columns]
    last_row = df[features_available].iloc[[-1]]
    prob     = float(model.predict_proba(last_row)[0, 1])

    # === [4] ATR + SL / TP ===
    print(clr("[4/4] Calcul ATR(14) et niveaux SL / TP...", C.WHITE))
    atr_series  = compute_atr_raw(df_raw, period=14)
    atr_raw_val = float(atr_series.iloc[-1])

    close = float(df["Close"].iloc[-1])
    high  = float(df["High"].iloc[-1])
    low   = float(df["Low"].iloc[-1])

    sl = round(close - 1.0 * atr_raw_val, 2)
    tp = round(close + 2.0 * atr_raw_val, 2)

    verdict  = get_verdict(prob)
    lots     = get_lots(prob)
    date_str = df.index[-1].strftime("%Y-%m-%d")

    # === Rapport terminal ===
    print_xtb_report(
        date_str=date_str,
        close=close,
        high=high,
        low=low,
        atr_raw=atr_raw_val,
        prob=prob,
        verdict=verdict,
        sl=sl,
        tp=tp,
        lots=lots,
        trained_on=trained_on,
    )

    # === Journalisation JSON ===
    record = {
        "date":        date_str,
        "generated":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "symbol":      SYMBOL_YF,
        "close":       round(close, 2),
        "atr_14":      round(atr_raw_val, 2),
        "probability": round(prob * 100, 2),
        "verdict":     verdict,
        "lots":        lots,
        "sl":          sl,
        "tp":          tp,
    }
    log_signal(record)

    return record


# ---------------------------------------------------------------------------
# Entrée principale
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    result = run()
    sys.exit(0)
