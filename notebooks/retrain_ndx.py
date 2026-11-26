# -*- coding: utf-8 -*-
"""
retrain_ndx.py
==============
Re-entraîne le modèle XGBoost sur l'indice brut NASDAQ 100 (^NDX)
et sauvegarde le modèle dans data/processed/xgb_nasdaq_latest.pkl.

Usage
-----
    python notebooks/retrain_ndx.py

Ce script remplace l'exécution du notebook Jupyter pour le réentraînement.
Il télécharge ~25 ans de ^NDX via yfinance, applique le feature engineering
complet, effectue la Walk-Forward Validation et sauvegarde le modèle final.
"""

import sys
import os
import pickle
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score

warnings.filterwarnings("ignore")

# Force UTF-8 Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH     = str(PROJECT_ROOT / "src")
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
MODEL_PKL    = DATA_PROC / "xgb_nasdaq_latest.pkl"
NDX_CSV      = DATA_RAW / "nasdaq100_ndx_historical.csv"

DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROC.mkdir(parents=True, exist_ok=True)

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from features.feature_engineering import build_feature_set, FEATURES_ENRICHED
from models.xgb_walkforward import (
    XGBWalkForwardEngine,
    XGB_PARAMS_CONSERVATIVE,
    filter_correlated_features,
)

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
SYMBOL        = "^NDX"          # Indice NASDAQ 100 brut (~28 000 pts)
START_DATE    = "2000-01-01"    # 25 ans d'historique pour le WF
TRAIN_WINDOW  = 252 * 5         # 5 ans d'entraînement par fold
TEST_WINDOW   = 21              # 1 mois de prédiction par fold
CORR_THRESH   = 0.90
CONF_THRESH   = 0.54


def sep(char="-", w=62):
    return char * w


def banner(title):
    inner = f"  {title}  "
    pad   = (62 - len(inner)) // 2
    return "-" * pad + inner + "-" * (62 - pad - len(inner))


# ---------------------------------------------------------------------------
# 1. Téléchargement ^NDX
# ---------------------------------------------------------------------------
print(f"\n{sep('=')}")
print("  QuantLab -- Retraining XGBoost sur ^NDX (NASDAQ 100 Index)")
print(f"{sep('=')}\n")

print(banner("ETAPE 1 / 4 : TELECHARGEMENT ^NDX"))

# Force le re-téléchargement si le CSV existe (pour avoir les données fraîches)
print(f"  Telechargement {SYMBOL} depuis {START_DATE} via yfinance...")
raw = yf.download(SYMBOL, start=START_DATE, auto_adjust=True, progress=False)

if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.droplevel(1)

raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
raw.index = pd.to_datetime(raw.index).tz_localize(None)
raw.index.name = "Date"

# ^NDX n'a pas de volume réel — on remplit avec NaN
if raw["Volume"].sum() == 0 or raw["Volume"].isna().all():
    raw["Volume"] = float("nan")

raw.ffill(inplace=True)
raw.dropna(subset=["Close"], inplace=True)

# BUGFIX (audit 2026-08) : si yfinance échoue silencieusement (réseau,
# rate-limit, panne Yahoo), `raw` peut être vide ou anormalement court à ce
# stade. L'ancien code écrivait `raw.to_csv(NDX_CSV)` SANS AUCUNE
# vérification, ce qui écrasait le CSV historique (des dizaines de milliers
# de lignes) par un fichier vide ou tronqué — perte de données silencieuse
# et destructive. On vérifie maintenant explicitement avant d'écrire, et on
# n'écrase jamais un historique plus long par un téléchargement plus court.
MIN_EXPECTED_ROWS = 500  # ~2 ans de bourse — bien en dessous de l'historique normal
if raw.empty or len(raw) < MIN_EXPECTED_ROWS:
    raise RuntimeError(
        f"Telechargement {SYMBOL} invalide ou incomplet ({len(raw)} lignes, "
        f"minimum attendu {MIN_EXPECTED_ROWS}). Le CSV existant "
        f"({NDX_CSV}) n'a PAS ete ecrase. Verifiez la connexion reseau et "
        f"relancez le script."
    )
if NDX_CSV.exists():
    existing_rows = sum(1 for _ in open(NDX_CSV, "r", encoding="utf-8")) - 1  # -1 header
    if existing_rows > len(raw):
        raise RuntimeError(
            f"Telechargement {SYMBOL} ({len(raw)} lignes) plus court que le "
            f"CSV existant ({existing_rows} lignes) -> tres probablement un "
            f"telechargement partiel. Le CSV existant n'a PAS ete ecrase."
        )

# Sauvegarde CSV (uniquement si les vérifications ci-dessus sont passées)
raw.to_csv(NDX_CSV)
print(f"  [OK] {len(raw)} barres NDX ({raw.index[0].date()} -> {raw.index[-1].date()})")
print(f"  [OK] CSV sauvegarde : {NDX_CSV.relative_to(PROJECT_ROOT)}")
print(f"  Close actuel : {raw['Close'].iloc[-1]:,.2f} pts")

# ---------------------------------------------------------------------------
# 2. Feature Engineering
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 2 / 4 : FEATURE ENGINEERING (13 indicateurs)')}")

df = build_feature_set(raw, is_training=True)
features_final = filter_correlated_features(df, FEATURES_ENRICHED, threshold=CORR_THRESH)
print(f"  [OK] {len(df)} jours apres dropna")
print(f"  Features retenues ({len(features_final)}) : {features_final}")

# ---------------------------------------------------------------------------
# 3. Walk-Forward Validation
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 3 / 4 : WALK-FORWARD VALIDATION (XGBoost)')}")
print(f"  Train window : {TRAIN_WINDOW} jours (~5 ans)")
print(f"  Test window  : {TEST_WINDOW}  jours (~1 mois)")
print(f"  Folds estimes : ~{(len(df) - TRAIN_WINDOW) // TEST_WINDOW}")
print()

engine = XGBWalkForwardEngine(
    train_window=TRAIN_WINDOW,
    test_window=TEST_WINDOW,
    features=features_final,
    params=XGB_PARAMS_CONSERVATIVE,
    corr_threshold=CORR_THRESH,
    confidence_threshold=CONF_THRESH,
    verbose=True,
)
engine.fit_predict(df)

# Métriques WF
auc      = engine.get_auc()
win_rate = engine.get_win_rate()
n_trades = engine.get_n_trades()
print(f"\n  [WF] AUC       : {auc:.4f}")
print(f"  [WF] Win Rate  : {win_rate:.2f}%")
print(f"  [WF] N Trades  : {n_trades}")

# Rendement cumulé WF
strat_returns = engine.strategy_returns_
cum_return = (1 + strat_returns).prod() - 1
print(f"  [WF] Rendement cumulé stratégie (OOS) : {cum_return*100:+.2f}%")

# ---------------------------------------------------------------------------
# 4. Entraînement du modèle final (5 dernières années)
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 4 / 4 : MODELE FINAL + SAUVEGARDE')}")

n_train     = TRAIN_WINDOW
X_final     = df[features_final].iloc[-n_train:]
y_final     = df["Target_Binary"].iloc[-n_train:]
val_size    = max(1, int(len(X_final) * 0.15))

final_model = xgb.XGBClassifier(**XGB_PARAMS_CONSERVATIVE)
final_model.fit(
    X_final, y_final,
    eval_set=[(X_final.iloc[-val_size:], y_final.iloc[-val_size:])],
    verbose=False,
)

# Validation sur la fenêtre de validation
y_val_pred = final_model.predict(X_final.iloc[-val_size:])
val_acc    = accuracy_score(y_final.iloc[-val_size:], y_val_pred)
print(f"  Accuracy validation (15% fin) : {val_acc*100:.2f}%")

# Sauvegarde
payload = {
    "model":       final_model,
    "features":    features_final,
    "trained_on":  datetime.now().strftime("%Y-%m-%d %H:%M"),
    "symbol":      SYMBOL,
    "n_train":     n_train,
    "val_accuracy": round(val_acc, 4),
}
with open(MODEL_PKL, "wb") as f:
    pickle.dump(payload, f)

print(f"  [OK] Modele sauvegarde : {MODEL_PKL.relative_to(PROJECT_ROOT)}")

# Signal du dernier jour
last_row     = df[features_final].iloc[[-1]]
prob_live    = float(final_model.predict_proba(last_row)[0, 1])
close_live   = float(df["Close"].iloc[-1])
date_live    = df.index[-1].strftime("%Y-%m-%d")

# ATR brut
hl  = raw["High"] - raw["Low"]
hpc = (raw["High"] - raw["Close"].shift(1)).abs()
lpc = (raw["Low"]  - raw["Close"].shift(1)).abs()
tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
atr = tr.ewm(span=14, adjust=False).mean()
atr_live = float(atr.iloc[-1])

sl_live = round(close_live - atr_live, 2)
tp_live = round(close_live + 2 * atr_live, 2)
verdict = "BUY" if prob_live >= CONF_THRESH else "CASH"

print(f"\n{sep('=')}")
print("  SIGNAL LIVE ^NDX -- DERNIER JOUR")
print(sep("="))
print(f"  Date         : {date_live}")
print(f"  Close ^NDX   : {close_live:,.2f} pts")
print(f"  ATR(14)      : {atr_live:,.2f} pts")
print(f"  Probabilite  : {prob_live*100:.1f}%")
print(f"  Verdict      : {verdict}")
print(f"  SL           : {sl_live:,.2f} pts")
print(f"  TP           : {tp_live:,.2f} pts")
print(sep("="))
print()
