# -*- coding: utf-8 -*-
"""
retrain_ndx_v2.py
==================
Ré-entraîne le modèle XGBoost "V2" (audit 2026-08) sur ^NDX avec :
  - Les 18 features (13 historiques + 5 nouvelles, Axe 1 de l'audit)
  - Des hyperparamètres choisis par tune_hyperparameters() (Axe 2), pas
    devinés à la main — recherche walk-forward imbriquée sur la tranche
    d'entraînement uniquement (jamais sur les données les plus récentes)
  - Le sizing Kelly dynamique (Axe 3) est géré séparément par
    risk/kelly_sizer.py, ce script ne concerne que le modèle prédictif.

IMPORTANT — CE SCRIPT NE REMPLACE PAS LE MODÈLE DE PRODUCTION
---------------------------------------------------------------
Ce script sauvegarde le modèle V2 dans un fichier SÉPARÉ
(`xgb_nasdaq_v2_latest.pkl`), à côté de `xgb_nasdaq_latest.pkl` (production,
utilisé par daily_signal_xtb.py et live_signal_high_pnl.py). C'est un choix
délibéré : un système qui exécute de l'argent réel via XTB ne doit jamais
voir son modèle remplacé silencieusement par un script d'expérimentation.

Pour activer le modèle V2 en production, après avoir vérifié ses métriques
OOS ci-dessous (voir docs/AUDIT_QUANTLAB_2026.md, Axe 2) :
  1. Comparez les métriques V2 vs production sur plusieurs runs / périodes.
  2. Si satisfaisant, copiez manuellement xgb_nasdaq_v2_latest.pkl vers
     xgb_nasdaq_latest.pkl (ou modifiez MODEL_PATHS dans daily_signal_xtb.py
     pour pointer explicitement vers le fichier V2).

Usage
-----
    python notebooks/retrain_ndx_v2.py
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH     = str(PROJECT_ROOT / "src")
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
MODEL_PKL_V2 = DATA_PROC / "xgb_nasdaq_v2_latest.pkl"
NDX_CSV      = DATA_RAW / "nasdaq100_ndx_historical.csv"

DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROC.mkdir(parents=True, exist_ok=True)

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from features.feature_engineering import build_feature_set, FEATURES_V2_ALL
from models.xgb_walkforward import (
    XGBWalkForwardEngine,
    XGB_PARAMS_V2,
    XGB_TUNING_GRID,
    filter_correlated_features,
    tune_hyperparameters,
)
from backtesting.performance import PerformanceAnalyzer

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
SYMBOL         = "^NDX"
START_DATE     = "2000-01-01"
TRAIN_WINDOW   = 252 * 3        # 3 ans — cohérent avec le tuning ci-dessous
TEST_WINDOW    = 21             # 1 mois
CORR_THRESH    = 0.90
CONF_THRESH    = 0.54
TUNE_HOLDOUT_FRACTION = 0.75    # tuning sur les 75% les plus anciens uniquement


def banner(title, w=66):
    inner = f"  {title}  "
    pad = (w - len(inner)) // 2
    return "-" * pad + inner + "-" * (w - pad - len(inner))


print("\n" + "=" * 66)
print("  QuantLab -- Retraining XGBoost V2 (Axe 1+2, audit 2026-08)")
print("=" * 66 + "\n")

# ---------------------------------------------------------------------------
# 1. Téléchargement ^NDX
# ---------------------------------------------------------------------------
print(banner("ETAPE 1 / 5 : TELECHARGEMENT ^NDX"))
raw = yf.download(SYMBOL, start=START_DATE, auto_adjust=True, progress=False)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.droplevel(1)
raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
raw.index = pd.to_datetime(raw.index).tz_localize(None)
raw.index.name = "Date"
if raw["Volume"].sum() == 0 or raw["Volume"].isna().all():
    raw["Volume"] = float("nan")
raw.ffill(inplace=True)
raw.dropna(subset=["Close"], inplace=True)

# BUGFIX (audit 2026-08) : ne jamais écraser le CSV historique par un
# téléchargement vide ou tronqué (panne réseau/Yahoo, rate-limit). Voir
# retrain_ndx.py pour le même correctif et son explication détaillée — ce
# bug existait dans les DEUX scripts et a été découvert en le déclenchant
# accidentellement pendant cet audit.
MIN_EXPECTED_ROWS = 500
if raw.empty or len(raw) < MIN_EXPECTED_ROWS:
    raise RuntimeError(
        f"Telechargement {SYMBOL} invalide ou incomplet ({len(raw)} lignes, "
        f"minimum attendu {MIN_EXPECTED_ROWS}). Le CSV existant "
        f"({NDX_CSV}) n'a PAS ete ecrase. Verifiez la connexion reseau et "
        f"relancez le script."
    )
if NDX_CSV.exists():
    existing_rows = sum(1 for _ in open(NDX_CSV, "r", encoding="utf-8")) - 1
    if existing_rows > len(raw):
        raise RuntimeError(
            f"Telechargement {SYMBOL} ({len(raw)} lignes) plus court que le "
            f"CSV existant ({existing_rows} lignes) -> tres probablement un "
            f"telechargement partiel. Le CSV existant n'a PAS ete ecrase."
        )

raw.to_csv(NDX_CSV)
print(f"  [OK] {len(raw)} barres NDX ({raw.index[0].date()} -> {raw.index[-1].date()})")

# ---------------------------------------------------------------------------
# 2. Feature Engineering V2 (18 features)
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 2 / 5 : FEATURE ENGINEERING V2 (18 indicateurs)')}")
df = build_feature_set(raw, is_training=True)
features_final = filter_correlated_features(df, FEATURES_V2_ALL, threshold=CORR_THRESH)
print(f"  [OK] {len(df)} jours apres dropna")
print(f"  Features retenues ({len(features_final)}) : {features_final}")

# ---------------------------------------------------------------------------
# 3. Tuning des hyperparametres (Axe 2) -- UNIQUEMENT sur la tranche
#    d'entrainement, jamais sur les donnees les plus recentes.
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 3 / 5 : TUNING HYPERPARAMETRES (walk-forward imbrique)')}")
boundary = int(len(df) * TUNE_HOLDOUT_FRACTION)
tuning_slice = df.iloc[:boundary]
print(f"  Tranche de tuning : {len(tuning_slice)} jours "
      f"({tuning_slice.index[0].date()} -> {tuning_slice.index[-1].date()})")
print(f"  Tranche holdout   : reste ({len(df) - boundary} jours, jamais vue par le tuning)")

best_params = tune_hyperparameters(
    tuning_slice, features_final,
    grid=XGB_TUNING_GRID,
    base_params=XGB_PARAMS_V2,
    n_val_folds=4,
    val_window=63,
    train_window=TRAIN_WINDOW,
    verbose=True,
)

# ---------------------------------------------------------------------------
# 4. Walk-Forward Validation OOS sur la tranche holdout uniquement
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 4 / 5 : WALK-FORWARD VALIDATION (holdout, jamais vu par le tuning)')}")
eval_slice = df.iloc[boundary - TRAIN_WINDOW:]

engine = XGBWalkForwardEngine(
    train_window=TRAIN_WINDOW,
    test_window=TEST_WINDOW,
    features=features_final,
    params=best_params,
    corr_threshold=CORR_THRESH,
    confidence_threshold=CONF_THRESH,
    verbose=True,
)
engine.fit_predict(eval_slice)

results_df = engine.to_results_df()
bench = eval_slice["Target_Return_1d"].loc[results_df.index]
analyzer = PerformanceAnalyzer(returns=engine.strategy_returns_, benchmark_returns=bench, risk_free_rate=0.04)

auc = engine.get_auc()
win_rate = engine.get_win_rate()
n_trades = engine.get_n_trades()
print(f"\n  [WF Holdout] AUC            : {auc:.4f}")
print(f"  [WF Holdout] Win Rate       : {win_rate:.2f}%")
print(f"  [WF Holdout] N Trades       : {n_trades}")
print(f"  [WF Holdout] CAGR           : {analyzer.annualized_return():.2f}%")
print(f"  [WF Holdout] Sharpe         : {analyzer.sharpe_ratio():.3f}")
print(f"  [WF Holdout] Max Drawdown   : {analyzer.max_drawdown()['pct']:.2f}%")
print(f"  [WF Holdout] Profit Factor  : {analyzer.profit_factor():.3f}")

# ---------------------------------------------------------------------------
# 5. Entraînement du modèle final (sur les TRAIN_WINDOW derniers jours,
#    avec les hyperparametres tunes) + sauvegarde SEPAREE (pas la prod)
# ---------------------------------------------------------------------------
print(f"\n{banner('ETAPE 5 / 5 : MODELE FINAL V2 + SAUVEGARDE (fichier separe)')}")

n_train  = TRAIN_WINDOW
X_final  = df[features_final].iloc[-n_train:]
y_final  = df["Target_Binary"].iloc[-n_train:]
val_size = max(1, int(len(X_final) * 0.15))

final_model = xgb.XGBClassifier(**best_params)
final_model.fit(
    X_final, y_final,
    eval_set=[(X_final.iloc[-val_size:], y_final.iloc[-val_size:])],
    verbose=False,
)

y_val_pred = final_model.predict(X_final.iloc[-val_size:])
val_acc = accuracy_score(y_final.iloc[-val_size:], y_val_pred)
print(f"  Accuracy validation (15% fin) : {val_acc*100:.2f}%")

payload = {
    "model":        final_model,
    "features":     features_final,
    "trained_on":   datetime.now().strftime("%Y-%m-%d %H:%M"),
    "symbol":       SYMBOL,
    "n_train":      n_train,
    "val_accuracy": round(val_acc, 4),
    "params":       best_params,
    "version":      "v2-audit-2026-08",
    "holdout_metrics": {
        "auc": round(auc, 4),
        "win_rate": round(win_rate, 2),
        "cagr_pct": round(analyzer.annualized_return(), 2),
        "sharpe": round(analyzer.sharpe_ratio(), 3),
        "max_dd_pct": round(analyzer.max_drawdown()["pct"], 2),
        "profit_factor": round(analyzer.profit_factor(), 3),
    },
}
with open(MODEL_PKL_V2, "wb") as f:
    pickle.dump(payload, f)

print(f"  [OK] Modele V2 sauvegarde : {MODEL_PKL_V2.relative_to(PROJECT_ROOT)}")
print(f"\n  [!] Ce modele N'EST PAS utilise en production automatiquement.")
print(f"  [!] Voir la docstring de ce script pour l'activer manuellement.")
print("\n" + "=" * 66)
print("  TERMINE")
print("=" * 66 + "\n")
