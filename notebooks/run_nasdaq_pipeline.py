"""
Script d'exécution standalone du pipeline Walk-Forward NASDAQ 100.
Génère les métriques de performance et sauvegarde le modèle.
"""
import sys
import os
import pickle
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"c:\Users\marin\Projects\QuantLab")
SRC_PATH     = str(PROJECT_ROOT / "src")
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
DATA_PROC.mkdir(parents=True, exist_ok=True)

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import numpy as np
import pandas as pd
import xgboost as xgb

from features.feature_engineering import build_feature_set, FEATURES_ENRICHED
from models.xgb_walkforward import XGBWalkForwardEngine, XGB_PARAMS_CONSERVATIVE, filter_correlated_features
from backtesting.performance import PerformanceAnalyzer
from risk.atr_risk_manager import ATRRiskManager
from risk.kelly_sizer import KellyPositionSizer

# ============================================================
# 1. CHARGEMENT NASDAQ 100
# ============================================================
print("=" * 60)
print("  PIPELINE NASDAQ 100 — Walk-Forward XGBoost")
print("=" * 60)

nasdaq_csv = DATA_RAW / "nasdaq100_ndx_historical.csv"
df_raw = pd.read_csv(nasdaq_csv, parse_dates=["Date"], index_col="Date").sort_index()
df_raw.ffill(inplace=True)
print(f"[1] Donnees chargees : {len(df_raw)} jours "
      f"({df_raw.index[0].date()} --> {df_raw.index[-1].date()})")

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print("[2] Construction des 13 features enrichies...")
df = build_feature_set(df_raw)
print(f"    {len(df)} jours apres dropna")

features_final = filter_correlated_features(df, FEATURES_ENRICHED, threshold=0.90)
print(f"    Features retenues : {features_final}")

# ============================================================
# 3. WALK-FORWARD VALIDATION
# ============================================================
print("[3] Walk-Forward Validation XGBoost (peut prendre 5-10 min)...")
engine_ndx = XGBWalkForwardEngine(
    train_window=252 * 5,
    test_window=21,
    features=features_final,
    params=XGB_PARAMS_CONSERVATIVE,
    corr_threshold=0.90,
    confidence_threshold=0.54,
    verbose=True,
)
engine_ndx.fit_predict(df)

# ============================================================
# 4. SAUVEGARDE DU MODELE FINAL (5 dernières années)
# ============================================================
print("[4] Entraînement du modele final sur 5 ans glissants...")
n_train = 252 * 5
X_final = df[features_final].iloc[-n_train:]
y_final = df["Target_Binary"].iloc[-n_train:]

final_model = xgb.XGBClassifier(**XGB_PARAMS_CONSERVATIVE)
val_size = max(1, int(len(X_final) * 0.15))
final_model.fit(
    X_final, y_final,
    eval_set=[(X_final.iloc[-val_size:], y_final.iloc[-val_size:])],
    verbose=False,
)

model_pkl = DATA_PROC / "xgb_nasdaq_latest.pkl"
with open(model_pkl, "wb") as f:
    pickle.dump({
        "model":      final_model,
        "features":   features_final,
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }, f)
print(f"    Modele sauvegarde --> {model_pkl}")

# ============================================================
# 5. METRIQUES NASDAQ 100
# ============================================================
results_ndx = engine_ndx.to_results_df()
benchmark_returns_ndx = df["Target_Return_1d"].loc[results_ndx.index]

analyzer_ndx = PerformanceAnalyzer(
    returns=engine_ndx.strategy_returns_,
    benchmark_returns=benchmark_returns_ndx,
    risk_free_rate=0.04,
)

# ============================================================
# 6. METRIQUES S&P 500 (pour comparatif)
# ============================================================
sp500_csv = DATA_RAW / "sp500_historical.csv"
sp500_metrics = {}

if sp500_csv.exists():
    print("\n[5] Calcul des metriques S&P 500 pour comparatif...")
    df_sp_raw = pd.read_csv(sp500_csv, parse_dates=["Date"], index_col="Date").sort_index()
    df_sp_raw.ffill(inplace=True)
    df_sp = build_feature_set(df_sp_raw)
    feat_sp = filter_correlated_features(df_sp, FEATURES_ENRICHED, threshold=0.90, verbose=False)

    engine_sp = XGBWalkForwardEngine(
        train_window=252 * 5, test_window=21, features=feat_sp,
        params=XGB_PARAMS_CONSERVATIVE, corr_threshold=0.90,
        confidence_threshold=0.54, verbose=False,
    )
    engine_sp.fit_predict(df_sp)
    res_sp = engine_sp.to_results_df()
    bench_sp = df_sp["Target_Return_1d"].loc[res_sp.index]
    ana_sp = PerformanceAnalyzer(
        returns=engine_sp.strategy_returns_,
        benchmark_returns=bench_sp,
        risk_free_rate=0.04,
    )
    sp500_metrics = {
        "AUC":           engine_sp.get_auc(),
        "Win Rate (%)":  engine_sp.get_win_rate(),
        "N Trades":      engine_sp.get_n_trades(),
        "CAGR (%)":      ana_sp.annualized_return(),
        "Vol (%)":       ana_sp.annualized_volatility(),
        "Sharpe":        ana_sp.sharpe_ratio(),
        "Sortino":       ana_sp.sortino_ratio(),
        "Calmar":        ana_sp.calmar_ratio(),
        "Max DD (%)":    ana_sp.max_drawdown()["pct"],
        "Profit Factor": ana_sp.profit_factor(),
    }

# ============================================================
# 7. RAPPORT COMPARATIF
# ============================================================
ndx_metrics = {
    "AUC":           engine_ndx.get_auc(),
    "Win Rate (%)":  engine_ndx.get_win_rate(),
    "N Trades":      engine_ndx.get_n_trades(),
    "CAGR (%)":      analyzer_ndx.annualized_return(),
    "Vol (%)":       analyzer_ndx.annualized_volatility(),
    "Sharpe":        analyzer_ndx.sharpe_ratio(),
    "Sortino":       analyzer_ndx.sortino_ratio(),
    "Calmar":        analyzer_ndx.calmar_ratio(),
    "Max DD (%)":    analyzer_ndx.max_drawdown()["pct"],
    "Profit Factor": analyzer_ndx.profit_factor(),
}

fmt_map = {
    "AUC":           "{:.4f}",
    "Win Rate (%)":  "{:.2f}%",
    "N Trades":      "{:.0f}",
    "CAGR (%)":      "{:.2f}%",
    "Vol (%)":       "{:.2f}%",
    "Sharpe":        "{:.3f}",
    "Sortino":       "{:.3f}",
    "Calmar":        "{:.3f}",
    "Max DD (%)":    "{:.2f}%",
    "Profit Factor": "{:.3f}",
}

print("\n" + "=" * 70)
print("  RAPPORT COMPARATIF — XGBoost Walk-Forward")
print("=" * 70)
print(f"{'Metrique':<22} {'NASDAQ 100':>15} {'S&P 500':>15}")
print("-" * 70)
for k, fmt in fmt_map.items():
    ndx_v = ndx_metrics.get(k, "N/A")
    sp_v  = sp500_metrics.get(k, "N/A")
    ndx_s = fmt.format(ndx_v) if ndx_v != "N/A" else "N/A"
    sp_s  = fmt.format(sp_v)  if sp_v  != "N/A" else "N/A"
    print(f"{k:<22} {ndx_s:>15} {sp_s:>15}")
print("=" * 70)

# Verdict
ret_ndx = ndx_metrics["CAGR (%)"]
if ret_ndx >= 30:
    print("\n  [OBJECTIF ATTEINT] CAGR >= 30% -- Phase High-PnL VALIDEE")
elif ret_ndx >= 15:
    print("\n  [BON] CAGR >= 15% -- Performance solide, ajuster Kelly si besoin")
elif ret_ndx >= 10:
    print("\n  [MOYEN] CAGR >= 10% -- Signal present, optimiser seuils")
else:
    print("\n  [INSUFFISANT] CAGR < 10% -- Revoir features ou seuils")

# ============================================================
# 8. SIGNAL DU DERNIER JOUR
# ============================================================
atr_mgr   = ATRRiskManager(sl_multiplier=1.0, tp_multiplier=2.0, period=14)
kelly_mgr = KellyPositionSizer(capital=1000.0, confidence_threshold=0.54)

last_row    = df[features_final].iloc[[-1]]
prob        = float(final_model.predict_proba(last_row)[0, 1])
atr_series  = atr_mgr.compute_atr(df_raw)
atr_raw     = float(atr_series.iloc[-1])
close_price = float(df["Close"].iloc[-1])
sl, tp      = atr_mgr.get_levels(close_price, atr_raw)
verdict     = kelly_mgr.get_verdict(prob)
lots        = kelly_mgr.get_lots(prob)
leverage    = kelly_mgr.get_leverage(prob)

print("\n" + "=" * 55)
print(f"  SIGNAL LIVE -- NASDAQ 100 -- {df.index[-1].date()}")
print("=" * 55)
print(f"  Verdict        : {verdict}")
print(f"  Certitude      : {prob*100:.1f}%")
print(f"  Position XTB   : {lots:.2f} micro-lots  (Levier {leverage})")
print(f"  Prix actuel    : {close_price:,.1f}")
print(f"  ATR_14 (brut)  : {atr_raw:,.1f} pts")
print(f"  Stop-Loss      : {sl:,.1f}  (-1x ATR)")
print(f"  Take-Profit    : {tp:,.1f}  (+2x ATR)")
print("=" * 55)
print("\n[DONE] Pipeline complet execute avec succes.")
