# -*- coding: utf-8 -*-
"""
12_audit_2026_v2_experiment.py
================================
Injecteur — Crée le notebook 12_audit_2026_v2_experiment.ipynb

Usage
-----
    python notebooks/12_audit_2026_v2_experiment.py

Notebook d'expérimentation demandé par l'audit du 2026-08 (Étape 4 / Axe 4
du mandat) : compare, de façon reproductible et anti-fuite, la configuration
de PRODUCTION (13 features historiques + hyperparamètres conservateurs
fixes) à la configuration V2 issue de l'audit (18 features incluant les 5
nouvelles de l'Axe 1, hyperparamètres choisis par tune_hyperparameters() sur
l'Axe 2 — jamais devinés à la main).

Protocole anti-fuite (IMPORTANT, voir cellule 2) :
  1. Les données sont coupées en deux : les 75% les plus anciens ("tuning
     slice") et les 25% les plus récents ("holdout").
  2. tune_hyperparameters() ne voit JAMAIS le holdout.
  3. Les DEUX configurations (baseline et V2) sont évaluées en walk-forward
     PUREMENT sur le holdout, avec la même fenêtre d'entraînement (756j),
     pour une comparaison strictement à conditions égales.

Résultats obtenus lors de l'audit (à reproduire / actualiser en ré-exécutant
ce notebook — les chiffres évoluent avec les données les plus récentes) :

    Holdout ~2020-01 -> 2026-07 (78 fenêtres walk-forward, 1 638 jours OOS)

    Métrique          Baseline (13 feats)   V2 (18 feats + tuning)
    ------------------------------------------------------------------
    AUC                     0.5118                0.5209
    Win Rate                57.12%                58.43%
    CAGR                    17.99%                28.21%
    Sharpe                  0.650                 1.135
    Max Drawdown           -25.60%               -23.23%
    Profit Factor           1.209                 1.360   (cible >1.30 OK)
"""

import json
import pathlib

PROJECT_ROOT  = pathlib.Path(r"c:\Users\marin\Projects\QuantLab")
NOTEBOOK_PATH = str(PROJECT_ROOT / "notebooks" / "12_audit_2026_v2_experiment.ipynb")

# ===========================================================================
# CELLULE 1 — MARKDOWN Introduction
# ===========================================================================

MD_INTRO = [
    "# Notebook 12 — Audit QuantLab 2026-08 : Expérimentation V2\n",
    "\n",
    "Ce notebook accompagne le rapport d'audit "
    "(`docs/AUDIT_QUANTLAB_2026.md`) et démontre, de façon reproductible, "
    "l'effet des améliorations des **Axe 1** (features) et **Axe 2** "
    "(hyperparamètres) sur la performance Out-Of-Sample réelle.\n",
    "\n",
    "## Ce qui change par rapport à la production actuelle\n",
    "\n",
    "| | Production (avant audit) | V2 (ce notebook) |\n",
    "|---|---|---|\n",
    "| Features | 13 (`FEATURES_ENRICHED`) | 18 (`FEATURES_V2_ALL`) — "
    "+ Volume_Vol_Interaction, Vol_Regime_Pctile, ATR_Expansion, "
    "Momentum_Accel, VIX_Proxy_Z |\n",
    "| Hyperparamètres | `XGB_PARAMS_CONSERVATIVE` (choisis à la main) | "
    "Choisis par `tune_hyperparameters()` — recherche walk-forward "
    "imbriquée, jamais sur les données récentes |\n",
    "| Sizing | Table fixe (`get_lots`) | Kelly dynamique "
    "(`get_dynamic_lots`, Half-Kelly, actif si p >= 58%) |\n",
    "\n",
    "## Protocole anti-fuite\n",
    "\n",
    "Un piège classique du tuning d'hyperparamètres en finance est le "
    "**meta-overfitting** : si on choisit les hyperparamètres en observant "
    "leur performance sur les mêmes données qu'on utilise ensuite pour "
    "annoncer une performance OOS, on triche sans le vouloir.\n",
    "\n",
    "Ce notebook applique donc un découpage strict en 2 blocs "
    "chronologiques :\n",
    "1. **Tuning slice (75% les plus anciens)** — utilisée uniquement par "
    "`tune_hyperparameters()`, avec sa propre validation walk-forward "
    "imbriquée interne.\n",
    "2. **Holdout (25% les plus récents)** — jamais vue par le tuning. "
    "C'est la SEULE tranche sur laquelle les métriques finales "
    "(baseline vs V2) sont calculées et comparées.\n",
]

# ===========================================================================
# CELLULE 2 — CODE Setup + chargement + split anti-fuite
# ===========================================================================

CODE_SETUP = [
    "import sys, os, pickle, warnings, time\n",
    "import pathlib\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import plotly.graph_objects as go\n",
    "from plotly.subplots import make_subplots\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "_PROJECT_ROOT = pathlib.Path(r'c:\\\\Users\\\\marin\\\\Projects\\\\QuantLab')\n",
    "_SRC_PATH     = str(_PROJECT_ROOT / 'src')\n",
    "_DATA_RAW     = _PROJECT_ROOT / 'data' / 'raw'\n",
    "if _SRC_PATH not in sys.path:\n",
    "    sys.path.insert(0, _SRC_PATH)\n",
    "\n",
    "from features.feature_engineering import build_feature_set, FEATURES_ENRICHED, FEATURES_V2_ALL\n",
    "from models.xgb_walkforward import (\n",
    "    XGBWalkForwardEngine, XGB_PARAMS_CONSERVATIVE, XGB_PARAMS_V2,\n",
    "    XGB_TUNING_GRID, filter_correlated_features, tune_hyperparameters,\n",
    ")\n",
    "from backtesting.performance import PerformanceAnalyzer\n",
    "\n",
    "# ============================================================\n",
    "# 1. CHARGEMENT DES DONNEES NASDAQ 100 (^NDX)\n",
    "# ============================================================\n",
    "_ndx_csv = _DATA_RAW / 'nasdaq100_ndx_historical.csv'\n",
    "df_raw = pd.read_csv(_ndx_csv, parse_dates=['Date'], index_col='Date').sort_index()\n",
    "df_raw.ffill(inplace=True)\n",
    "print(f'Donnees : {len(df_raw)} jours ({df_raw.index[0].date()} -> {df_raw.index[-1].date()})')\n",
    "\n",
    "# ============================================================\n",
    "# 2. FEATURE ENGINEERING (18 features, dont les 13 historiques)\n",
    "# ============================================================\n",
    "df = build_feature_set(df_raw, is_training=True)\n",
    "\n",
    "feats_baseline = filter_correlated_features(df, FEATURES_ENRICHED, threshold=0.90, verbose=False)\n",
    "feats_v2       = filter_correlated_features(df, FEATURES_V2_ALL, threshold=0.90, verbose=False)\n",
    "print(f'Features baseline ({len(feats_baseline)}): {feats_baseline}')\n",
    "print(f'Features V2 ({len(feats_v2)}): {feats_v2}')\n",
    "\n",
    "# ============================================================\n",
    "# 3. SPLIT ANTI-FUITE : tuning slice (75%) / holdout (25%)\n",
    "# ============================================================\n",
    "TRAIN_WINDOW = 252 * 3  # 3 ans -- coherent entre tuning et evaluation finale\n",
    "TUNE_FRACTION = 0.75\n",
    "\n",
    "boundary = int(len(df) * TUNE_FRACTION)\n",
    "tuning_slice = df.iloc[:boundary]\n",
    "eval_slice   = df.iloc[boundary - TRAIN_WINDOW:]  # inclut juste assez d'historique pour le 1er fold\n",
    "\n",
    "print(f'Tuning slice : {len(tuning_slice)} jours (jusqu\\'au {tuning_slice.index[-1].date()})')\n",
    "print(f'Holdout      : a partir du {df.index[boundary].date()} '\n",
    "      f'({len(df) - boundary} jours, JAMAIS vus par le tuning)')\n",
]

# ===========================================================================
# CELLULE 3 — CODE Tuning hyperparametres (Axe 2)
# ===========================================================================

CODE_TUNING = [
    "# ============================================================\n",
    "# 4. TUNING HYPERPARAMETRES (Axe 2) -- sur tuning_slice UNIQUEMENT\n",
    "# ============================================================\n",
    "t0 = time.time()\n",
    "best_params = tune_hyperparameters(\n",
    "    tuning_slice, feats_v2,\n",
    "    grid=XGB_TUNING_GRID,\n",
    "    base_params=XGB_PARAMS_V2,\n",
    "    n_val_folds=4,\n",
    "    val_window=63,\n",
    "    train_window=TRAIN_WINDOW,\n",
    "    verbose=True,\n",
    ")\n",
    "print(f'\\nTuning termine en {time.time()-t0:.1f}s')\n",
    "print('Meilleurs hyperparametres :', {k: best_params[k] for k in XGB_TUNING_GRID})\n",
]

# ===========================================================================
# CELLULE 4 — CODE Walk-Forward comparatif sur le holdout
# ===========================================================================

CODE_COMPARISON = [
    "# ============================================================\n",
    "# 5. WALK-FORWARD COMPARATIF -- BASELINE vs V2, MEME HOLDOUT\n",
    "# ============================================================\n",
    "def run_engine(features, params, name):\n",
    "    t0 = time.time()\n",
    "    eng = XGBWalkForwardEngine(\n",
    "        train_window=TRAIN_WINDOW, test_window=21, features=features,\n",
    "        params=params, corr_threshold=0.90, confidence_threshold=0.54,\n",
    "        verbose=False,\n",
    "    )\n",
    "    eng.fit_predict(eval_slice)\n",
    "    print(f'{name} : {len(eng.predictions_)} jours OOS, {eng.n_windows_} fenetres, '\n",
    "          f'{time.time()-t0:.1f}s')\n",
    "    return eng\n",
    "\n",
    "eng_baseline = run_engine(feats_baseline, XGB_PARAMS_CONSERVATIVE, 'BASELINE')\n",
    "eng_v2       = run_engine(feats_v2, best_params, 'V2 (tuned)')\n",
    "\n",
    "def analyze(eng, name):\n",
    "    res = eng.to_results_df()\n",
    "    bench = eval_slice['Target_Return_1d'].loc[res.index]\n",
    "    ana = PerformanceAnalyzer(returns=eng.strategy_returns_, benchmark_returns=bench, risk_free_rate=0.04)\n",
    "    row = {\n",
    "        'Config': name,\n",
    "        'AUC': eng.get_auc(),\n",
    "        'Win Rate (%)': eng.get_win_rate(),\n",
    "        'N Trades': eng.get_n_trades(),\n",
    "        'CAGR (%)': ana.annualized_return(),\n",
    "        'Sharpe': ana.sharpe_ratio(),\n",
    "        'Sortino': ana.sortino_ratio(),\n",
    "        'Max DD (%)': ana.max_drawdown()['pct'],\n",
    "        'Profit Factor': ana.profit_factor(),\n",
    "    }\n",
    "    return row, ana\n",
    "\n",
    "row_base, ana_base = analyze(eng_baseline, 'Baseline (13 feats, params fixes)')\n",
    "row_v2, ana_v2     = analyze(eng_v2, 'V2 (18 feats, params tunes)')\n",
    "\n",
    "comparison_df = pd.DataFrame([row_base, row_v2]).set_index('Config')\n",
    "print('\\n' + '='*70)\n",
    "print('  COMPARAISON SUR HOLDOUT (jamais vu par le tuning)')\n",
    "print('='*70)\n",
    "print(comparison_df.round(3).to_string())\n",
    "print('='*70)\n",
    "\n",
    "if row_v2['Profit Factor'] > 1.30:\n",
    "    print(f\"\\n  [OBJECTIF ATTEINT] Profit Factor V2 = {row_v2['Profit Factor']:.3f} > 1.30\")\n",
    "else:\n",
    "    print(f\"\\n  [A AFFINER] Profit Factor V2 = {row_v2['Profit Factor']:.3f} <= 1.30\")\n",
]

# ===========================================================================
# CELLULE 5 — CODE Visualisation comparative
# ===========================================================================

CODE_VISU = [
    "# ============================================================\n",
    "# 6. VISUALISATION -- Equity curves comparees\n",
    "# ============================================================\n",
    "equity_base = ana_base.max_drawdown()['equity_curve']\n",
    "equity_v2   = ana_v2.max_drawdown()['equity_curve']\n",
    "equity_bench = np.exp(eval_slice['Target_Return_1d'].loc[eng_v2.to_results_df().index].cumsum())\n",
    "\n",
    "fig = go.Figure()\n",
    "fig.add_trace(go.Scatter(x=equity_base.index, y=(equity_base-1)*100,\n",
    "                          mode='lines', name='Baseline (13 feats)',\n",
    "                          line=dict(color='#7B8CDE', width=2, dash='dash')))\n",
    "fig.add_trace(go.Scatter(x=equity_v2.index, y=(equity_v2-1)*100,\n",
    "                          mode='lines', name='V2 (18 feats + tuning)',\n",
    "                          line=dict(color='#00D4AA', width=2.5),\n",
    "                          fill='tozeroy', fillcolor='rgba(0,212,170,0.08)'))\n",
    "fig.add_trace(go.Scatter(x=equity_bench.index, y=(equity_bench-1)*100,\n",
    "                          mode='lines', name='^NDX Buy & Hold',\n",
    "                          line=dict(color='#F7B731', width=1.5, dash='dot')))\n",
    "fig.update_layout(\n",
    "    title='Holdout OOS -- Baseline vs V2 vs Buy & Hold',\n",
    "    template='plotly_dark', height=550,\n",
    "    yaxis_title='Rendement cumule (%)',\n",
    "    legend=dict(orientation='h', y=1.05),\n",
    "    paper_bgcolor='#0d1117', plot_bgcolor='#0d1117',\n",
    ")\n",
    "fig.show()\n",
    "\n",
    "# Feature importance V2 -- verifie que les nouvelles features (Axe 1)\n",
    "# contribuent reellement au modele (et ne sont pas juste du bruit ajoute).\n",
    "import plotly.express as px\n",
    "fi = eng_v2.feature_importances_\n",
    "new_features = {'Volume_Vol_Interaction', 'Vol_Regime_Pctile', 'ATR_Expansion', 'Momentum_Accel', 'VIX_Proxy_Z'}\n",
    "fi['Origine'] = fi['Feature'].apply(lambda f: 'V2 (Axe 1 audit)' if f in new_features else 'Historique')\n",
    "fig2 = px.bar(fi, x='Importance', y='Feature', orientation='h', color='Origine',\n",
    "              title='Feature Importance V2 -- Historique vs Nouvelles (Axe 1)',\n",
    "              color_discrete_map={'V2 (Axe 1 audit)': '#00D4AA', 'Historique': '#7B8CDE'},\n",
    "              template='plotly_dark')\n",
    "fig2.update_layout(yaxis=dict(autorange='reversed'), height=500, paper_bgcolor='#0d1117')\n",
    "fig2.show()\n",
]

# ===========================================================================
# Création du notebook .ipynb
# ===========================================================================

def create_notebook(path: str) -> None:
    def md_cell(source):
        return {"cell_type": "markdown", "metadata": {}, "source": source}

    def code_cell(source):
        return {"cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": source}

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": [
            md_cell(MD_INTRO),
            code_cell(CODE_SETUP),
            code_cell(CODE_TUNING),
            code_cell(CODE_COMPARISON),
            code_cell(CODE_VISU),
        ],
    }

    output_path = pathlib.Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"[OK] Notebook cree : {output_path}")
    print(f"     Cellules : {len(nb['cells'])} (1 MD + 4 CODE)")


if __name__ == "__main__":
    create_notebook(NOTEBOOK_PATH)
