"""
step10_xgb_walkforward.py
==========================
Injecteur notebook -- Etape 10 : Walk-Forward Validation + XGBoost Elite.

Usage
-----
    python notebooks/step10_xgb_walkforward.py

Ce script injecte deux cellules dans le notebook existant :
  - Une cellule Markdown d'introduction pedagogique
  - Une cellule Code complete avec tout le pipeline
"""

import json
import pathlib

NOTEBOOK_PATH = str(
    pathlib.Path(r"c:\Users\marin\Projects\QuantLab") / "notebooks" / "01_market_data_exploration.ipynb"
)

# ===========================================================================
# MARKDOWN -- Cellule d'introduction Etape 10
# ===========================================================================

MARKDOWN_INTRO = [
    "## 12. Etape 10 : Walk-Forward Validation + XGBoost Elite\n",
    "\n",
    "### Pourquoi la Walk-Forward Validation ?\n",
    "\n",
    "Un backtesting classique entraine le modele **une seule fois** puis le teste c'est un piege : le modele a vu le futur lors du decoupage.\n",
    "\n",
    "La **Walk-Forward Validation** simule les conditions reelles :\n",
    "- Le modele est entraine sur **5 ans de passe** puis predit **1 mois de futur**\n",
    "- La fenetre glisse dans le temps -- jamais de fuite d'information\n",
    "- Les metriques sont **100% Out-Of-Sample**\n",
    "\n",
    "### Strategie Anti-Overfitting (5 Verrous)\n",
    "\n",
    "Avec 13 features, XGBoost peut memoriser le bruit. On applique :\n",
    "\n",
    "| Verrou | Parametre | Valeur | Role |\n",
    "|--------|-----------|--------|------|\n",
    "| Arbres peu profonds | `max_depth` | **3** | Interdit la memorisation |\n",
    "| Apprentissage lent | `learning_rate` | **0.01** | Force la generalisation |\n",
    "| Sous-echantillonnage lignes | `subsample` | **0.70** | Bruit d'entrainement |\n",
    "| Sous-echantillonnage features | `colsample_bytree` | **0.60** | Force la diversite |\n",
    "| Regularisation | `reg_alpha + gamma` | **0.1 + 0.2** | Penalise la complexite |\n",
    "| Feuilles larges | `min_child_weight` | **15** | Aucune feuille < 15 pts |\n",
    "| Filtre correlation | auto | **rho > 0.90** | Supprime les redondances |\n",
    "\n",
    "### Metriques Produites\n",
    "- **AUC Walk-Forward** : discrimination Out-Of-Sample reelle\n",
    "- **Sharpe / Sortino / Calmar** : performance ajustee au risque\n",
    "- **Max Drawdown** : pire chute de capital\n",
    "- **Profit Factor** : somme gains / somme pertes\n",
    "- **Feature Importance** agregee sur toutes les fenetres WF\n",
]

# ===========================================================================
# CODE -- Lignes du pipeline Etape 10 (liste pour eviter les problemes
#          d'echappement dans les strings multilignes)
# ===========================================================================

CODE_LINES = [
    "# =============================================================\n",
    "# ETAPE 10 : WALK-FORWARD VALIDATION + XGBOOST ELITE\n",
    "# =============================================================\n",
    "import sys\n",
    "import os\n",
    "import pathlib\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import plotly.graph_objects as go\n",
    "import plotly.express as px\n",
    "from plotly.subplots import make_subplots\n",
    "from sklearn.metrics import roc_auc_score, accuracy_score\n",
    "\n",
    "# --- Setup du chemin (robuste, quel que soit le CWD du kernel Jupyter) ---\n",
    "_PROJECT_ROOT = pathlib.Path(r'c:\\Users\\marin\\Projects\\QuantLab')\n",
    "_SRC_PATH = str(_PROJECT_ROOT / 'src')\n",
    "_DATA_PATH = str(_PROJECT_ROOT / 'data' / 'raw' / 'sp500_historical.csv')\n",
    "if _SRC_PATH not in sys.path:\n",
    "    sys.path.insert(0, _SRC_PATH)\n",
    "\n",
    "from features.feature_engineering import build_feature_set, FEATURES_ENRICHED\n",
    "from models.xgb_walkforward import XGBWalkForwardEngine, XGB_PARAMS_CONSERVATIVE, filter_correlated_features\n",
    "from backtesting.performance import PerformanceAnalyzer\n",
    "\n",
    "# ============================================================\n",
    "# 1. CHARGEMENT ET FEATURE ENGINEERING (13 features enrichies)\n",
    "# ============================================================\n",
    "df_raw = pd.read_csv(\n",
    "    _DATA_PATH,\n",
    "    parse_dates=['Date'], index_col='Date'\n",
    ").sort_index()\n",
    "df_raw.ffill(inplace=True)\n",
    "\n",
    "print('Construction des 13 features enrichies...')\n",
    "df = build_feature_set(df_raw)\n",
    "\n",
    "print(f'Donnees disponibles : {len(df)} jours ({df.index[0].date()} --> {df.index[-1].date()})')\n",
    "print(f'Features candidates : {FEATURES_ENRICHED}')\n",
    "\n",
    "# ============================================================\n",
    "# 2. FILTRE DE CORRELATION (Anti-Overfitting #4)\n",
    "# ============================================================\n",
    "print('[Anti-Overfitting] Analyse des correlations entre features...')\n",
    "features_final = filter_correlated_features(df, FEATURES_ENRICHED, threshold=0.90)\n",
    "print(f'Features retenues apres filtre : {features_final}')\n",
    "\n",
    "# ============================================================\n",
    "# 3. WALK-FORWARD VALIDATION -- XGBoost Elite\n",
    "# ============================================================\n",
    "engine = XGBWalkForwardEngine(\n",
    "    train_window=252 * 5,           # 5 ans d'entrainement\n",
    "    test_window=21,                  # 1 mois de prediction\n",
    "    features=features_final,\n",
    "    params=XGB_PARAMS_CONSERVATIVE,  # Hyperparametres brides anti-overfitting\n",
    "    corr_threshold=0.90,\n",
    "    confidence_threshold=0.54,\n",
    "    verbose=True,\n",
    ")\n",
    "engine.fit_predict(df)\n",
    "\n",
    "# ============================================================\n",
    "# 4. RESULTATS QUANTITATIFS\n",
    "# ============================================================\n",
    "results_df = engine.to_results_df()\n",
    "\n",
    "# Rendements benchmark (Buy & Hold)\n",
    "benchmark_returns = df['Target_Return_1d'].loc[results_df.index]\n",
    "\n",
    "# PerformanceAnalyzer\n",
    "analyzer = PerformanceAnalyzer(\n",
    "    returns=engine.strategy_returns_,\n",
    "    benchmark_returns=benchmark_returns,\n",
    "    risk_free_rate=0.04,\n",
    ")\n",
    "\n",
    "print('--- RAPPORT DE PERFORMANCE COMPLET ---')\n",
    "report = analyzer.full_report()\n",
    "print(report.to_string(index=False))\n",
    "\n",
    "# ============================================================\n",
    "# 5. VISUALISATIONS PLOTLY INTERACTIVES\n",
    "# ============================================================\n",
    "\n",
    "# --- [A] Equity Curve + Drawdown + Distribution ---\n",
    "dd_data = analyzer.max_drawdown()\n",
    "equity_strat = dd_data['equity_curve']\n",
    "equity_bench = np.exp(benchmark_returns.cumsum())\n",
    "\n",
    "fig = make_subplots(\n",
    "    rows=3, cols=1,\n",
    "    shared_xaxes=True,\n",
    "    row_heights=[0.5, 0.3, 0.2],\n",
    "    subplot_titles=['Equity Curve', 'Drawdown (%)', 'Distribution des Probabilites'],\n",
    "    vertical_spacing=0.05,\n",
    ")\n",
    "\n",
    "# Panel 1 : Equity Curves\n",
    "fig.add_trace(go.Scatter(\n",
    "    x=equity_strat.index, y=(equity_strat - 1) * 100,\n",
    "    mode='lines', name='Strategie XGBoost WF',\n",
    "    line=dict(color='#00D4AA', width=2),\n",
    "    fill='tozeroy', fillcolor='rgba(0, 212, 170, 0.08)',\n",
    "), row=1, col=1)\n",
    "fig.add_trace(go.Scatter(\n",
    "    x=equity_bench.index, y=(equity_bench - 1) * 100,\n",
    "    mode='lines', name='S&P 500 Buy & Hold',\n",
    "    line=dict(color='#7B8CDE', width=1.5, dash='dash'),\n",
    "), row=1, col=1)\n",
    "\n",
    "# Panel 2 : Drawdown\n",
    "fig.add_trace(go.Scatter(\n",
    "    x=dd_data['drawdown_series'].index,\n",
    "    y=dd_data['drawdown_series'] * 100,\n",
    "    mode='lines', name='Drawdown',\n",
    "    line=dict(color='#FF6B6B', width=1.5),\n",
    "    fill='tozeroy', fillcolor='rgba(255, 107, 107, 0.15)',\n",
    "), row=2, col=1)\n",
    "\n",
    "# Panel 3 : Distribution des probabilites predites\n",
    "fig.add_trace(go.Histogram(\n",
    "    x=engine.predictions_,\n",
    "    nbinsx=50, name='Probabilites predites',\n",
    "    marker_color='#F7C59F', opacity=0.75,\n",
    "), row=3, col=1)\n",
    "fig.add_vline(x=0.54, line_dash='dash', line_color='red',\n",
    "              annotation_text='Seuil 54%', row=3, col=1)\n",
    "\n",
    "fig.update_layout(\n",
    "    title='Walk-Forward XGBoost -- Performance Complete',\n",
    "    template='plotly_dark',\n",
    "    height=900,\n",
    "    showlegend=True,\n",
    "    legend=dict(orientation='h', y=1.02),\n",
    "    font=dict(family='Inter, sans-serif'),\n",
    ")\n",
    "fig.update_yaxes(title_text='Rendement cumule (%)', row=1, col=1)\n",
    "fig.update_yaxes(title_text='Drawdown (%)', row=2, col=1)\n",
    "fig.update_yaxes(title_text='Frequence', row=3, col=1)\n",
    "fig.show()\n",
    "\n",
    "# --- [B] Feature Importance agregee Walk-Forward ---\n",
    "fi = engine.feature_importances_\n",
    "fig2 = px.bar(\n",
    "    fi, x='Importance', y='Feature', orientation='h',\n",
    "    title='Feature Importance Agregee (Moyenne sur toutes les fenetres WF)',\n",
    "    color='Importance',\n",
    "    color_continuous_scale='teal',\n",
    "    template='plotly_dark',\n",
    "    text='Importance',\n",
    ")\n",
    "fig2.update_traces(texttemplate='%{text:.3f}', textposition='outside')\n",
    "fig2.update_layout(\n",
    "    yaxis=dict(autorange='reversed'),\n",
    "    height=500,\n",
    "    coloraxis_showscale=False,\n",
    "    font=dict(family='Inter, sans-serif'),\n",
    ")\n",
    "fig2.show()\n",
    "\n",
    "# ============================================================\n",
    "# 6. SYNTHESE FINALE\n",
    "# ============================================================\n",
    "auc = engine.get_auc()\n",
    "win_rate = engine.get_win_rate()\n",
    "n_trades = engine.get_n_trades()\n",
    "sharpe = analyzer.sharpe_ratio()\n",
    "sortino = analyzer.sortino_ratio()\n",
    "calmar = analyzer.calmar_ratio()\n",
    "max_dd = analyzer.max_drawdown()['pct']\n",
    "pf = analyzer.profit_factor()\n",
    "\n",
    "print('=' * 60)\n",
    "print('  SYNTHESE WALK-FORWARD -- XGBoost Elite')\n",
    "print('=' * 60)\n",
    "print(f'  AUC Out-Of-Sample    : {auc:.4f}  {\"[OK]\" if auc > 0.52 else \"[!]\"}')\n",
    "print(f'  Win Rate (seuil 54%) : {win_rate:.2f}%  {\"[OK]\" if win_rate > 52 else \"[!]\"}')\n",
    "print(f'  Trades retenus       : {n_trades}')\n",
    "print(f'  Sharpe Ratio         : {sharpe:.3f}  {\"[OK]\" if sharpe > 0.5 else \"[!]\"}')\n",
    "print(f'  Sortino Ratio        : {sortino:.3f}  {\"[OK]\" if sortino > 0.7 else \"[!]\"}')\n",
    "print(f'  Calmar Ratio         : {calmar:.3f}  {\"[OK]\" if calmar > 0.3 else \"[!]\"}')\n",
    "print(f'  Max Drawdown         : {max_dd:.2f}%')\n",
    "print(f'  Profit Factor        : {pf:.3f}  {\"[OK]\" if pf > 1.2 else \"[!]\"}')\n",
    "print('=' * 60)\n",
    "\n",
    "if auc > 0.53 and win_rate > 52 and sharpe > 0.5:\n",
    "    print('  VERDICT : Modele statistiquement solide -- Phase II possible')\n",
    "elif auc > 0.51:\n",
    "    print('  VERDICT : Signal faible mais present -- Affiner les features')\n",
    "else:\n",
    "    print('  VERDICT : Pas de signal robuste -- Revoir la strategie')\n",
    "print('=' * 60)\n",
]

# ===========================================================================
# Injection dans le notebook
# ===========================================================================

def inject_step10(notebook_path: str) -> None:
    """Injecte les cellules Etape 10 dans le notebook Jupyter."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Cellule Markdown
    md_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": MARKDOWN_INTRO,
    }

    # Cellule Code (deja sous forme de liste de lignes propres)
    code_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CODE_LINES,
    }

    nb['cells'].append(md_cell)
    nb['cells'].append(code_cell)

    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"[OK] Etape 10 injectee avec succes dans {notebook_path}")
    print(f"     Cellules totales dans le notebook : {len(nb['cells'])}")


if __name__ == "__main__":
    inject_step10(NOTEBOOK_PATH)
