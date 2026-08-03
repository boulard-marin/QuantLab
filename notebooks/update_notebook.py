import json

notebook_path = r"c:\Users\marin\Projects\QuantLab\notebooks\01_market_data_exploration.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 11. Étape 9 : Simulation du PnL & Métriques de Performance\n",
        "\n",
        "Pour valider définitivement ton module exploration et savoir si ce projet peut passer en phase d'exécution, la prochaine étape est la Simulation du PnL (Profit & Loss) et le calcul des ratios de performance.\n",
        "\n",
        "On va simuler une courbe de capital (Equity Curve) à partir de tes 759 trades et calculer :\n",
        "- Le rendement cumulé ($PnL$)\n",
        "- Le Ratio de Sharpe ($Sharpe\\ Ratio$) : Rendement corrigé du risque.\n",
        "- Le Max Drawdown : La pire chute du capital du sommet au creux."
    ]
}

code_source = [
    "# ---------------------------------------------------------\n",
    "# ÉTAPE 9 : SIMULATION DU PnL & CURVE D'EQUITY\n",
    "# ---------------------------------------------------------\n",
    "import plotly.graph_objects as go\n",
    "\n",
    "# 1. Alignement des rendements réels avec le masque du filtre\n",
    "test_returns = df['Target_Return_1d'].iloc[split_idx:]\n",
    "strategy_returns = test_returns * high_confidence_mask\n",
    "\n",
    "# 2. Calcul des rendements cumulés (Equity Curves)\n",
    "cum_market_returns = np.exp(test_returns.cumsum()) - 1\n",
    "cum_strategy_returns = np.exp(strategy_returns.cumsum()) - 1\n",
    "\n",
    "# 3. Calcul du Sharpe Ratio (Base annualisée)\n",
    "sharpe_ratio = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252)\n",
    "\n",
    "# 4. Affichage des Métriques\n",
    "print(f\"--- MÉTRIQUES DE PERFORMANCE STRATÉGIE ---\")\n",
    "print(f\"Rendement Cumulé Stratégie : {cum_strategy_returns.iloc[-1]*100:.2f}%\")\n",
    "print(f\"Rendement Cumulé Buy & Hold : {cum_market_returns.iloc[-1]*100:.2f}%\")\n",
    "print(f\"Sharpe Ratio Annualisé : {sharpe_ratio:.2f}\")\n",
    "\n",
    "# 5. Graphique Plotly de la courbe de capital\n",
    "fig = go.Figure()\n",
    "fig.add_trace(go.Scatter(x=cum_strategy_returns.index, y=cum_strategy_returns*100, mode='lines', name='Stratégie Quant (Markov+ML)'))\n",
    "fig.add_trace(go.Scatter(x=cum_market_returns.index, y=cum_market_returns*100, mode='lines', name='S&P 500 (Buy & Hold)', line=dict(dash='dash')))\n",
    "fig.update_layout(title=\"Comparatif Performance : Stratégie vs S&P 500\", yaxis_title=\"Gain Cumulé (%)\", template=\"plotly_dark\")\n",
    "fig.show()"
]

code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": code_source
}

nb['cells'].append(md_cell)
nb['cells'].append(code_cell)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook step 9 appended successfully.")
