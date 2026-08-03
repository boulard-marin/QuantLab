# 🚀 QuantLab — Quantitative Trading Engine (S&P 500 & NASDAQ 100)

> Pipeline d'ingénierie quantitative probabiliste associant **Feature Engineering** (11 indicateurs techniques), **Walk-Forward Validation** (XGBoost), et **gestion du risque ATR** — déployé en production sur xStation 5 (XTB).

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Walk--Forward-orange)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production-brightgreen)](https://github.com/boulard-marin/QuantLab)

---

## 📊 Performances Out-Of-Sample (OOS 2000–2026)

| Actif | CAGR | PnL Cumulé | Sharpe | Win Rate | Max Drawdown |
|---|---|---|---|---|---|
| **S&P 500** (SPY) | +8.93% | — | 0.304 | — | -29.28% |
| **NASDAQ 100** (^NDX) | **+12.44%** | **+777%** | **0.446** | **55.81%** | -29.25% |

> Les métriques sont calculées sur données **out-of-sample uniquement** (walk-forward, aucun data-leakage).

---

## 🏗️ Architecture du Projet

```
QuantLab/
├── src/
│   ├── daily_signal_xtb.py          # 🎯 Signal quotidien NASDAQ 100 → xStation 5
│   ├── live_signal_high_pnl.py      # Signal live haute fréquence (S&P 500)
│   ├── paper_broker.py              # Simulateur de broker paper trading
│   ├── features/
│   │   └── feature_engineering.py  # 11 indicateurs techniques (RSI, MACD, ATR…)
│   ├── models/
│   │   └── xgb_walkforward.py      # Engine XGBoost Walk-Forward
│   ├── backtesting/
│   │   └── performance.py          # Métriques OOS : Sharpe, CAGR, Drawdown
│   ├── risk/
│   │   └── atr_risk_manager.py     # Sizing Kelly + SL/TP basé sur ATR(14)
│   └── execution/                  # Connecteurs broker (Alpaca, etc.)
│
├── notebooks/
│   ├── 01_market_data_exploration.ipynb      # Exploration S&P 500
│   ├── 11_high_pnl_nasdaq_walkforward.ipynb  # Engine NASDAQ 100
│   └── step10_xgb_walkforward.py             # Pipeline de validation
│
├── data/
│   ├── raw/                         # Données historiques brutes (OHLCV)
│   └── processed/                   # Features engineerées
│
├── models/
│   └── saved_models/                # Modèles XGBoost sérialisés (.pkl)
│
├── reports/
│   └── daily_xtb_backtest/
│       └── xtb_daily_log.csv        # Journal quotidien des positions XTB
│
├── run_daily_signal.bat             # Lanceur Windows (UTF-8 forcé)
└── requirements.txt
```

---

## 📓 Notebooks & Research Workflow

### 01 — `01_market_data_exploration.ipynb`
> **Exploration S&P 500 : stationnarité, régimes & matrices de Markov**

- Chargement et nettoyage des données OHLCV historiques (Yahoo Finance / Twelve Data)
- Analyse des log-returns : test ADF, stationnarité, distributions
- Matrices de transition de Markov entre régimes de volatilité (Bull / Bear / Lateral)
- Visualisations Plotly interactives : prix, volumes, régimes annotés

### 11 — `11_high_pnl_nasdaq_walkforward.ipynb`
> **Moteur XGBoost Walk-Forward sur NASDAQ 100 — Sortie ATR + Kelly Sizing**

- Feature engineering complet : 11 indicateurs (RSI-14, MACD, Bollinger, ATR, momentum…)
- Walk-Forward Validation : entraînement sur fenêtre glissante 3 ans → test 6 mois
- Prédiction probabiliste : seuil de confiance paramétrable
- Calcul automatique du Stop-Loss et Take-Profit basé sur ATR(14)
- Kelly Criterion pour le sizing optimal de position
- Métriques OOS : **CAGR +12.44%**, **Sharpe 0.446**, **Win Rate 55.81%**, **Max DD -29.25%**

### Scripts de Production (`notebooks/`)
- `retrain_ndx.py` — Ré-entraîne le modèle XGBoost sur les dernières données
- `run_nasdaq_pipeline.py` — Pipeline complet : données → features → signal
- `step10_xgb_walkforward.py` — Validation walk-forward standalone

---

## ⚙️ Feature Engineering — 11 Indicateurs

| # | Indicateur | Description |
|---|---|---|
| 1 | **RSI-14** | Relative Strength Index |
| 2 | **MACD** | Moving Average Convergence Divergence |
| 3 | **Signal MACD** | Ligne signal MACD |
| 4 | **ATR-14** | Average True Range (volatilité) |
| 5 | **Bollinger %B** | Position relative aux bandes |
| 6 | **SMA-20** | Moyenne mobile simple 20j |
| 7 | **EMA-50** | Moyenne mobile exponentielle 50j |
| 8 | **Log-Return** | Rendement logarithmique J-1 |
| 9 | **Momentum-10** | Momentum sur 10 jours |
| 10 | **Volatility-20** | Écart-type glissant 20 jours |
| 11 | **Volume Ratio** | Ratio volume / moyenne volume |

---

## 🎯 Signal Quotidien — Exécution sur xStation 5

Le script `src/daily_signal_xtb.py` génère chaque soir de marché (Lun-Ven 21h55) :

```
╔══════════════════════════════════════════════════════════╗
║          🚀 QuantLab — Signal Quotidien XTB              ║
╠══════════════════════════════════════════════════════════╣
║  Actif    : ^NDX (NASDAQ 100)                            ║
║  Signal   : 🟢 BUY                                       ║
║  Prob.    : 55.51%                                       ║
║  Clôture  : 28 274.2                                     ║
║  ATR(14)  : 647.68                                       ║
╠══════════════════════════════════════════════════════════╣
║  📦 Lots suggérés (Kelly) : 0.01                         ║
║  🛑 Stop-Loss             : 27 626.52                    ║
║  🎯 Take-Profit           : 29 569.55                    ║
╚══════════════════════════════════════════════════════════╝
```

Planification automatique via **Windows Task Scheduler** (`QuantLab_Daily_Signal_XTB`).

---

## 📈 Daily XTB Execution & Backtest Logs

Chaque signal et position réelle/démo est consigné dans :

```
reports/daily_xtb_backtest/xtb_daily_log.csv
```

| Champ | Description |
|---|---|
| `date` | Date du signal |
| `symbol` | Actif tradé |
| `verdict` | BUY / SELL / HOLD |
| `probability` | Probabilité XGBoost |
| `sl` / `tp` | Stop-Loss / Take-Profit ATR |
| `result` | WIN / LOSS / OPEN |
| `pnl_eur` | PnL réalisé en EUR |

---

## 🚀 Guide de Démarrage Rapide

### 1. Cloner le dépôt
```bash
git clone https://github.com/boulard-marin/QuantLab.git
cd QuantLab
```

### 2. Créer et activer l'environnement virtuel
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Configurer les variables d'environnement
```bash
cp .env.example .env
# Éditez .env avec votre clé Twelve Data
```

### 5. Lancer le signal quotidien
```bash
python src/daily_signal_xtb.py
```

### 6. Ré-entraîner le modèle XGBoost
```bash
python notebooks/retrain_ndx.py
```

---

## 🔒 Sécurité

- **`.env`** est ignoré par Git (zéro fuite de clés API)
- **`data/paper_portfolio.json`** et **`data/daily_signals_history.json`** sont exclus
- Les modèles `.pkl` binaires sont exclus (utiliser `retrain_ndx.py` pour les régénérer)
- Voir [`.env.example`](.env.example) pour la structure de configuration attendue

---

## 📋 Dépendances Principales

| Librairie | Usage |
|---|---|
| `xgboost` | Modèle de classification probabiliste |
| `yfinance` | Données OHLCV historiques (Yahoo Finance) |
| `pandas` / `numpy` | Manipulation des données |
| `scikit-learn` | Pipeline ML, métriques |
| `ta` | Calcul des indicateurs techniques |
| `plotly` / `matplotlib` | Visualisation des résultats |
| `python-dotenv` | Gestion des variables d'environnement |

---

## 📄 Licence

MIT — Libre d'utilisation, modification et distribution.

---

*QuantLab — Construit avec rigueur quantitative. Aucune garantie de performance future.*
