# archive_legacy_2026-08/

Ce dossier contient les modules **archivés** lors de la simplification du
2026-08 (à la demande de l'utilisateur, en complément de l'audit
`docs/AUDIT_QUANTLAB_2026.md`).

## Pourquoi

L'usage réel du projet est **100% manuel** : tous les ordres sont passés à
la main dans xStation 5 à partir du rapport de `src/daily_signal_xtb.py`,
qui ne dépend que de `yfinance`. Les modules ci-dessous, conçus pour un flux
**automatique** (MetaTrader 5, Alpaca, Twelve Data, simulation de
portefeuille), ne sont donc plus utilisés et ont été sortis du chemin actif
pour alléger le projet.

**Rien n'est supprimé** : ces fichiers fonctionnent toujours et peuvent être
remis en place si un flux d'exécution automatique redevient utile un jour.

## Contenu

| Fichier | Rôle (quand il était actif) |
|---|---|
| `src/live_signal_high_pnl.py` | Pipeline live complet (Twelve Data + PaperBroker + MT5 + Alpaca) |
| `src/paper_broker.py` | Simulateur de portefeuille JSON, utilisé par `live_signal_high_pnl.py` |
| `src/data/twelvedata_fetcher.py` | Client API Twelve Data (données temps réel) |
| `src/execution/mt5_execution.py` | Exécution automatique d'ordres sur MetaTrader 5 |
| `src/execution/alpaca_execution.py` | Exécution automatique d'ordres sur Alpaca Paper Trading |
| `src/execution/test_connection.py` | Test de connexion Twelve Data |
| `src/execution/__init__.py` | Init du package `execution` |
| `tests/test_mt5_execution.py`, `tests/test_paper_broker.py`, `tests/test_twelvedata_fetcher.py` | Tests unitaires des modules ci-dessus |
| `_stale_pycache/` | Caches `.pyc` résiduels (ignorés par git, sans importance) |

## Pour réactiver

1. Déplacer les fichiers vers leurs emplacements d'origine (voir tableau).
2. Renseigner `TWELVEDATA_API_KEY` / `ALPACA_API_KEY` dans `.env` (voir
   `.env.example`).
3. `pip install -r requirements.txt` après avoir ré-ajouté `metatrader5`
   et `alpaca-py` (retirés lors de ce nettoyage — voir git history de
   `requirements.txt`).
