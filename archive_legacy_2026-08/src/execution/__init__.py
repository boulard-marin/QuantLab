"""
src/execution/__init__.py
==========================
Module d'exécution — connexion aux plateformes et brokers (MetaTrader 5 & Alpaca).
"""
from .mt5_execution import MT5Execution
from .alpaca_execution import AlpacaExecution

__all__ = ["MT5Execution", "AlpacaExecution"]
