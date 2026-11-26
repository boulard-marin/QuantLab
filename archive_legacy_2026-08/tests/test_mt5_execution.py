"""
test_mt5_execution.py
=====================
Tests unitaires pour le module d'exécution MetaTrader 5 (MT5Execution).
"""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from execution.mt5_execution import MT5Execution, _MT5_AVAILABLE


def test_mt5_module_available():
    """Vérifie que la bibliothèque MetaTrader5 est correctement installée."""
    assert _MT5_AVAILABLE is True


def test_compute_lots_sizing():
    """Vérifie l'algorithme de sizing des lots selon les contraintes du broker."""
    executor = MT5Execution()
    # Si le symbole est détecté sur MT5
    if executor.is_connected and executor.symbol:
        lots = executor.compute_lots(executor.symbol, entry_price=280.0, desired_capital_eur=1000.0)
        assert lots > 0
        assert isinstance(lots, (float, int))


def test_mt5_connection_and_account():
    """Vérifie la connexion MT5 et la structure du compte."""
    executor = MT5Execution()
    if not executor.is_connected:
        pytest.skip("MetaTrader 5 terminal non lancé sur la machine locale")

    acc = executor.get_account_summary()
    assert acc["connected"] is True
    assert "login" in acc
    assert "balance" in acc
    assert acc["balance"] > 0
    assert "currency" in acc
    assert executor.symbol is not None


def test_mt5_execute_signal_interface():
    """Vérifie que execute_signal renvoie un statut structuré valide."""
    executor = MT5Execution()
    if not executor.is_connected:
        pytest.skip("MetaTrader 5 terminal non lancé sur la machine locale")

    res = executor.execute_signal(
        signal="BUY",
        prob=0.56,
        close_price=687.99,
        sl=672.29,
        tp=719.39,
        atr_raw=15.70,
        desired_capital_eur=1000.0,
    )
    assert "status" in res
    assert res["status"] in ("EXECUTED", "HOLD", "MARKET_CLOSED", "FAILED")
