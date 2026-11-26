"""
test_paper_broker.py
====================
Tests unitaires pour le module PaperBroker.
"""

import sys
import tempfile
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from paper_broker import PaperBroker


def test_paper_broker_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "test_portfolio.json"
        broker = PaperBroker(portfolio_path=json_path, initial_capital=1000.0, leverage=2.0)

        # 1. État initial
        summary = broker.get_summary(current_price=680.0)
        assert summary["capital"] == 1000.0
        assert summary["position"] is None
        assert summary["total_trades"] == 0

        # 2. Ouverture de position
        res = broker.open_position(
            date="2026-07-30",
            entry_price=680.0,
            sl=665.0,
            tp=710.0,
            prob=0.58,
            lots=0.02,
            symbol="QQQ",
        )
        assert res["action"] == "OPEN"
        assert broker.is_invested() is True

        # 3. Maintien (Hold)
        res_hold = broker.open_position(
            date="2026-07-30",
            entry_price=680.0,
            sl=665.0,
            tp=710.0,
            prob=0.58,
            lots=0.02,
        )
        assert res_hold["action"] == "HOLD"

        # 4. PnL latent calculé
        summary_lat = broker.get_summary(current_price=690.0)
        # Gain: (690 - 680)/680 * 2000 = +29.41 EUR
        assert summary_lat["latent_pnl_eur"] > 25.0

        # 5. Clôture sur Take-Profit
        res_tp = broker.check_sl_tp(date="2026-07-31", high=715.0, low=675.0)
        assert res_tp is not None
        assert res_tp["action"] == "CLOSE"
        assert res_tp["trade"]["result"] == "WIN"
        assert broker.is_invested() is False
        assert broker.portfolio["capital"] > 1000.0
