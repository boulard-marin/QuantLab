"""
test_twelvedata_fetcher.py
==========================
Tests unitaires pour le module TwelveDataFetcher.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from data.twelvedata_fetcher import TwelveDataFetcher


def test_fetcher_initialization():
    fetcher = TwelveDataFetcher(api_key="test_key_123", symbol="QQQ")
    assert fetcher.api_key == "test_key_123"
    assert fetcher.symbol == "QQQ"
    assert fetcher.is_configured is True


def test_fetcher_not_configured():
    fetcher = TwelveDataFetcher(api_key="", symbol="QQQ")
    assert fetcher.is_configured is False
    assert fetcher.get_quote() is None
    assert fetcher.get_time_series() is None


def test_fetcher_real_quote():
    fetcher = TwelveDataFetcher()
    if not fetcher.is_configured:
        pytest.skip("Twelve Data API Key non configurée dans .env")

    quote = fetcher.get_quote("QQQ")
    assert quote is not None
    assert quote["symbol"] == "QQQ"
    assert "close" in quote
    assert quote["close"] is not None
    assert quote["close"] > 0
