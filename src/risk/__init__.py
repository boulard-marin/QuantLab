"""
src/risk/__init__.py
====================
Module de gestion du risque — QuantLab.

Exports
-------
ATRRiskManager   : Stop-Loss / Take-Profit basés sur l'ATR 14.
KellyPositionSizer : Sizing dynamique des positions (Quarter-Kelly).
"""

from .atr_risk_manager import ATRRiskManager
from .kelly_sizer import KellyPositionSizer

__all__ = ["ATRRiskManager", "KellyPositionSizer"]
