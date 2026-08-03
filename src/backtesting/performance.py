"""
performance.py
==============
Métriques de performance avancées pour QuantLab.

Classes
-------
PerformanceAnalyzer
    Calcule Sharpe, Sortino, Calmar, Max Drawdown,
    Profit Factor et génère un rapport complet.
"""

import numpy as np
import pandas as pd
from typing import Optional


class PerformanceAnalyzer:
    """
    Analyse les métriques de performance d'une stratégie de trading
    à partir d'une série de rendements quotidiens.

    Parameters
    ----------
    returns : pd.Series
        Série de rendements logarithmiques quotidiens de la stratégie.
    benchmark_returns : pd.Series, optional
        Rendements du benchmark (ex: Buy & Hold S&P 500).
    risk_free_rate : float
        Taux sans risque annualisé (défaut: 0.04 = 4%).
    trading_days : int
        Nombre de jours de trading par an (défaut: 252).
    """

    def __init__(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.04,
        trading_days: int = 252,
    ):
        self.returns = returns.dropna()
        self.benchmark = benchmark_returns.dropna() if benchmark_returns is not None else None
        self.rf = risk_free_rate
        self.T = trading_days

    # ------------------------------------------------------------------
    # Métriques core
    # ------------------------------------------------------------------

    def total_return(self) -> float:
        """Rendement cumulé total (en %)."""
        return float((np.exp(self.returns.sum()) - 1) * 100)

    def annualized_return(self) -> float:
        """Rendement annualisé (CAGR en %)."""
        n_years = len(self.returns) / self.T
        if n_years <= 0:
            return 0.0
        total = np.exp(self.returns.sum())
        return float((total ** (1 / n_years) - 1) * 100)

    def annualized_volatility(self) -> float:
        """Volatilité annualisée (en %)."""
        return float(self.returns.std() * np.sqrt(self.T) * 100)

    def sharpe_ratio(self) -> float:
        """Sharpe Ratio annualisé."""
        rf_daily = self.rf / self.T
        excess = self.returns - rf_daily
        if excess.std() == 0:
            return 0.0
        return float((excess.mean() / excess.std()) * np.sqrt(self.T))

    def sortino_ratio(self) -> float:
        """
        Sortino Ratio — pénalise uniquement la volatilité négative.
        Plus pertinent que le Sharpe en trading directionnel.
        """
        rf_daily = self.rf / self.T
        excess = self.returns - rf_daily
        downside = excess[excess < 0]
        if len(downside) == 0 or downside.std() == 0:
            return np.inf
        downside_std = downside.std() * np.sqrt(self.T)
        annualized_excess = excess.mean() * self.T
        return float(annualized_excess / downside_std)

    def max_drawdown(self) -> dict:
        """
        Max Drawdown — chute maximale du pic au creux.

        Returns
        -------
        dict avec 'pct' (drawdown en %), 'duration_days' et 'equity_curve'.
        """
        equity = np.exp(self.returns.cumsum())
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        max_dd = float(drawdown.min() * 100)

        # Durée du pire drawdown (en jours)
        underwater = (drawdown < 0)
        if underwater.any():
            # Calcule la plus longue séquence consecutive sous l'eau
            groups = (underwater != underwater.shift()).cumsum()
            duration = int(underwater.groupby(groups).sum().max())
        else:
            duration = 0

        return {
            'pct': max_dd,
            'duration_days': duration,
            'drawdown_series': drawdown,
            'equity_curve': equity,
        }

    def calmar_ratio(self) -> float:
        """
        Calmar Ratio = Rendement annualisé / |Max Drawdown|.
        Idéal pour comparer des stratégies avec horizons différents.
        """
        ann_ret = self.annualized_return()
        max_dd = abs(self.max_drawdown()['pct'])
        if max_dd == 0:
            return np.inf
        return float(ann_ret / max_dd)

    def profit_factor(self) -> float:
        """
        Profit Factor = Somme des gains / Somme des pertes.
        > 1.5 est considéré bon, > 2 est excellent.
        """
        gains = self.returns[self.returns > 0].sum()
        losses = abs(self.returns[self.returns < 0].sum())
        if losses == 0:
            return np.inf
        return float(gains / losses)

    def win_rate(self) -> float:
        """Taux de jours positifs (en %)."""
        return float((self.returns > 0).mean() * 100)

    # ------------------------------------------------------------------
    # Benchmark comparison
    # ------------------------------------------------------------------

    def information_ratio(self) -> Optional[float]:
        """Information Ratio vs benchmark (si fourni)."""
        if self.benchmark is None:
            return None
        aligned = self.returns.align(self.benchmark, join='inner')
        active = aligned[0] - aligned[1]
        if active.std() == 0:
            return 0.0
        return float((active.mean() / active.std()) * np.sqrt(self.T))

    # ------------------------------------------------------------------
    # Rapport complet
    # ------------------------------------------------------------------

    def full_report(self) -> pd.DataFrame:
        """
        Génère un rapport complet de toutes les métriques.

        Returns
        -------
        pd.DataFrame
            Table des métriques avec colonnes ['Métrique', 'Valeur', 'Benchmark'].
        """
        dd = self.max_drawdown()

        metrics = {
            'Rendement Cumulé (%)':      f"{self.total_return():.2f}%",
            'Rendement Annualisé (%)':   f"{self.annualized_return():.2f}%",
            'Volatilité Annualisée (%)': f"{self.annualized_volatility():.2f}%",
            'Sharpe Ratio':              f"{self.sharpe_ratio():.3f}",
            'Sortino Ratio':             f"{self.sortino_ratio():.3f}",
            'Calmar Ratio':              f"{self.calmar_ratio():.3f}",
            'Max Drawdown (%)':          f"{dd['pct']:.2f}%",
            'Durée Max DD (jours)':      f"{dd['duration_days']}",
            'Profit Factor':             f"{self.profit_factor():.3f}",
            'Win Rate (%)':              f"{self.win_rate():.2f}%",
        }

        if self.benchmark is not None:
            bench_analyzer = PerformanceAnalyzer(self.benchmark, risk_free_rate=self.rf)
            bench_values = {
                'Rendement Cumulé (%)':      f"{bench_analyzer.total_return():.2f}%",
                'Rendement Annualisé (%)':   f"{bench_analyzer.annualized_return():.2f}%",
                'Volatilité Annualisée (%)': f"{bench_analyzer.annualized_volatility():.2f}%",
                'Sharpe Ratio':              f"{bench_analyzer.sharpe_ratio():.3f}",
                'Sortino Ratio':             f"{bench_analyzer.sortino_ratio():.3f}",
                'Calmar Ratio':              f"{bench_analyzer.calmar_ratio():.3f}",
                'Max Drawdown (%)':          f"{bench_analyzer.max_drawdown()['pct']:.2f}%",
                'Durée Max DD (jours)':      f"{bench_analyzer.max_drawdown()['duration_days']}",
                'Profit Factor':             f"{bench_analyzer.profit_factor():.3f}",
                'Win Rate (%)':              f"{bench_analyzer.win_rate():.2f}%",
            }
            ir = self.information_ratio()
            metrics['Information Ratio'] = f"{ir:.3f}" if ir is not None else "N/A"
            bench_values['Information Ratio'] = "—"
        else:
            bench_values = {k: "—" for k in metrics}

        report = pd.DataFrame({
            'Métrique': list(metrics.keys()),
            'Stratégie': list(metrics.values()),
            'Benchmark (B&H)': list(bench_values.values()),
        })
        return report
