"""Backtest : de la position (0/1) au rendement net, avec cash rémunéré et coûts.

Convention temporelle (anti-fuite) : la position ``pos[t]`` est décidée à la
clôture du jour t avec l'information disponible en t, et elle reçoit le
rendement de t → t+1 (``Target_Return_1d`` du pipeline). Le cash reçoit le
taux sans risque du jour t. Chaque changement de position coûte ``cost_bp``
points de base de la valeur du portefeuille (spread + glissement).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats


def strategy_log_returns(pos: pd.Series, fwd_log_ret: pd.Series, rf: pd.Series,
                         cost_bp: float = 0.0) -> pd.Series:
    pos = pos.astype(float)
    simple = np.expm1(fwd_log_ret)
    turnover = pos.diff().abs().fillna(pos.iloc[0])
    gross = pos * simple + (1 - pos) * rf
    net = gross - turnover * cost_bp / 1e4
    return np.log1p(net)


def metrics(log_ret: pd.Series, rf: pd.Series, pos: pd.Series | None = None) -> dict:
    lr = log_ret.dropna()
    years = len(lr) / 252
    excess = np.expm1(lr) - rf.loc[lr.index]
    out = {
        "n_days": int(len(lr)),
        "cagr": float(np.exp(lr.sum()) ** (1 / years) - 1),
        "vol": float(np.expm1(lr).std(ddof=1) * np.sqrt(252)),
        "sharpe": stats.sharpe(excess.values),
        "max_dd": stats.max_drawdown(lr.values),
        "total_return": float(np.expm1(lr.sum())),
    }
    if pos is not None:
        p = pos.loc[lr.index].astype(float)
        out["exposure"] = float(p.mean())
        out["trades_per_year"] = float(p.diff().abs().sum() / years)
    return out
