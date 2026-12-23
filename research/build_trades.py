"""Exporte les trades simulés des chapitres 7 et 9 vers reports/trades_simules.csv,
leurs courbes de capital vers reports/courbes_simulees.csv et leur bilan vers
reports/bilan_simule.csv. Les stratégies y portent un nom de code (voir ``STRATEGIES``).

Usage (depuis la racine du dépôt) :

    python -m research.build_trades
"""

from __future__ import annotations

import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from research import run_all
from research.chapitres import c7_walkforward, c9_hors_echantillon
from research.lab import backtest, data, style

REPORTS = data.ROOT / "reports"
CAPITAL = 10_000.0
COST_BP = c7_walkforward.COST_BP
HOLD = "Garder l'indice"
#: Nom de code → stratégie du chapitre 7.
STRATEGIES = {"Vigie": "XGBoost V2 (18 indicateurs, tuné)",
              "Faucon": "XGBoost baseline (13 indicateurs)",
              "Sentinelle": "Tendance SMA200"}
BACKTEST, FROZEN = "Backtest", "Modèle figé"


def simulations() -> dict[str, dict[str, tuple[pd.Series, pd.Series]]]:
    """Par phase et par nom de code : (position 0/1, rendement log net du jour)."""
    ctx = run_all.build_context()
    style.apply()
    with tempfile.TemporaryDirectory() as folder:
        ctx["fig_dir"] = Path(folder)
        c7_walkforward.run(ctx)
    s = ctx["c7_series"]
    out = {BACKTEST: {name: (s["positions"][key], s["strat"][key])
                      for name, key in STRATEGIES.items()}}
    out[BACKTEST][HOLD] = (s["positions"]["Buy & Hold ^NDX"], s["strat"]["Buy & Hold ^NDX"])

    bundle = pickle.loads(c9_hors_echantillon.MODEL.read_bytes())
    frame = c9_hors_echantillon.build_feature_set(ctx["fresh"], is_training=True)
    post = frame.loc[frame.index > pd.Timestamp(data.FREEZE_DATE)]
    prob = bundle["model"].predict_proba(post[bundle["features"]])[:, 1]
    rf = ctx["rf_fresh"].loc[post.index]
    out[FROZEN] = {}
    for name, pos in (("Vigie", pd.Series(prob > c9_hors_echantillon.THRESH, index=post.index)),
                      (HOLD, pd.Series(1.0, index=post.index))):
        pos = pos.astype(float)
        out[FROZEN][name] = (pos, backtest.strategy_log_returns(
            pos, post["Target_Return_1d"], rf, COST_BP))
    out["next_day"] = {"dates": (pd.Series(ctx["fresh"].index[1:], index=ctx["fresh"].index[:-1]),
                                 pd.Series(dtype=float))}
    return out


def trades(name: str, phase: str, pos: pd.Series, log_ret: pd.Series,
           following: pd.Series) -> list[list]:
    """Regroupe les jours investis. La position de t court jusqu'à la clôture suivante."""
    rows, capital, start = [], CAPITAL, None
    held = pos.to_numpy() > 0
    growth = np.exp(log_ret.to_numpy())
    for i, day in enumerate(pos.index):
        if held[i] and start is None:
            start, before = i, capital
        capital *= growth[i]
        last = i + 1 == len(held)
        if start is not None and held[i] and (last or not held[i + 1]):
            # le coût de sortie tombe sur la première journée hors marché
            after = capital * (1 if last else 1 - COST_BP / 1e4)
            rows.append([name, phase, "Nasdaq-100", "Achat", pos.index[start].date(),
                         following[day].date(), i - start + 1, after / before - 1, after - before])
            start = None
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sims = simulations()
    following = sims.pop("next_day")["dates"][0]
    ctx = run_all.build_context()
    rows = [r for phase, group in sims.items() for name, (pos, lr) in group.items()
            if name != HOLD for r in trades(name, phase, pos, lr, following)]
    rows.sort(key=lambda r: (r[4], r[0]))
    table = pd.DataFrame(rows, columns=["strategie", "phase", "marche", "sens", "entree", "sortie",
                                        "jours", "resultat_net", "gain_eur"])
    table.to_csv(REPORTS / "trades_simules.csv", index=False, float_format="%.6f",
                 lineterminator="\n")
    curves, summary = [], []
    for phase, group in sims.items():
        for name, (pos, lr) in group.items():
            wealth = CAPITAL * np.exp(lr.cumsum())
            wealth.index = pd.DatetimeIndex([following[d] for d in wealth.index])
            for day, value in wealth.resample("W-FRI").last().dropna().items():
                curves.append([phase, name, day.date(), round(float(value), 2)])
            m = backtest.metrics(lr, ctx["rf_audit" if phase == BACKTEST else "rf_fresh"]
                                 .loc[pos.index], pos)
            summary.append([phase, name, following[pos.index[0]].date(), wealth.index[-1].date(),
                            CAPITAL * (1 + m["total_return"]), m["max_dd"], m["sharpe"]])
    pd.DataFrame(curves, columns=["phase", "strategie", "semaine", "capital"]).to_csv(
        REPORTS / "courbes_simulees.csv", index=False, lineterminator="\n")
    pd.DataFrame(summary, columns=["phase", "strategie", "debut", "fin", "capital_final",
                                   "pire_baisse", "sharpe"]).to_csv(
        REPORTS / "bilan_simule.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(f"{len(table)} trades simulés exportés")


if __name__ == "__main__":
    main()
