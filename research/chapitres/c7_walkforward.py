"""Chapitre 7 — Le moteur XGBoost en walk-forward : reproduction indépendante de l'audit.

1. Refaire le tuning de l'audit (grille de 32 combinaisons, 75 % les plus anciens).
2. Rejouer baseline et V2 en walk-forward sur le hold-out (25 % récents).
3. Rejouer AUSSI les 31 autres combinaisons de la grille sur le hold-out :
   le « jardin des chemins qui bifurquent » — ce qu'on aurait obtenu en
   choisissant autrement.
4. Recalculer les métriques avec cash rémunéré (^IRX) et coûts de transaction.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import pickle
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from research.lab import backtest, data, stats, style

sys.path.insert(0, str(data.ROOT / "src"))
from backtesting.performance import PerformanceAnalyzer  # noqa: E402
from features.feature_engineering import FEATURES_ENRICHED, FEATURES_V2_ALL, build_feature_set  # noqa: E402
from models.xgb_walkforward import (  # noqa: E402
    XGB_PARAMS_CONSERVATIVE, XGB_PARAMS_V2, XGB_PARAMS_V2_TUNED, XGB_TUNING_GRID,
    XGBWalkForwardEngine, filter_correlated_features, tune_hyperparameters,
)

TRAIN_WINDOW = 756
TUNE_FRACTION = 0.75
THRESH = 0.54
COST_BP = 2.0
COSTS_GRID = [0.0, 2.0, 5.0, 10.0]


def _wf(eval_slice, feats, params, cache_dir, key):
    path = cache_dir / f"wf_{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    eng = XGBWalkForwardEngine(train_window=TRAIN_WINDOW, test_window=21, features=feats,
                               params=params, corr_threshold=0.90, confidence_threshold=THRESH,
                               verbose=False)
    eng.fit_predict(eval_slice)
    out = {"prob": pd.Series(eng.predictions_, index=eng.dates_),
           "label": pd.Series(eng.true_labels_, index=eng.dates_),
           "audit_returns": eng.strategy_returns_, "features_used": eng.features_used_,
           "n_windows": eng.n_windows_,
           "importances": eng.feature_importances_.to_dict("records")}
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def _audit_metrics(run, fwd):
    """Les métriques exactement comme l'audit les calculait (PerformanceAnalyzer, rf 4 %, cash à 0, sans coûts)."""
    ana = PerformanceAnalyzer(returns=run["audit_returns"], benchmark_returns=fwd, risk_free_rate=0.04)
    hc = run["prob"] > THRESH
    win = float(((run["prob"][hc] > 0.5).astype(int) == run["label"][hc]).mean() * 100)
    return {"auc": float(roc_auc_score(run["label"], run["prob"])), "win_rate": win,
            "cagr": ana.annualized_return(), "sharpe": ana.sharpe_ratio(),
            "max_dd": ana.max_drawdown()["pct"], "profit_factor": ana.profit_factor()}


def run(ctx) -> dict:
    cache = ctx["cache"]
    df = build_feature_set(ctx["audit"], is_training=True)
    boundary = int(len(df) * TUNE_FRACTION)
    tuning_slice = df.iloc[:boundary]
    eval_slice = df.iloc[boundary - TRAIN_WINDOW:]
    feats_base = filter_correlated_features(df, FEATURES_ENRICHED, 0.90, verbose=False)
    feats_v2 = filter_correlated_features(df, FEATURES_V2_ALL, 0.90, verbose=False)

    # 1. Tuning (sortie console capturée pour garder les 32 AUC de validation)
    tpath = cache / "tuning.pkl"
    if tpath.exists():
        best, log = pickle.loads(tpath.read_bytes())
    else:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            best = tune_hyperparameters(tuning_slice, feats_v2, grid=XGB_TUNING_GRID,
                                        base_params=XGB_PARAMS_V2, n_val_folds=4, val_window=63,
                                        train_window=TRAIN_WINDOW, verbose=True)
        log = buf.getvalue()
        cache.mkdir(parents=True, exist_ok=True)
        tpath.write_bytes(pickle.dumps((best, log)))
    tune_aucs = [float(x) for x in re.findall(r"-> AUC moy=([0-9.]+) \(std", log)]
    grid_keys = list(XGB_TUNING_GRID)
    reproduces = all(best[k] == XGB_PARAMS_V2_TUNED[k] for k in grid_keys)
    rerun_key = "g_" + "_".join(str(best[k]) for k in grid_keys)

    # 2-3. Walk-forward hold-out : baseline + 32 combinaisons
    runs = {"baseline": _wf(eval_slice, feats_base, XGB_PARAMS_CONSERVATIVE, cache, "baseline")}
    combos = list(itertools.product(*XGB_TUNING_GRID.values()))
    for vals in combos:
        params = {**XGB_PARAMS_V2, **dict(zip(grid_keys, vals))}
        key = "g_" + "_".join(str(v) for v in vals)
        runs[key] = _wf(eval_slice, feats_v2, params, cache, key)
    # V2 = la combinaison FIGÉE dans le code et dans le modèle de production
    # (XGB_PARAMS_V2_TUNED), c'est elle que l'audit a publiée.
    v2_key = "g_" + "_".join(str(XGB_PARAMS_V2_TUNED[k]) for k in grid_keys)
    runs["v2"] = runs[v2_key]

    idx = runs["v2"]["prob"].index
    fwd = df["Target_Return_1d"].loc[idx]
    rf = ctx["rf_audit"].loc[idx]
    close = ctx["audit"]["Close"]
    sma200 = close.rolling(200).mean()

    positions = {
        "Buy & Hold ^NDX": pd.Series(1.0, index=idx),
        "Tendance SMA200": (close > sma200).astype(float).loc[idx],
        "XGBoost baseline (13 indicateurs)": (runs["baseline"]["prob"] > THRESH).astype(float),
        "XGBoost V2 (18 indicateurs, tuné)": (runs["v2"]["prob"] > THRESH).astype(float),
    }
    strat = {k: backtest.strategy_log_returns(p, fwd, rf, COST_BP) for k, p in positions.items()}
    table = {k: backtest.metrics(strat[k], rf, positions[k]) for k in strat}
    cost_sens = {k: {str(c): backtest.metrics(backtest.strategy_log_returns(p, fwd, rf, c), rf)["sharpe"]
                     for c in COSTS_GRID} for k, p in positions.items()}
    audit_view = {"baseline": _audit_metrics(runs["baseline"], fwd), "v2": _audit_metrics(runs["v2"], fwd)}

    # jardin des chemins : Sharpe net de chaque combinaison sur le hold-out
    garden = {}
    for vals in combos:
        key = "g_" + "_".join(str(v) for v in vals)
        p = (runs[key]["prob"] > THRESH).astype(float)
        m = backtest.metrics(backtest.strategy_log_returns(p, fwd, rf, COST_BP), rf, p)
        garden[key] = {"sharpe": m["sharpe"], "cagr": m["cagr"],
                       "auc": float(roc_auc_score(runs[key]["label"], runs[key]["prob"])),
                       "pf_audit": _audit_metrics(runs[key], fwd)["profit_factor"]}
    g_sh = np.array([g["sharpe"] for g in garden.values()])

    # ---- Figure 10 : schéma du walk-forward ---------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    total = len(df)
    ax.axvspan(0, boundary, color=style.NEUTRAL, zorder=0)
    ax.text(boundary / 2, 7.4, f"Tranche de tuning (75 %) : {df.index[0]:%Y-%m} → {df.index[boundary - 1]:%Y-%m}",
            ha="center", fontsize=8.5, color=style.INK_2)
    ax.text(boundary + (total - boundary) / 2, 7.4, f"Hold-out (25 %) : {df.index[boundary]:%Y-%m} → {df.index[-1]:%Y-%m}",
            ha="center", fontsize=8.5, color=style.INK_2)
    for i, k in enumerate(range(0, 6)):
        s = boundary - TRAIN_WINDOW + k * 21 * 13
        ax.barh(6 - i, TRAIN_WINDOW, left=s, color=style.BLUE, height=0.55)
        ax.barh(6 - i, 21 * 3, left=s + TRAIN_WINDOW, color=style.ORANGE, height=0.55)
    ax.axvline(boundary, color=style.INK, lw=1.2)
    ax.set_yticks([])
    ax.set_ylim(0, 8)
    ax.set_xlim(0, total)
    ticks = np.linspace(0, total - 1, 8).astype(int)
    ax.set_xticks(ticks, [f"{df.index[t]:%Y}" for t in ticks])
    ax.grid(False)
    ax.set_title("Walk-forward : entraîner 756 j (bleu), prédire 21 j (orange), glisser, recommencer")
    style.caption(fig, f"{runs['v2']['n_windows']} fenêtres sur le hold-out (une sur treize dessinée, durée du test grossie ×3). "
                       "Le tuning n'utilise que la zone grise. Script : research/chapitres/c7_walkforward.py")
    f10 = style.save(fig, ctx["fig_dir"], "10_schema_walkforward.png")

    # ---- Figure 11 : courbes de capital et sous-l'eau -------------------------
    cols = [style.INK, style.YELLOW, style.ORANGE, style.BLUE]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for (k, lr), col in zip(strat.items(), cols):
        eq = np.exp(lr.cumsum())
        a1.plot(eq.index, eq, color=col, lw=1.5 if "V2" in k or "Buy" in k else 1.2,
                label=f"{k} — Sharpe {table[k]['sharpe']:.2f}")
        a2.plot(eq.index, stats.drawdown_series(lr) * 100, color=col, lw=1.0)
    a1.set_yscale("log")
    a1.set_ylabel("Capital (base 1, log)")
    a1.set_title(f"Hold-out {idx[0]:%Y-%m} → {idx[-1]:%Y-%m}, net de {COST_BP:g} pb par changement, cash à ^IRX")
    a1.legend(loc="upper left", fontsize=8)
    a2.set_ylabel("Drawdown (%)")
    style.caption(fig, "Positions décidées à la clôture t, rendement t→t+1. Script : research/chapitres/c7_walkforward.py")
    f11 = style.save(fig, ctx["fig_dir"], "11_backtest_holdout.png")

    # ---- Figure 12 : le jardin des chemins qui bifurquent --------------------
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    b1.scatter(tune_aucs, [garden[k]["auc"] for k in garden], s=28, color=style.BLUE, alpha=0.8,
               edgecolor=style.SURFACE, lw=0.8)
    vi = list(garden).index(v2_key)
    b1.scatter([tune_aucs[vi]], [garden[v2_key]["auc"]], s=70, color=style.ORANGE, zorder=3,
               edgecolor=style.SURFACE, lw=1.2, label="V2 figée (production)")
    ri = list(garden).index(rerun_key)
    if ri != vi:
        b1.scatter([tune_aucs[ri]], [garden[rerun_key]["auc"]], s=70, color=style.AQUA, zorder=3,
                   marker="D", edgecolor=style.SURFACE, lw=1.2, label="Choix du tuning rejoué")
    b1.set_xlabel("AUC de validation pendant le tuning")
    b1.set_ylabel("AUC sur le hold-out")
    b1.set_title("Le classement du tuning prédit-il le hold-out ?")
    b1.legend(loc="lower right")
    b2.hist(g_sh, bins=12, color=style.BLUE, alpha=0.75, edgecolor=style.SURFACE)
    b2.axvline(table["XGBoost V2 (18 indicateurs, tuné)"]["sharpe"], color=style.ORANGE, lw=2, label="V2 figée")
    b2.axvline(table["Buy & Hold ^NDX"]["sharpe"], color=style.INK, lw=1.4, ls="--", label="Buy & Hold")
    b2.set_xlabel("Sharpe net sur le hold-out")
    b2.set_ylabel("Nombre de combinaisons")
    b2.set_title("32 combinaisons, 32 résultats")
    b2.legend(loc="upper left", fontsize=7.5)
    rho = float(pd.Series(tune_aucs).corr(pd.Series([garden[k]["auc"] for k in garden]), method="spearman"))
    style.caption(fig, f"Corrélation de rang AUC tuning / AUC hold-out : {rho:.2f}. "
                       "Script : research/chapitres/c7_walkforward.py")
    f12 = style.save(fig, ctx["fig_dir"], "12_jardin_des_chemins.png")

    # ---- Figure 13 : calibration des probabilités -----------------------------
    pr, lb = runs["v2"]["prob"], runs["v2"]["label"]
    bins = np.quantile(pr, np.linspace(0, 1, 11))
    which = np.clip(np.digitize(pr, bins[1:-1]), 0, 9)
    cal = pd.DataFrame({"p": pr.values, "y": lb.values, "b": which}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    fig, (c1, c2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    se = np.sqrt(cal["y"] * (1 - cal["y"]) / cal["n"])
    c1.errorbar(cal["p"], cal["y"], yerr=1.96 * se, fmt="o", color=style.BLUE, ms=5, capsize=3,
                ecolor=style.INK_2, label="Déciles de probabilité prédite")
    lo, hi = float(pr.min()) - 0.01, float(pr.max()) + 0.01
    c1.plot([lo, hi], [lo, hi], color=style.ORANGE, lw=1.4, ls="--", label="Calibration parfaite")
    c1.axhline(lb.mean(), color=style.AXIS, lw=1, label=f"Taux de hausse de base {lb.mean():.3f}")
    c1.set_xlabel("Probabilité de hausse prédite (V2)")
    c1.set_ylabel("Fréquence de hausse observée")
    c1.set_title("Courbe de calibration (V2, hold-out)")
    c1.legend(loc="upper left", fontsize=7.5)
    c2.hist(pr, bins=40, color=style.BLUE, alpha=0.75, edgecolor=style.SURFACE)
    c2.axvline(THRESH, color=style.ORANGE, lw=1.8, label=f"Seuil de trade {THRESH}")
    c2.set_xlabel("Probabilité prédite")
    c2.set_title("Distribution des probabilités prédites")
    c2.legend(loc="upper left")
    # AUC : IC par bootstrap
    rng = np.random.default_rng(ctx["seed"] + 7)
    aucs = []
    for _ in range(1000):
        ix = stats.stationary_bootstrap_indices(len(pr), 21, rng)
        aucs.append(roc_auc_score(lb.values[ix], pr.values[ix]))
    auc_ci = np.percentile(aucs, [2.5, 97.5]).tolist()
    style.caption(fig, f"AUC hold-out V2 = {audit_view['v2']['auc']:.4f}, IC 95 % bootstrap par blocs [{auc_ci[0]:.3f} ; {auc_ci[1]:.3f}]. "
                       "Script : research/chapitres/c7_walkforward.py")
    f13 = style.save(fig, ctx["fig_dir"], "13_calibration.png")

    # séries utiles au chapitre 8
    ctx["c7_series"] = {"strat": strat, "positions": positions, "rf": rf, "fwd": fwd,
                        "garden_sharpes": g_sh}

    return {"holdout_start": str(idx[0].date()), "holdout_end": str(idx[-1].date()),
            "n_oos_days": int(len(idx)), "n_windows": int(runs["v2"]["n_windows"]),
            "features_baseline": feats_base, "features_v2": feats_v2,
            "tuning": {"best": {k: best[k] for k in grid_keys}, "reproduces_frozen_params": reproduces,
                       "frozen": {k: XGB_PARAMS_V2_TUNED[k] for k in grid_keys},
                       "rerun_best_holdout_sharpe": garden[rerun_key]["sharpe"],
                       "rerun_best_tuning_auc": max(tune_aucs),
                       "frozen_tuning_auc": tune_aucs[list(garden).index(v2_key)],
                       "frozen_tuning_rank": int(sorted(tune_aucs, reverse=True).index(tune_aucs[list(garden).index(v2_key)]) + 1),
                       "auc_min": min(tune_aucs), "auc_max": max(tune_aucs),
                       # SE de l'AUC sous H0 (Mann-Whitney) pour 4×63 = 252 jours de validation
                       "auc_se_252d": float(np.sqrt((126 + 126 + 1) / (12 * 126 * 126))),
                       "n_combos": len(tune_aucs), "rank_corr_tuning_vs_holdout_auc": rho},
            "audit_view": audit_view, "table": table, "cost_bp": COST_BP,
            "cost_sensitivity_sharpe": cost_sens,
            "garden": {"sharpe_min": float(g_sh.min()), "sharpe_median": float(np.median(g_sh)),
                       "sharpe_max": float(g_sh.max()), "sharpe_var": float(g_sh.var(ddof=1)),
                       "rank_of_v2": int((g_sh > table["XGBoost V2 (18 indicateurs, tuné)"]["sharpe"]).sum() + 1),
                       "n_beating_bh": int((g_sh > table["Buy & Hold ^NDX"]["sharpe"]).sum()),
                       "pf_audit_min": float(min(g["pf_audit"] for g in garden.values())),
                       "pf_audit_max": float(max(g["pf_audit"] for g in garden.values()))},
            "auc_v2_ci": auc_ci,
            "importances_v2": runs["v2"]["importances"],
            "figures": [f10, f11, f12, f13]}
