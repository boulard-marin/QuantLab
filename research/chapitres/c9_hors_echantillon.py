"""Chapitre 9 — Le seul vrai hors-échantillon : après le gel du modèle V2.

Le modèle V2 de production (``xgb_nasdaq_v2_latest.pkl``) a été entraîné le
2026-08-05 sur des données arrêtées au 2026-07-31. Les séances postérieures
n'existaient pas quand ses features, ses hyperparamètres et son seuil ont été
choisis : c'est un test que personne n'a pu « regarder » à l'avance.
Limite déclarée : le gel n'est attesté que par la date du fichier et ses
métadonnées internes, pas par un horodatage public (commit/push) antérieur.
"""

from __future__ import annotations

import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from research.lab import backtest, data, stats, style

sys.path.insert(0, str(data.ROOT / "src"))
from features.feature_engineering import build_feature_set  # noqa: E402

MODEL = data.ROOT / "models" / "saved_models" / "xgb_nasdaq_v2_latest.pkl"
THRESH = 0.54


def run(ctx) -> dict:
    if not MODEL.exists():
        return {"skipped": "modèle figé absent (fichier .pkl non versionné)"}
    bundle = pickle.loads(MODEL.read_bytes())
    model, feats = bundle["model"], bundle["features"]
    df = build_feature_set(ctx["fresh"], is_training=True)
    post = df.loc[df.index > pd.Timestamp(data.FREEZE_DATE)]
    prob = pd.Series(model.predict_proba(post[feats])[:, 1], index=post.index)
    label = post["Target_Binary"]
    fwd = post["Target_Return_1d"]
    rf = ctx["rf_fresh"].loc[post.index]
    pos = (prob > THRESH).astype(float)
    s_v2 = backtest.strategy_log_returns(pos, fwd, rf, 2.0)
    s_bh = backtest.strategy_log_returns(pd.Series(1.0, index=post.index), fwd, rf, 2.0)
    m_v2, m_bh = backtest.metrics(s_v2, rf, pos), backtest.metrics(s_bh, rf)
    n = len(post)
    hit = float(((prob > 0.5).astype(int) == label).mean())
    traded = pos.astype(bool)
    hit_traded = float(label[traded].mean()) if traded.any() else float("nan")
    auc = float(roc_auc_score(label, prob)) if label.nunique() == 2 else float("nan")
    rng = np.random.default_rng(ctx["seed"] + 9)
    boot = []
    for _ in range(2000):
        ix = stats.stationary_bootstrap_indices(n, 10, rng)
        boot.append(np.expm1(s_v2.values[ix].sum()) - np.expm1(s_bh.values[ix].sum()))
    diff_ci = np.percentile(boot, [2.5, 97.5]).tolist()
    need = {str(sr): stats.required_days(sr) for sr in (0.25, 0.5, 1.0)}

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.8, 1]})
    a1.plot(s_bh.index, np.expm1(s_bh.cumsum()) * 100, color=style.INK, lw=1.5,
            label=f"Buy & Hold ^NDX : {m_bh['total_return']:+.1%}")
    a1.plot(s_v2.index, np.expm1(s_v2.cumsum()) * 100, color=style.BLUE, lw=1.8,
            label=f"V2 figé, p > {THRESH} : {m_v2['total_return']:+.1%}")
    a1.axhline(0, color=style.AXIS, lw=0.8)
    a1.set_ylabel("Rendement cumulé (%)")
    a1.set_title(f"Après le gel : {post.index[0]:%Y-%m-%d} → {post.index[-1]:%Y-%m-%d} ({n} séances jamais vues)")
    a1.legend(loc="lower left")
    a2.fill_between(prob.index, 0.5, prob, where=prob > THRESH, color=style.BLUE, alpha=0.35, lw=0, step="mid",
                    label="Investi")
    a2.plot(prob.index, prob, color=style.BLUE, lw=1.0, drawstyle="steps-mid")
    a2.axhline(THRESH, color=style.ORANGE, lw=1.2, ls="--", label=f"Seuil {THRESH}")
    a2.set_ylabel("P(hausse) prédite")
    a2.legend(loc="upper left", fontsize=7.5)
    style.caption(fig, f"Écart de rendement V2 − B&H : IC 95 % bootstrap [{diff_ci[0]:+.1%} ; {diff_ci[1]:+.1%}]. "
                       f"Détecter un Sharpe de 0,5 exige ≈ {need['0.5'] / 252:.0f} ans de données. "
                       "Script : research/chapitres/c9_hors_echantillon.py")
    f15 = style.save(fig, ctx["fig_dir"], "15_apres_le_gel.png")

    return {"model_version": bundle.get("version"), "trained_on": bundle.get("trained_on"),
            "data_as_of": bundle.get("data_as_of"), "features": feats,
            "start": str(post.index[0].date()), "end": str(post.index[-1].date()), "n_days": n,
            "v2": m_v2, "bh": m_bh, "hit_rate_direction": hit, "up_rate_when_invested": hit_traded,
            "base_up_rate": float(label.mean()), "auc": auc, "diff_total_return_ci95": diff_ci,
            "required_days_for_sharpe": need, "figures": [f15]}
