"""Chapitre 8 — Inférence : le résultat du hold-out est-il distinguable du hasard ?

Trois tests complémentaires sur la stratégie V2 :
* bootstrap stationnaire apparié de la différence de Sharpe V2 − Buy & Hold ;
* hypothèse nulle de « timing aléatoire » : même exposition, même persistance ;
* Sharpe dégonflé (DSR) : correction pour le nombre d'essais (32 + baseline).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from research.lab import backtest, stats, style

V2 = "XGBoost V2 (18 indicateurs, tuné)"
BH = "Buy & Hold ^NDX"


def _random_masks(n, n_sims, p01, p10, p_start, rng):
    """Positions 0/1 suivant une chaîne de Markov à deux états (même persistance que V2)."""
    pos = np.empty((n_sims, n))
    pos[:, 0] = rng.random(n_sims) < p_start
    u = rng.random((n_sims, n))
    for t in range(1, n):
        prev = pos[:, t - 1]
        pos[:, t] = np.where(prev == 1, u[:, t] >= p10, u[:, t] < p01)
    return pos


def run(ctx) -> dict:
    if "c7_series" not in ctx:
        from research.chapitres import c7_walkforward
        c7_walkforward.run(ctx)
    s = ctx["c7_series"]
    rng = np.random.default_rng(ctx["seed"] + 8)
    rf = s["rf"]
    cost = 2.0
    ex = {k: (np.expm1(v) - rf).values for k, v in s["strat"].items()}
    n = len(rf)

    # 1. bootstrap apparié de ΔSharpe
    B = 5000
    d = np.empty(B)
    for b in range(B):
        ix = stats.stationary_bootstrap_indices(n, 21, rng)
        d[b] = stats.sharpe(ex[V2][ix]) - stats.sharpe(ex[BH][ix])
    d_obs = stats.sharpe(ex[V2]) - stats.sharpe(ex[BH])
    ci = np.percentile(d, [2.5, 97.5])
    p_boot = float((d - d.mean() + 0 >= d_obs).mean())   # bootstrap recentré sous H0 : Δ = 0

    # 2. timing aléatoire à exposition et persistance égales
    pos = s["positions"][V2].values
    trans = np.diff(pos)
    p01 = float(((pos[:-1] == 0) & (pos[1:] == 1)).sum() / max((pos[:-1] == 0).sum(), 1))
    p10 = float(((pos[:-1] == 1) & (pos[1:] == 0)).sum() / max((pos[:-1] == 1).sum(), 1))
    masks = _random_masks(n, 3000, p01, p10, pos.mean(), rng)
    fwd_s = np.expm1(s["fwd"].values)
    rfv = rf.values
    turn = np.abs(np.diff(masks, axis=1, prepend=0))
    net = masks * fwd_s + (1 - masks) * rfv - turn * cost / 1e4
    exc = net - rfv
    sh_null = exc.mean(axis=1) / exc.std(axis=1, ddof=1) * np.sqrt(252)
    sh_v2 = stats.sharpe(ex[V2])
    p_timing = float((sh_null >= sh_v2).mean())

    # 2 bis. D'où vient l'avantage ? Exposition et rendement selon la volatilité passée (21 j)
    close = ctx["audit"]["Close"]
    vol21 = np.log(close).diff().rolling(21).std().loc[rf.index].values * np.sqrt(252)
    terc = np.quantile(vol21, [1 / 3, 2 / 3])
    reg = np.digitize(vol21, terc)
    by_vol = {}
    for k, name in enumerate(["Calme", "Normal", "Agité"]):
        m = reg == k
        by_vol[name] = {"exposure_v2": float(pos[m].mean()),
                        "bh_sharpe": stats.sharpe(ex[BH][m]),
                        "bh_mean_ann": float(np.expm1(s["fwd"].values[m]).mean() * 252),
                        "bh_vol_ann": float(np.expm1(s["fwd"].values[m]).std(ddof=1) * np.sqrt(252))}

    # 3. PSR / DSR
    psr0 = stats.probabilistic_sharpe(ex[V2], 0.0)
    var_sr = float(s["garden_sharpes"].var(ddof=1))
    dsr = {str(N): stats.deflated_sharpe(ex[V2], N, var_sr) for N in (1, 10, 33, 100)}
    psr_vs_bh = stats.probabilistic_sharpe(ex[V2], stats.sharpe(ex[BH]))

    # ---- Figure 14 ----------------------------------------------------------
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 4.0))
    a1.hist(d, bins=60, color=style.BLUE, alpha=0.75, edgecolor=style.SURFACE)
    a1.axvline(0, color=style.INK, lw=1.2)
    a1.axvline(d_obs, color=style.ORANGE, lw=2, label=f"Observé {d_obs:+.2f}")
    a1.axvspan(ci[0], ci[1], color=style.NEUTRAL, zorder=0, label=f"IC 95 % [{ci[0]:+.2f} ; {ci[1]:+.2f}]")
    a1.set_title("Sharpe V2 − Sharpe Buy & Hold")
    a1.set_xlabel("Différence de Sharpe (bootstrap)")
    a1.legend(loc="upper left", fontsize=7.5)
    a2.hist(sh_null, bins=60, color=style.AQUA, alpha=0.75, edgecolor=style.SURFACE)
    a2.axvline(sh_v2, color=style.ORANGE, lw=2, label=f"V2 : {sh_v2:.2f} (p = {p_timing:.3f})")
    a2.set_title("Contre 3 000 timings aléatoires")
    a2.set_xlabel("Sharpe net, même exposition et persistance")
    a2.legend(loc="upper left", fontsize=7.5)
    Ns = np.array([1, 2, 5, 10, 20, 33, 50, 100, 200])
    a3.plot(Ns, [stats.deflated_sharpe(ex[V2], N, var_sr)[0] for N in Ns], "o-", color=style.BLUE, ms=4)
    a3.axhline(0.95, color=style.ORANGE, ls="--", lw=1.2, label="Seuil 95 %")
    a3.axvline(33, color=style.AXIS, lw=1)
    a3.text(36, 0.08, "33 essais\nde l'audit", fontsize=8, color=style.INK_2)
    a3.set_xscale("log")
    a3.set_ylim(0, 1.02)
    a3.set_xlabel("Nombre d'essais N")
    a3.set_title("Sharpe dégonflé (DSR) selon N")
    a3.legend(loc="lower left", fontsize=7.5)
    style.caption(fig, f"Bootstrap stationnaire apparié (blocs moyens 21 j, {B} tirages) ; graine {ctx['seed'] + 8}. "
                       f"Var(SR) entre combinaisons = {var_sr:.3f}. Script : research/chapitres/c8_inference.py")
    fig.tight_layout()
    f14 = style.save(fig, ctx["fig_dir"], "14_inference.png")

    return {"delta_sharpe_obs": d_obs, "delta_sharpe_ci95": ci.tolist(), "p_bootstrap_delta_gt0": p_boot,
            "random_timing": {"p01": p01, "p10": p10, "exposure": float(pos.mean()), "n_switches": int(np.abs(trans).sum()),
                              "null_median": float(np.median(sh_null)), "null_p95": float(np.percentile(sh_null, 95)),
                              "p_value": p_timing},
            "by_volatility": by_vol, "vol_terciles": terc.tolist(),
            "psr_sr_gt0": psr0, "psr_sr_gt_bh": psr_vs_bh, "var_sr_trials": var_sr,
            "dsr": {k: {"dsr": v[0], "sr0_ann": v[1]} for k, v in dsr.items()},
            "sharpe_v2": sh_v2, "sharpe_bh": stats.sharpe(ex[BH]),
            "metrics_check": backtest.metrics(s["strat"][V2], rf)["sharpe"],
            "figures": [f14]}
