"""Chapitre 1 — Observer : prix, drawdowns, distribution des log-rendements."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sst

from research.lab import stats, style


def run(ctx) -> dict:
    df = ctx["audit"]
    r = np.log(df["Close"]).diff().dropna()
    desc = stats.describe_returns(r.values)
    dd = stats.drawdown_series(r)
    trough = dd.idxmin()
    peak = df["Close"].loc[:trough].idxmax()
    recovered = df["Close"].loc[trough:][df["Close"].loc[trough:] >= df["Close"].loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None

    # --- Figure 1 : prix (échelle log) et sous-l'eau -----------------------
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    a1.semilogy(df.index, df["Close"], color=style.BLUE, lw=1.3)
    a1.set_title("^NDX 2000–2026 : 26 ans de prix (échelle logarithmique)")
    a1.set_ylabel("Points (log)")
    a1.annotate(f"Pic {peak:%Y-%m}", (peak, df['Close'].loc[peak]), xytext=(10, 4),
                textcoords="offset points", fontsize=8, color=style.INK_2)
    a2.fill_between(dd.index, dd * 100, 0, color=style.ORANGE, alpha=0.35, lw=0)
    a2.plot(dd.index, dd * 100, color=style.ORANGE, lw=0.9)
    a2.set_ylabel("Drawdown (%)")
    a2.set_title("Sous l'eau : distance au plus haut historique", fontsize=10)
    a2.annotate(f"{dd.min():.1%} ({trough:%Y-%m})", (trough, dd.min() * 100),
                xytext=(14, -2), textcoords="offset points", fontsize=8, color=style.INK_2,
                bbox=dict(boxstyle="square,pad=0.15", fc=style.SURFACE, ec="none"))
    style.caption(fig, "Données : Yahoo Finance ^NDX, instantané d'audit (SHA-256 004688bb…). "
                       "Script : research/chapitres/c1_observer.py")
    f1 = style.save(fig, ctx["fig_dir"], "01_prix_drawdown.png")

    # --- Figure 2 : histogramme vs normale + QQ-plot ------------------------
    z = (r - r.mean()) / r.std(ddof=1)
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(10, 4.2))
    bins = np.linspace(-8, 8, 161)
    b1.hist(z, bins=bins, density=True, color=style.BLUE, alpha=0.55, label="^NDX (z-score)")
    xs = np.linspace(-8, 8, 400)
    b1.plot(xs, sst.norm.pdf(xs), color=style.ORANGE, lw=1.8, label="Loi normale N(0,1)")
    b1.set_yscale("log")
    b1.set_ylim(1e-5, 1)
    b1.set_xlabel("Rendement standardisé z")
    b1.set_ylabel("Densité (log)")
    b1.set_title("Queues épaisses vs loi normale")
    b1.legend(loc="upper right")
    b1.text(-7.6, 2e-4, f"|z| > 4 : {desc['n_abs_z_gt4']} jours observés\n"
                        f"attendus sous N(0,1) : {desc['expected_abs_z_gt4_normal']:.2f}",
            fontsize=8, color=style.INK_2)
    osm, osr = sst.probplot(z, dist="norm", fit=False)
    b2.plot(osm, osr, ".", ms=3, color=style.BLUE, alpha=0.6)
    lim = [-5, 5]
    b2.plot(lim, lim, color=style.ORANGE, lw=1.4, label="Normalité parfaite")
    b2.set_xlabel("Quantiles théoriques N(0,1)")
    b2.set_ylabel("Quantiles observés")
    b2.set_title("QQ-plot : la signature en S")
    b2.legend(loc="upper left")
    style.caption(fig, f"n = {desc['n']} log-rendements quotidiens. Asymétrie {desc['skew']:.2f}, "
                       f"kurtosis en excès {desc['excess_kurtosis']:.1f}, "
                       f"Jarque-Bera = {desc['jarque_bera']:,.0f} (p = {desc['jarque_bera_p']:.1e}). "
                       "Script : research/chapitres/c1_observer.py")
    f2 = style.save(fig, ctx["fig_dir"], "02_distribution.png")

    return {"describe": desc, "max_dd": float(dd.min()), "max_dd_peak": str(peak.date()),
            "max_dd_trough": str(trough.date()),
            "max_dd_recovery": str(recovery.date()) if recovery is not None else None,
            "figures": [f1, f2]}
