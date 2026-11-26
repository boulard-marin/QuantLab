"""Chapitre 3 — La mémoire du marché : autocorrélations, Ljung-Box, ratio de variance."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from research.lab import stats, style


def run(ctx) -> dict:
    df = ctx["audit"]
    r = np.log(df["Close"]).diff().dropna()
    x = r.values
    n = len(x)
    lags = 100
    acf_r = stats.acf(x, lags)
    acf_abs = stats.acf(np.abs(x), lags)
    band = 1.96 / np.sqrt(n)
    lb_r = stats.ljung_box(x, 10)
    lb_r2 = stats.ljung_box(x ** 2, 10)

    # --- Figure 5 : ACF de r et de |r| + volatilité réalisée ----------------
    fig = plt.figure(figsize=(10.5, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1], sharey=a1)
    a3 = fig.add_subplot(gs[1, :])
    k = np.arange(1, lags + 1)
    for ax, vals, col, title in [(a1, acf_r, style.BLUE, "ACF des rendements r"),
                                 (a2, acf_abs, style.ORANGE, "ACF des rendements absolus |r|")]:
        ax.vlines(k, 0, vals, color=col, lw=1.4)
        ax.axhspan(-band, band, color=style.NEUTRAL, zorder=0)
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Décalage k (jours)")
    a1.set_ylabel("ρ̂(k)")
    a1.text(30, 0.25, f"Ljung-Box(10) : Q = {lb_r[0]:.0f}\nmais |ρ̂(1)| = {abs(acf_r[0]):.3f}",
            fontsize=8, color=style.INK_2)
    a2.text(30, 0.25, f"Ljung-Box(10) sur r² : Q = {lb_r2[0]:,.0f}".replace(",", " "),
            fontsize=8, color=style.INK_2)
    vol21 = r.rolling(21).std() * np.sqrt(252) * 100
    a3.plot(vol21.index, vol21, color=style.BLUE, lw=0.9)
    a3.set_title("Volatilité réalisée 21 jours (annualisée) : des grappes, pas un bruit constant")
    a3.set_ylabel("%")
    style.caption(fig, f"Bande grise : ±1,96/√n = ±{band:.3f} (bruit blanc). n = {n}. "
                       "Script : research/chapitres/c3_memoire.py")
    fig.tight_layout()
    f5 = style.save(fig, ctx["fig_dir"], "05_memoire_volatilite.png")

    # --- Figure 6 : ratio de variance de Lo-MacKinlay ------------------------
    qs = np.array([2, 3, 5, 10, 15, 21, 42, 63, 126, 252])
    vr = np.array([stats.variance_ratio(x, q) for q in qs])
    split = {}
    for name, sl in [("2000–2009", slice("2000", "2009")), ("2010–2019", slice("2010", "2019")),
                     ("2020–2026", slice("2020", "2026"))]:
        xs = r.loc[sl].values
        split[name] = [stats.variance_ratio(xs, q)[0] for q in qs]
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    b1.axhline(1, color=style.AXIS, lw=1)
    b1.plot(qs, vr[:, 0], "o-", color=style.BLUE, ms=5, label="2000–2026")
    for (name, v), col in zip(split.items(), [style.ORANGE, style.AQUA, style.YELLOW]):
        b1.plot(qs, v, "o-", ms=3.5, lw=1.1, color=col, label=name)
    b1.set_xscale("log")
    b1.set_xticks(qs, [str(q) for q in qs])
    b1.set_xlabel("Horizon q (jours)")
    b1.set_ylabel("VR(q)")
    b1.set_title("Ratio de variance : 1 = marche aléatoire")
    b1.legend(fontsize=7.5)
    b2.axhspan(-1.96, 1.96, color=style.NEUTRAL, zorder=0, label="|z*| < 1,96")
    b2.bar(np.arange(len(qs)), vr[:, 1], color=style.BLUE, width=0.6)
    b2.set_xticks(np.arange(len(qs)), [str(q) for q in qs])
    b2.set_xlabel("Horizon q (jours)")
    b2.set_ylabel("z* robuste (Lo-MacKinlay)")
    b2.set_title("Significativité robuste à l'hétéroscédasticité")
    b2.legend(loc="lower right", fontsize=7.5)
    style.caption(fig, "Statistique z* de Lo & MacKinlay (1988), robuste aux grappes de volatilité. "
                       "Script : research/chapitres/c3_memoire.py")
    f6 = style.save(fig, ctx["fig_dir"], "06_ratio_variance.png")

    return {"acf_r_lag1": float(acf_r[0]), "acf_abs_lag1": float(acf_abs[0]),
            "acf_abs_lag100": float(acf_abs[-1]), "band": float(band),
            "n_acf_r_outside_band": int((np.abs(acf_r) > band).sum()),
            "n_acf_abs_outside_band": int((np.abs(acf_abs) > band).sum()),
            "ljung_box_r": {"Q": lb_r[0], "p": lb_r[1]},
            "ljung_box_r2": {"Q": lb_r2[0], "p": lb_r2[1]},
            "variance_ratio": {int(q): {"vr": float(v), "z": float(z)} for q, (v, z) in zip(qs, vr)},
            "variance_ratio_subperiods": {k: dict(zip(map(int, qs), map(float, v))) for k, v in split.items()},
            "figures": [f5, f6]}
