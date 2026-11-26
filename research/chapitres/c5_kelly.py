"""Chapitre 5 — Dimensionner : martingale, barrières SL/TP, Kelly et Merton.

* Théorème d'arrêt (martingale, annexe C.1) : sans dérive, P(TP=+2a avant SL=−a) = 1/3.
* Kelly (1956) : maximiser E[log W] ; c'est l'utilité CRRA avec γ = 1
  (Rao & Jelvis §7.7–7.8), d'où π* = (μ − r)/σ² (problème de Merton, §8.2).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.lab import sim, stats, style


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def barrier_outcomes(df: pd.DataFrame, k_sl: float = 1.0, k_tp: float = 2.0,
                     max_days: int = 126) -> pd.DataFrame:
    """Pour chaque clôture t : entrée long, SL = C − k_sl·ATR, TP = C + k_tp·ATR.

    Barrières surveillées sur les plus-hauts/plus-bas quotidiens suivants. Si les
    deux sont touchées le même jour, on compte une perte (convention prudente).
    """
    atr = wilder_atr(df).values
    c, h, lo = df["Close"].values, df["High"].values, df["Low"].values
    rows = []
    for t in range(20, len(df) - 1):
        sl, tp = c[t] - k_sl * atr[t], c[t] + k_tp * atr[t]
        res, both = None, False
        for s in range(t + 1, min(t + 1 + max_days, len(df))):
            hit_sl, hit_tp = lo[s] <= sl, h[s] >= tp
            if hit_sl or hit_tp:
                both = hit_sl and hit_tp
                res, days = (0 if hit_sl else 1), s - t
                break
        if res is not None:
            rows.append((df.index[t], res, days, both, atr[t] / c[t]))
    return pd.DataFrame(rows, columns=["date", "win", "days", "same_day", "atr_rel"]).set_index("date")


def run(ctx) -> dict:
    df = ctx["audit"]
    rf_all = ctx["rf_audit"]
    rng = np.random.default_rng(ctx["seed"] + 5)
    r = np.log(df["Close"]).diff().dropna()

    # --- Barrières : empirique vs théorème d'arrêt ---------------------------
    bo = barrier_outcomes(df)
    p_emp = float(bo["win"].mean())
    n_tr = len(bo)
    se = float(np.sqrt(p_emp * (1 - p_emp) / n_tr))
    nu, s2 = float(r.mean()), float(r.var(ddof=1))
    a_med = float(bo["atr_rel"].median())
    p_drift = sim.barrier_hit_probability(np.log1p(2 * a_med), -np.log1p(-a_med), nu, s2)
    # tirages simulés (bruit d'échantillonnage si les entrées étaient indépendantes)
    yearly = bo["win"].groupby(bo.index.year).mean()

    b = 2.0
    f = np.linspace(0, 0.6, 400)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    a1.plot(yearly.index, yearly.values, "o-", color=style.BLUE, ms=4, lw=1.2, label="P(TP avant SL), par année")
    a1.axhline(1 / 3, color=style.ORANGE, lw=1.6, ls="--", label="Martingale : 1/3 (arrêt optionnel)")
    a1.axhline(p_emp, color=style.BLUE, lw=1.0, ls=":", label=f"Moyenne 2000–2026 : {p_emp:.3f}")
    a1.set_ylim(0, 0.8)
    a1.set_title("P(TP +2 ATR avant SL −1 ATR)")
    a1.legend(loc="upper left", fontsize=7.5)
    for p, col, lab in [(1 / 3, style.ORANGE, "p = 1/3 (aucun avantage)"),
                        (p_emp, style.BLUE, f"p = {p_emp:.3f} (^NDX observé)"),
                        (0.45, style.AQUA, "p = 0,45 (avantage hypothétique)")]:
        g = sim.kelly_growth_discrete(f, p, b)
        a2.plot(f, g * 100, color=col, lw=1.6, label=lab)
        fs = sim.kelly_fraction_discrete(p, b)
        if fs > 0:
            a2.plot(fs, sim.kelly_growth_discrete(np.array([fs]), p, b)[0] * 100, "o", color=col, ms=6)
    a2.axhline(0, color=style.AXIS, lw=0.8)
    a2.set_ylim(-8, 4)
    a2.set_xlabel("Fraction f du capital risquée par trade")
    a2.set_ylabel("Croissance log par trade g(f) (%)")
    a2.set_title("Kelly : g(f) = p ln(1+bf) + (1−p) ln(1−f)")
    a2.legend(loc="lower left", fontsize=7.5)
    style.caption(fig, f"{n_tr} entrées (une par clôture, trajectoires qui se chevauchent : erreur-type naïve "
                       f"{se:.3f}, sous-estimée). Égalités même jour comptées perdantes : {int(bo['same_day'].sum())}. "
                       "Script : research/chapitres/c5_kelly.py")
    f16 = style.save(fig, ctx["fig_dir"], "16_martingale_kelly_discret.png")

    # --- Merton / Kelly continu ---------------------------------------------
    simple = np.expm1(r)
    rf = rf_all.loc[r.index]
    mu = float(simple.mean() * 252)
    sig = float(simple.std(ddof=1) * np.sqrt(252))
    rbar = float(rf.mean() * 252)
    pi_star = sim.merton_fraction(mu, rbar, sig)
    years = len(r) / 252
    se_mu = sig / np.sqrt(years)
    pi_lo = sim.merton_fraction(mu - 1.96 * se_mu, rbar, sig)
    pi_hi = sim.merton_fraction(mu + 1.96 * se_mu, rbar, sig)
    grid = np.linspace(0, 4, 81)

    def realized_growth(x_simple, x_rf):
        lev = 1 + grid[:, None] * x_simple[None, :] + (1 - grid[:, None]) * x_rf[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            g = np.where(lev > 0, np.log(np.clip(lev, 1e-300, None)), -np.inf)
        return g.mean(axis=1) * 252

    g_hist = realized_growth(simple.values, rf.values)
    boot = []
    for _ in range(500):
        ix = stats.stationary_bootstrap_indices(len(r), 63, rng)
        boot.append(realized_growth(simple.values[ix], rf.values[ix]))
    boot = np.array(boot)
    q05, q50, q95 = np.percentile(boot, [5, 50, 95], axis=0)
    pi_emp = float(grid[np.argmax(g_hist)])

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.fill_between(grid, q05 * 100, q95 * 100, color=style.BLUE_LIGHT, alpha=0.6, lw=0,
                    label="Bootstrap par blocs 5–95 %")
    ax.plot(grid, sim.merton_growth(grid, mu, rbar, sig) * 100, color=style.ORANGE, lw=1.8, ls="--",
            label="Théorie : r + π(μ−r) − π²σ²/2")
    ax.plot(grid, g_hist * 100, color=style.BLUE, lw=1.8, label="Historique ^NDX, levier π rebalancé chaque jour")
    ax.axvspan(max(pi_lo, 0), pi_hi, color=style.NEUTRAL, zorder=0, label="IC 95 % de π* (incertitude sur μ)")
    ax.axvline(pi_star, color=style.ORANGE, lw=1)
    ax.axhline(rbar * 100, color=style.AXIS, lw=0.8)
    ax.text(pi_star + 0.04, ax.get_ylim()[0] + 1, f"π* = (μ−r)/σ² = {pi_star:.2f}", fontsize=8, color=style.INK_2)
    ax.set_xlabel("Fraction π investie dans ^NDX (π > 1 = levier)")
    ax.set_ylabel("Croissance annuelle de log W (%)")
    ax.set_title("Merton / Kelly continu : la parabole de croissance et son incertitude")
    ax.legend(loc="lower left", fontsize=7.5)
    style.caption(fig, f"μ = {mu:.1%}, σ = {sig:.1%}, r moyen (^IRX) = {rbar:.2%}, 2000–2026. "
                       f"Erreur-type de μ : σ/√T = {se_mu:.1%}/an. 500 rééchantillonnages, graine {ctx['seed'] + 5}. "
                       "Script : research/chapitres/c5_kelly.py")
    f17 = style.save(fig, ctx["fig_dir"], "17_merton_kelly_continu.png")

    return {"barrier": {"n_entries": int(n_tr), "p_win": p_emp, "naive_se": se,
                        "same_day_both": int(bo["same_day"].sum()),
                        "median_days": float(bo["days"].median()),
                        "median_atr_rel": a_med, "p_theory_driftless": 1 / 3,
                        "p_theory_with_drift": p_drift,
                        "kelly_f_star_at_p_emp": sim.kelly_fraction_discrete(p_emp, b)},
            "merton": {"mu": mu, "sigma": sig, "r": rbar, "pi_star": pi_star,
                       "pi_star_ci": [pi_lo, pi_hi], "se_mu": se_mu,
                       "pi_hist_argmax": pi_emp,
                       "growth_at_pi1_hist": float(g_hist[np.argmin(np.abs(grid - 1))]),
                       "growth_at_pi_hist_max": float(g_hist.max()),
                       "p_growth_lt_r_at_2pistar": float((boot[:, np.argmin(np.abs(grid - min(2 * pi_star, 4)))] < rbar).mean())},
            "figures": [f16, f17]}
