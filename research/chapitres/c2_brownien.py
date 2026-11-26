"""Chapitre 2 — Le modèle de référence : du pile-ou-face au mouvement brownien géométrique.

Rao & Jelvis, annexe C : C.1 (marche aléatoire, variation quadratique),
C.2 (brownien comme marche renormalisée), C.6 (lemme d'Itô), C.7 (GBM).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from research.lab import sim, stats, style


def run(ctx) -> dict:
    rng = np.random.default_rng(ctx["seed"])
    df = ctx["audit"]
    r = np.log(df["Close"]).diff().dropna()
    n_days = len(r)
    dt = 1 / 252
    sigma = float(r.std(ddof=1) * np.sqrt(252))
    m_log = float(r.mean() * 252)            # dérive de log S : μ − σ²/2
    mu = m_log + 0.5 * sigma ** 2            # dérive arithmétique μ (Itô)

    # --- Figure 3 : marche aléatoire → brownien ; variation quadratique ------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for n, col in zip([4, 32, 4096], [style.YELLOW, style.ORANGE, style.BLUE]):
        t, z = sim.scaled_random_walk(n, 1.0, np.random.default_rng(ctx["seed"] + n))
        a1.step(t, z, where="post", color=col, lw=1.2 if n < 4096 else 0.9, label=f"n = {n}")
    a1.set_title("Marche ±1 renormalisée : z⁽ⁿ⁾ = Z(nt)/√n")
    a1.set_xlabel("Temps t")
    a1.legend(loc="lower left")
    # variation quadratique : déterministe pour la marche, aléatoire pour le marché
    t_years = np.arange(1, n_days + 1) / 252
    qv_real = np.cumsum(r.values ** 2)
    a2.plot(r.index, qv_real, color=style.BLUE, lw=1.6, label="^NDX : Σ r²  (observée)")
    a2.plot(r.index, sigma ** 2 * t_years, color=style.ORANGE, lw=1.4, ls="--",
            label="GBM : σ²·t  (droite d'Itô, (dz)² = dt)")
    a2.set_title("Variation quadratique : Σr² vs σ²t")
    a2.set_ylabel("Variance cumulée")
    a2.legend(loc="upper left")
    style.caption(fig, f"Gauche : simulations, graine {ctx['seed']}. Droite : σ = {sigma:.1%} annualisée "
                       "estimée sur 2000–2026. Script : research/chapitres/c2_brownien.py")
    f3 = style.save(fig, ctx["fig_dir"], "03_marche_aleatoire_brownien.png")

    # --- Vérification Monte-Carlo des moments du GBM (annexe C.7) ----------
    T, n_mc = 1.0, 200_000
    logS = sim.gbm_log_paths(mu, sigma, 252, n_mc, dt, rng).sum(axis=1)
    ST = np.exp(logS)
    mc = {
        "E_ST_theory": float(np.exp(mu * T)), "E_ST_mc": float(ST.mean()),
        "Var_ST_theory": float(np.exp(2 * mu * T) * (np.exp(sigma ** 2 * T) - 1)),
        "Var_ST_mc": float(ST.var()),
        "median_ST_theory": float(np.exp((mu - sigma ** 2 / 2) * T)),
        "median_ST_mc": float(np.median(ST)),
        "n_paths": n_mc,
    }

    # --- Trois mondes simulés vs la réalité ---------------------------------
    n_sims = 2000
    real_mdd = stats.max_drawdown(r.values)
    roll = np.convolve(r.values, np.ones(252), "valid")
    real_worst_year = float(np.expm1(roll.min()))

    def worlds():
        g = sim.gbm_log_paths(mu, sigma, n_days, n_sims, dt, rng)
        iid = r.values[rng.integers(n_days, size=(n_sims, n_days))]
        blk = np.stack([r.values[stats.stationary_bootstrap_indices(n_days, 63, rng)]
                        for _ in range(n_sims)])
        return {"GBM (normal, σ constant)": g, "Bootstrap i.i.d.": iid,
                "Bootstrap par blocs (63 j)": blk}

    W = worlds()
    summary = {}
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    # Éventail GBM vs trajectoire réelle
    g = W["GBM (normal, σ constant)"]
    paths = df["Close"].iloc[0] * np.exp(np.cumsum(g, axis=1))
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    idx = r.index
    b1.fill_between(idx, q[0], q[4], color=style.BLUE_LIGHT, alpha=0.6, lw=0, label="GBM 5–95 %")
    b1.fill_between(idx, q[1], q[3], color=style.BLUE, alpha=0.30, lw=0, label="GBM 25–75 %")
    b1.plot(idx, q[2], color=style.BLUE, lw=1.0, ls="--", label="GBM médiane = S₀·exp((μ−σ²/2)t)")
    b1.plot(idx, df["Close"].iloc[1:], color=style.INK, lw=1.2, label="^NDX réel")
    b1.set_yscale("log")
    b1.set_title("Éventail GBM calibré vs ^NDX réel")
    b1.legend(loc="upper left", fontsize=7.5)
    pct_real = float((paths[:, -1] < df["Close"].iloc[-1]).mean())
    real_path = df["Close"].iloc[1:].values
    frac_below_p05 = float((real_path < q[0]).mean())
    min_pct = float(np.min((paths < real_path[None, :]).mean(axis=0)))
    # Distribution des drawdowns max
    for (name, X), col in zip(W.items(), [style.ORANGE, style.AQUA, style.BLUE]):
        mdd = np.array([stats.max_drawdown(x) for x in X])
        worst_year = np.expm1(np.array([np.convolve(x, np.ones(252), "valid").min() for x in X]))
        summary[name] = {"mdd_median": float(np.median(mdd)),
                         "mdd_p05": float(np.percentile(mdd, 5)),
                         "p_mdd_le_real": float((mdd <= real_mdd).mean()),
                         "worst_year_median": float(np.median(worst_year)),
                         "p_worst_year_le_real": float((worst_year <= real_worst_year).mean())}
        b2.hist(mdd * 100, bins=30, histtype="step", lw=1.8, color=col, density=True, label=name)
    b2.axvline(real_mdd * 100, color=style.INK, lw=1.4)
    b2.text(real_mdd * 100 - 1, b2.get_ylim()[1] * 0.55, f"réel\n{real_mdd:.0%}", fontsize=8, ha="right")
    b2.set_title("Pire drawdown sur 26 ans : 3 mondes simulés")
    b2.set_xlabel("Drawdown maximal (%)")
    b2.set_ylabel("Densité")
    b2.legend(loc="upper right", fontsize=7.5)
    style.caption(fig, f"{n_sims} trajectoires par monde, graine {ctx['seed']}, μ = {mu:.1%}, σ = {sigma:.1%}. "
                       "Script : research/chapitres/c2_brownien.py")
    f4 = style.save(fig, ctx["fig_dir"], "04_trois_mondes.png")

    return {"mu_arith": mu, "mu_log": m_log, "sigma": sigma, "vol_drag": 0.5 * sigma ** 2,
            "gbm_moments_check": mc, "worlds": summary, "real_mdd": real_mdd,
            "real_worst_year": real_worst_year, "gbm_percentile_of_final_price": pct_real, "frac_days_below_gbm_p05": frac_below_p05,
            "min_gbm_percentile_of_real_path": min_pct,
            "n_sims": n_sims, "figures": [f3, f4]}
