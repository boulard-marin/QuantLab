"""Chapitre 4 — Arbres de probabilités et chaînes de Markov.

Rao & Jelvis, §3.2 (propriété de Markov à partir d'exemples de prix),
déf. 3.3.1 (propriété de Markov), déf. 3.7.1 (distribution stationnaire,
vecteur propre de Pᵀ pour la valeur propre 1).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from research.lab import stats, style


def _node(ax, x, y, text, color):
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=style.INK,
            bbox=dict(boxstyle="round,pad=0.45", fc=style.SURFACE, ec=color, lw=1.6))


def _edge(ax, x0, y0, x1, y1, label, color):
    ax.plot([x0, x1], [y0, y1], color=color, lw=1.6, zorder=0)
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (0.035 if y1 > y0 else -0.035), label,
            ha="center", va="center", fontsize=8.5, color=style.INK_2,
            bbox=dict(boxstyle="square,pad=0.1", fc=style.SURFACE, ec="none"))


def run(ctx) -> dict:
    df = ctx["audit"]
    r = np.log(df["Close"]).diff().dropna()
    up = (r.values > 0).astype(int)                       # 1 = hausse, 0 = baisse
    counts, P = stats.transition_matrix(up, 2)
    chi2, p_chi2, _ = stats.independence_chi2(counts)
    p_u = float(up.mean())
    p_uu, p_ud = float(P[1, 1]), float(P[0, 1])            # P(H|H), P(H|B)
    joint = counts / counts.sum()
    # trois jours : P(H | H,H) et P(H | B,B)
    s3 = up[:-2] * 4 + up[1:-1] * 2 + up[2:]
    p_u_uu = float(((s3 == 7).sum()) / ((s3 >= 6).sum()))
    p_u_dd = float(((s3 == 1).sum()) / ((s3 <= 1).sum()))

    # --- Figure 7 : arbre de probabilités à deux étapes ---------------------
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _node(ax, 0.06, 0.5, "Jour t", style.AXIS)
    _node(ax, 0.38, 0.78, f"Hausse\n{p_u:.3f}", style.AQUA)
    _node(ax, 0.38, 0.22, f"Baisse\n{1 - p_u:.3f}", style.ORANGE)
    _edge(ax, 0.10, 0.52, 0.33, 0.76, f"P(H) = {p_u:.3f}", style.AQUA)
    _edge(ax, 0.10, 0.48, 0.33, 0.24, f"P(B) = {1 - p_u:.3f}", style.ORANGE)
    leaves = [(0.90, 0.93, 1, 1, "H→H"), (0.90, 0.63, 1, 0, "H→B"),
              (0.90, 0.37, 0, 1, "B→H"), (0.90, 0.07, 0, 0, "B→B")]
    for (x, y, i, j, lab) in leaves:
        pij = P[i, j]
        ind = (p_u if i else 1 - p_u) * (p_u if j else 1 - p_u)
        col = style.AQUA if j else style.ORANGE
        y0 = 0.78 if i else 0.22
        _edge(ax, 0.43, y0, 0.80, y, f"P({'H' if j else 'B'}|{'H' if i else 'B'}) = {pij:.3f}", col)
        _node(ax, x, y, f"{lab}  {joint[i, j]:.3f}\nsi indépendant : {ind:.3f}", col)
    ax.set_title("Arbre de probabilités empirique des journées ^NDX (2000–2026)")
    style.caption(fig, f"n = {len(up)} jours. Test χ² d'indépendance (jour t vs t+1) : χ² = {chi2:.2f}, "
                       f"p = {p_chi2:.3f}. P(H | H,H) = {p_u_uu:.3f}, P(H | B,B) = {p_u_dd:.3f}. "
                       "Script : research/chapitres/c4_markov.py")
    f7 = style.save(fig, ctx["fig_dir"], "07_arbre_probabilites.png")

    # --- Figure 8 : chaîne de Markov des régimes de volatilité --------------
    block = 21
    nb = len(r) // block
    blocks = r.values[: nb * block].reshape(nb, block)
    rv = blocks.std(axis=1, ddof=1) * np.sqrt(252)
    ret_next = blocks.sum(axis=1)
    cuts = np.quantile(rv, [1 / 3, 2 / 3])
    state = np.digitize(rv, cuts)                          # 0 calme, 1 normal, 2 agité
    cnt3, P3 = stats.transition_matrix(state, 3)
    chi2_3, p3, _ = stats.independence_chi2(cnt3)
    pi = stats.stationary_distribution(P3)
    durations = 1 / (1 - np.diag(P3))
    # rendement et volatilité du bloc SUIVANT conditionnellement à l'état courant
    cond = {}
    for s in range(3):
        m = state[:-1] == s
        nxt = ret_next[1:][m]
        cond[s] = {"n": int(m.sum()), "next_ret_mean": float(nxt.mean()),
                   "next_ret_se": float(nxt.std(ddof=1) / np.sqrt(m.sum())),
                   "next_vol_mean": float(rv[1:][m].mean())}
    names = ["Calme", "Normal", "Agité"]
    fig, (c1, c2, c3) = plt.subplots(1, 3, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    im = c1.imshow(P3, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            c1.text(j, i, f"{P3[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if P3[i, j] > 0.55 else style.INK)
    c1.set_xticks(range(3), names)
    c1.set_yticks(range(3), names)
    c1.set_xlabel("Régime du mois suivant")
    c1.set_ylabel("Régime du mois courant")
    c1.set_title("Matrice de transition P")
    c1.grid(False)
    x = np.arange(3)
    c2.bar(x, [cond[s]["next_vol_mean"] * 100 for s in range(3)], color=style.BLUE, width=0.55)
    c2.set_xticks(x, names)
    c2.set_title("Volatilité du mois suivant (%)")
    c3.bar(x, [cond[s]["next_ret_mean"] * 100 for s in range(3)], color=style.ORANGE, width=0.55,
           yerr=[1.96 * cond[s]["next_ret_se"] * 100 for s in range(3)], capsize=4,
           error_kw={"ecolor": style.INK_2, "lw": 1})
    c3.axhline(0, color=style.AXIS, lw=0.8)
    c3.set_xticks(x, names)
    c3.set_title("Rendement du mois suivant (%, IC 95 %)")
    style.caption(fig, f"{nb} blocs disjoints de {block} jours ; régimes = terciles de la volatilité réalisée "
                       f"(seuils {cuts[0]:.1%} / {cuts[1]:.1%}, calculés sur tout l'échantillon : descriptif). "
                       f"χ² = {chi2_3:.0f}, p = {p3:.1e}. Script : research/chapitres/c4_markov.py")
    fig.tight_layout()
    f8 = style.save(fig, ctx["fig_dir"], "08_regimes_markov.png")

    return {"p_up": p_u, "p_up_given_up": p_uu, "p_up_given_down": p_ud,
            "p_up_given_upup": p_u_uu, "p_up_given_downdown": p_u_dd,
            "chi2_sign": chi2, "chi2_sign_p": p_chi2, "n_days": int(len(up)),
            "regimes": {"block_days": block, "n_blocks": int(nb), "cuts": cuts.tolist(),
                        "P": P3.tolist(), "chi2": chi2_3, "chi2_p": p3,
                        "stationary": pi.tolist(), "expected_duration_blocks": durations.tolist(),
                        "conditional_next": {names[s]: cond[s] for s in range(3)}},
            "figures": [f7, f8]}
