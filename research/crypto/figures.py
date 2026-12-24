"""Figures 18 à 24 : le second programme, tracé depuis `chiffres.json`.

    python -m research.crypto.figures
"""

from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.crypto import detection, largeur
from research.lab import style

ICI = pathlib.Path(__file__).resolve().parent
SORTIE = ICI.parents[1] / "docs" / "figures"
C = json.loads((ICI / "chiffres.json").read_text(encoding="utf-8"))


def fr(x: float, n: int) -> str:
    return f"{x:+.{n}f}".replace("-", "−").replace(".", ",")


def _virgules(axe, n: int) -> None:
    axe.set_major_formatter(lambda v, _: f"{v:.{n}f}".replace("-", "−").replace(".", ","))


def fig_chevauchement() -> str:
    m = C["momentum_12_1"]
    fig, ax = plt.subplots(figsize=(8, 2.7))
    for y, (nom, se, coul) in enumerate((("Corrigée (HAC)", m["erreur_hac"], style.BLUE),
                                         ("Naïve", m["erreur_naive"], style.ORANGE))):
        ax.plot([m["ic"] - 1.96 * se, m["ic"] + 1.96 * se], [y, y], color=coul, lw=3)
        ax.plot(m["ic"], y, "o", color=coul, ms=9)
        ax.text(m["ic"], y + 0.2, f"t = {m['ic'] / se:.2f}".replace(".", ","), ha="center",
                fontsize=9, color=style.INK_2)
    ax.axvline(0, color=style.INK_2, lw=1)
    ax.set_yticks([0, 1], ["Corrigée (HAC)", "Naïve"])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xticks([-0.10, -0.05, 0, 0.05, 0.10])
    _virgules(ax.xaxis, 2)
    ax.set_xlabel("corrélation de rang, intervalle à 95 %")
    ax.set_title("Oublier que les fenêtres se chevauchent rend 3,6 fois trop sûr de soi")
    return style.save(fig, SORTIE, "18_chevauchement_hac.png")


def fig_plancher() -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    n = np.linspace(250, 5000, 300)
    for b, coul in ((1, style.ORANGE), (8.3, style.BLUE), (21.1, style.AQUA)):
        y = detection.z_total() / np.sqrt(n * b)
        ax.plot(n / 365, y, color=coul)
        nom = "1 pari" if b == 1 else f"{b:.1f} paris effectifs".replace(".", ",")
        decalage = {8.3: 0.002, 21.1: -0.002}.get(b, 0)
        ax.text(n[-1] / 365 + 0.1, y[-1] + decalage, nom, va="center", fontsize=8.5, color=style.INK_2)
    ax.axhline(0.029, color=style.INK_2, lw=1, ls="--")
    ax.text(5.6, 0.031, "ordre de grandeur observé : 0,029", fontsize=8.5, color=style.INK_2)
    ax.set_xlim(0.5, 17)
    ax.set_ylim(0, 0.16)
    _virgules(ax.yaxis, 2)
    ax.set_xlabel("années de données quotidiennes")
    ax.set_ylabel("plus petite corrélation détectable")
    ax.set_title("Un seul actif ne suffit pas : il faut des paris différents")
    return style.save(fig, SORTIE, "19_plancher_detection.png")


def fig_largeur() -> str:
    p = C["panneau"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.45})
    b = np.arange(1, 61)
    for rho, coul in ((0.0, style.AQUA), (0.1, style.BLUE), (0.3, style.VIOLET), (0.617, style.ORANGE)):
        y = [largeur.largeur_equicorrelee(k, rho) for k in b]
        ax[0].plot(b, y, color=coul, label=f"corrélation {rho:g}".replace(".", ","))
    ax[0].set_ylim(0, 25)
    ax[0].set_xlabel("nombre d'actifs")
    ax[0].set_ylabel("paris effectifs")
    ax[0].set_title("La largeur sature vite")
    ax[0].legend()
    noms = ["actifs utilisables", "signaux propres\n(calcul favorable)",
            "signaux propres\n(calcul prudent)", "même signal\npour tous"]
    vals = [p["utilisables"], p["largeur_specifique"], p["largeur_specifique_prudente"], p["largeur_commune"]]
    ax[1].barh(noms[::-1], vals[::-1], color=[style.ORANGE, style.BLUE, style.BLUE, style.MUTED], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax[1].text(v + 0.4, i, f"{v:g}".replace(".", ","), va="center", fontsize=9, color=style.INK_2)
    ax[1].set_xlim(0, 32)
    ax[1].set_title("28 cryptos : 1,6 pari sur le marché")
    ax[1].grid(axis="y", visible=False)
    return style.save(fig, SORTIE, "20_largeur_effective.png")


def fig_momentum() -> str:
    m = C["momentum_transversal"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"wspace": 0.28, "width_ratios": [1.6, 1]})
    ax[0].plot(pd.to_datetime(m["dates"]), m["ic_cumule"], color=style.BLUE)
    ax[0].axhline(0, color=style.INK_2, lw=1)
    ax[0].set_title("La prévision se trompe un peu plus qu'elle ne gagne")
    ax[0].set_ylabel("somme des IC quotidiens")
    ax[0].tick_params(axis="x", rotation=30)
    vals = [m["brut_pb"], -m["frais_pb"], m["net_pb"]]
    ax[1].bar(["brut", "frais", "net"], vals, color=[style.AQUA, style.RED, style.RED], width=0.55)
    for i, v in enumerate(vals):
        ax[1].text(i, v + (0.3 if v > 0 else -0.3), fr(v, 2), ha="center",
                   va="bottom" if v > 0 else "top", fontsize=9, color=style.INK_2)
    ax[1].axhline(0, color=style.INK_2, lw=1)
    ax[1].set_ylim(-11, 4)
    ax[1].set_ylabel("points de base par jour")
    ax[1].set_title("Les frais font le reste")
    ax[1].grid(axis="x", visible=False)
    return style.save(fig, SORTIE, "21_momentum_transversal.png")


def fig_carte() -> str:
    c = sorted(C["carte"].items(), key=lambda kv: -kv[1]["requis"])
    fig, ax = plt.subplots(figsize=(9, 3.9))
    seuils = [v["seuil"] for _, v in c]
    bruit = [v["requis"] - v["seuil"] for _, v in c]
    noms = [k for k, _ in c]
    ax.barh(noms, seuils, color=style.ORANGE, height=0.6, label="payer les frais", edgecolor=style.SURFACE)
    ax.barh(noms, bruit, left=seuils, color=style.BLUE, height=0.6, label="sortir du bruit", edgecolor=style.SURFACE)
    for i, (_, v) in enumerate(c):
        ax.text(v["requis"] + 0.0008, i, f"{v['requis']:.4f}".replace(".", ","), va="center", fontsize=9,
                color=style.INK_2, zorder=5, bbox={"fc": style.SURFACE, "ec": "none", "pad": 1})
    ax.axvline(0.029, color=style.INK_2, lw=1, ls="--")
    ax.text(0.0297, -0.75, "référence 0,029", fontsize=8.5, color=style.INK_2, va="center")
    ax.set_ylim(-1.05, len(c) - 0.5)
    ax.set_xlim(0, 0.08)
    _virgules(ax.xaxis, 2)
    ax.set_xlabel("corrélation quotidienne qu'il faudrait atteindre")
    ax.set_title("Quelles idées peut-on trancher ?")
    ax.legend(loc="upper right")
    ax.grid(axis="y", visible=False)
    return style.save(fig, SORTIE, "22_carte_decidabilite.png")


def fig_mondes() -> str:
    m = C["mondes"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (cle, titre) in zip(axes, (("faible_volatilite", "Faible volatilité, neutralisée au bêta"),
                                       ("illiquidite", "Illiquidité"))):
        for (nom, taux), coul, forme in zip(m[cle].items(), (style.BLUE, style.ORANGE, style.AQUA), "osD"):
            ax.plot(list(taux.values()), range(len(taux)), forme, color=coul, ms=6.5, label=nom,
                    markeredgecolor=style.SURFACE)
        ax.axvline(m["limite"], color=style.RED, lw=1.2, ls="--")
        ax.set_title(titre)
        ax.set_xlim(-0.005, 0.2)
        ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
        ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
        ax.set_xlabel("fausses découvertes (limite : 7 %)")
        ax.legend(loc="lower right")
    mondes = list(next(iter(m["illiquidite"].values())))
    axes[0].set_yticks(range(len(mondes)), mondes)
    axes[0].invert_yaxis()
    return style.save(fig, SORTIE, "23_mondes_synthetiques.png")


def fig_portage() -> str:
    p = C["portage"]["exces_par_an"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    vals = [100 * v for v in p.values()]
    ax.bar(list(p), vals, color=[style.AQUA if v > 0 else style.RED for v in vals], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.8 if v > 0 else -0.8), fr(v, 1) + " %", ha="center",
                va="bottom" if v > 0 else "top", fontsize=9, color=style.INK_2)
    ax.axhline(0, color=style.INK_2, lw=1)
    ax.set_ylim(-18, 34)
    ax.set_ylabel("excès annualisé (%)")
    ax.set_title("Le portage au-delà du coupon : deux bonnes années, puis deux mauvaises")
    ax.grid(axis="x", visible=False)
    return style.save(fig, SORTIE, "24_portage_exces.png")


def main() -> None:
    style.apply()
    for f in (fig_chevauchement, fig_plancher, fig_largeur, fig_momentum, fig_carte, fig_mondes, fig_portage):
        print(f())


if __name__ == "__main__":
    main()
