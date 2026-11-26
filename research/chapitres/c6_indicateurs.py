"""Chapitre 6 — Les 18 indicateurs portent-ils de l'information sur le rendement de demain ?

Mesure : coefficient d'information (IC) de Spearman entre chaque indicateur au
jour t et le log-rendement t → t+1, sur la période de conception (avant le
hold-out) puis sur le hold-out, avec seuils naïf et de Bonferroni (18 tests).
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sst

from research.lab import data, stats, style

sys.path.insert(0, str(data.ROOT / "src"))
from features.feature_engineering import FEATURES_V2_ALL, build_feature_set  # noqa: E402

TUNE_FRACTION = 0.75


def run(ctx) -> dict:
    df = build_feature_set(ctx["audit"], is_training=True)
    boundary = int(len(df) * TUNE_FRACTION)
    parts = {"Conception (avant hold-out)": df.iloc[:boundary], "Hold-out": df.iloc[boundary:]}
    res = {}
    for name, d in parts.items():
        res[name] = {f: stats.spearman_ic(d[f].values, d["Target_Return_1d"].values) for f in FEATURES_V2_ALL}
    n_c, n_h = boundary, len(df) - boundary
    m = len(FEATURES_V2_ALL)
    thr = {k: {"naive": 1.96 / np.sqrt(n), "bonferroni": sst.norm.ppf(1 - 0.025 / m) / np.sqrt(n)}
           for k, n in [("Conception (avant hold-out)", n_c), ("Hold-out", n_h)]}
    order = sorted(FEATURES_V2_ALL, key=lambda f: res["Conception (avant hold-out)"][f])
    sign_flips = [f for f in FEATURES_V2_ALL
                  if np.sign(res["Conception (avant hold-out)"][f]) != np.sign(res["Hold-out"][f])]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y = np.arange(m)
    h = 0.38
    ax.barh(y + h / 2, [res["Conception (avant hold-out)"][f] for f in order], height=h,
            color=style.BLUE, label=f"Conception 2000→{df.index[boundary - 1]:%Y-%m} (n = {n_c})")
    ax.barh(y - h / 2, [res["Hold-out"][f] for f in order], height=h,
            color=style.ORANGE, label=f"Hold-out {df.index[boundary]:%Y-%m}→2026-07 (n = {n_h})")
    for k, ls in [("Conception (avant hold-out)", "-"), ("Hold-out", "--")]:
        for s in (-1, 1):
            ax.axvline(s * thr[k]["bonferroni"], color=style.INK_2, lw=0.9, ls=ls)
    ax.axvline(0, color=style.AXIS, lw=0.8)
    ax.set_yticks(y, order)
    ax.set_xlabel("IC de Spearman (indicateur au jour t, rendement t→t+1)")
    ax.set_title("Coefficient d'information des 18 indicateurs, avant et pendant le hold-out")
    ax.legend(loc="lower right")
    style.caption(fig, f"Traits verticaux : seuils de Bonferroni pour {m} tests (plein = conception ±{thr['Conception (avant hold-out)']['bonferroni']:.3f}, "
                       f"tirets = hold-out ±{thr['Hold-out']['bonferroni']:.3f}). Script : research/chapitres/c6_indicateurs.py")
    f9 = style.save(fig, ctx["fig_dir"], "09_information_indicateurs.png")

    sig = {k: [f for f in FEATURES_V2_ALL if abs(res[k][f]) > thr[k]["bonferroni"]] for k in res}
    return {"ic": res, "thresholds": thr, "significant_bonferroni": sig, "sign_flips": sign_flips,
            "n_sign_flips": len(sign_flips), "max_abs_ic": {k: max(abs(v) for v in res[k].values()) for k in res},
            "boundary_date": str(df.index[boundary].date()), "figures": [f9]}
