"""Prépare les séries du Nasdaq-100 montrées par la vitrine (onglet « Nasdaq-100 »).

Usage (depuis la racine du dépôt, avec les données brutes présentes) :

    python -m research.build_marches

Les cours ne sont pas redistribués : on publie un indice mensuel base 100,
la baisse depuis le plus haut, et la mémoire des rendements retard par retard.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.lab import data

REPORTS = data.ROOT / "reports"
RETARDS = 60


def memoire(x: np.ndarray, retard: int) -> float:
    """Autocorrélation : ressemblance entre la série et elle-même, `retard` jours plus tôt."""
    z = x - x.mean()
    return float(z[retard:] @ z[:-retard] / (z @ z))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cours = pd.read_csv(data.AUDIT_CSV, parse_dates=["Date"], index_col="Date")["Close"]
    mois = pd.DataFrame({"indice": 100 * cours / cours.iloc[0],
                         "baisse": cours / cours.cummax() - 1})
    mois = mois.groupby(mois.index.to_period("M")).agg({"indice": "last", "baisse": "min"})
    mois.index = [f"{m}" for m in mois.index]
    mois.to_csv(REPORTS / "nasdaq_mensuel.csv", index_label="mois", float_format="%.4f",
                lineterminator="\n")
    r = np.diff(np.log(cours.to_numpy()))
    pd.DataFrame([[k, memoire(r, k), memoire(np.abs(r), k)] for k in range(1, RETARDS + 1)],
                 columns=["retard", "sens", "ampleur"]).to_csv(
        REPORTS / "nasdaq_memoire.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(f"{len(mois)} mois, {RETARDS} retards")


if __name__ == "__main__":
    main()
