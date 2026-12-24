"""Choisir les actifs avec la seule information connue au départ."""

from __future__ import annotations

import pandas as pd


def univers_au_depart(fiches: pd.DataFrame, volumes: pd.DataFrame, debut_classement: str,
                      depart: str, taille: int, exclus: frozenset[str] = frozenset()) -> list[str]:
    """Les `taille` paires au plus fort volume médian AVANT `depart`, disparues comprises.

    `fiches` : index = symbole, colonnes `premiere` et `derniere` (dates de cotation).
    `volumes` : une colonne par symbole, une ligne par jour.
    """
    debut, t0 = pd.Timestamp(debut_classement), pd.Timestamp(depart)
    eligibles = fiches[(fiches["premiere"] <= debut) & (fiches["derniere"] >= t0)].index
    eligibles = [s for s in eligibles if s not in exclus]
    fenetre = volumes.loc[(volumes.index >= debut) & (volumes.index < t0), eligibles]
    classement = fenetre.median().rename("volume").rename_axis("symbole").reset_index()
    classement = classement.sort_values(["volume", "symbole"], ascending=[False, True])
    return classement["symbole"].head(taille).tolist()
