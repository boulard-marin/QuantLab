"""Un indicateur regarde-t-il le futur ? On abîme le futur et on regarde s'il bouge."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


class FuiteTemporelle(AssertionError):
    """L'indicateur change alors que seul le futur a changé."""


def _perturbations(df: pd.DataFrame, coupe: int, rng: np.random.Generator):
    yield "troncature", df.iloc[:coupe]
    for nom, valeur in (("zéros", 0.0), ("géants", 1e12), ("absents", np.nan)):
        faux = df.astype(float).copy()
        faux.iloc[coupe:] = valeur
        yield nom, faux
    bruit = df.astype(float).copy()
    bruit.iloc[coupe:] *= np.exp(rng.normal(0, 1, bruit.iloc[coupe:].shape))
    yield "bruit", bruit


def verifier_causalite(indicateur: Callable[[pd.DataFrame], pd.Series], df: pd.DataFrame,
                       coupes: tuple[float, ...] = (0.4, 0.6, 0.8), graine: int = 0) -> None:
    """Lève `FuiteTemporelle` si une valeur d'avant la coupe dépend de l'après."""
    rng = np.random.default_rng(graine)
    reference = indicateur(df)
    for part in coupes:
        coupe = int(len(df) * part)
        avant = reference.iloc[:coupe].to_numpy(float)
        for nom, faux in _perturbations(df, coupe, rng):
            apres = indicateur(faux).iloc[:coupe].to_numpy(float)
            # NaN = NaN est normal (chauffe) ; NaN contre valeur est une fuite.
            differe = ~((avant == apres) | (np.isnan(avant) & np.isnan(apres)))
            if differe.any():
                t = int(np.flatnonzero(differe)[0])
                raise FuiteTemporelle(f"{nom} après {coupe} : la valeur du jour {t} a changé")
