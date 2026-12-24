# 4. Ne pas lire l'avenir

[Sommaire](README.md) · précédent : [Les trente cryptos](03-trente-cryptos.md) · suivant : [Mesurer l'incertitude](05-statistiques.md)

## La définition

Un indicateur est causal si sa valeur du jour $t$ ne dépend que du passé :

$$
F_t = f(X_1, \dots, X_t) .
$$

Conséquence testable : **si l'on modifie tout ce qui suit $t$, $F_t$ ne doit pas bouger.**

## Pourquoi relire le code ne suffit pas

| Code | Causal ? | Pourquoi |
|---|:---:|---|
| `close.rolling(20).mean()` | oui | vingt jours passés |
| `close.shift(-1)` | **non** | le prix de demain, et cela se voit |
| `close.rolling(21, center=True).mean()` | **non** | dix jours de futur, plus discret |
| `(x - x.mean()) / x.std()` | **non** | la moyenne contient toute la suite de l'histoire |
| `x.rank(pct=True)` | **non** | le rang de 2018 dépend des valeurs de 2023 |

Les deux derniers n'ont aucun décalage négatif. Ce sont les fuites les plus courantes.

## Le test

On coupe la série à plusieurs dates. Après la coupe, on tronque, on met des zéros, des valeurs
énormes, des trous ou du bruit. On recalcule, et on compare la partie d'avant.

```python
# research/crypto/causalite.py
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
```

La comparaison est **exacte**, sans tolérance. Une tolérance choisie à l'œil laisserait passer de
petites fuites.

## L'erreur qui a formé ce test

La première version annonçait un écart maximal de **zéro** sur une vraie fuite. Elle calculait le
maximum sur toutes les lignes, y compris celles où l'indicateur valait « absent » avant et un nombre
après. L'absent contaminait le maximum. La fuite était détectée puis déclarée nulle. D'où la règle
écrite dans le commentaire du code : absent contre absent est normal, absent contre valeur est une
fuite.

## La fuite que nous avions publiée nous-mêmes

Une première analyse séparait les jours calmes et les jours agités en trois groupes égaux. Le modèle
semblait excellent en marché calme (Sharpe +1,43) et mauvais en marché agité (−0,10). Mais les
limites des groupes étaient calculées sur **toute** la période : l'étiquette d'un jour de 2005
dépendait de 2020. Le calcul était juste et la conclusion ne l'était pas. Elle a été retirée.

Le README principal signale la même limite pour ses propres terciles
([§12](../../README.md#12-limites)).

## La cible, elle, regarde devant

La valeur à prédire est par nature dans l'avenir. Elle vit donc dans un module à part, et un contrôle
vérifie qu'elle n'entre jamais parmi les indicateurs. Entre l'apprentissage et le test, on laisse un
trou au moins égal à l'horizon : sans lui, les derniers jours d'apprentissage contiennent déjà les
premiers jours du test.
