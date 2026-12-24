# 3. Les trente cryptos : choisir sans connaître les gagnants

[Sommaire](README.md) · précédent : [Les données](02-donnees.md) · suivant : [Ne pas lire l'avenir](04-causalite.md)

## Pourquoi trente et pas une

Le [chapitre 7](07-decidabilite.md) montre qu'avec un seul actif et quatre ans de données, aucune
petite prévision ne peut être distinguée du hasard. Il faut plus de paris par jour. D'où un panneau.

## Le piège des survivants

Prendre « les trente plus grosses cryptos d'aujourd'hui » et remonter en arrière revient à parier sur
des gagnants déjà connus. Toutes celles qui ont disparu manquent, et le résultat est trop beau.

La règle retenue se place donc au **1ᵉʳ janvier 2020** et n'utilise que ce qui était connu ce jour-là :

1. toutes les paires cotées en USDT, encore actives **ou non** aujourd'hui ;
2. sans les stablecoins, les monnaies d'État, les jetons adossés à un autre actif et les jetons à
   levier, selon une liste close écrite d'avance ;
3. cotées au plus tard le 3 octobre 2019 et encore cotées au 1ᵉʳ janvier 2020 ;
4. classées par **volume médian du 3 octobre au 31 décembre 2019**, seule colonne lue ;
5. les trente premières, à égalité par ordre alphabétique ;
6. celles qui disparaissent ensuite **restent** dans le panneau jusqu'à leur dernier jour.

```python
# research/crypto/univers.py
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
```

## Pourquoi cette date et ce nombre

La date a été choisie en comptant des cotations, sans regarder un seul rendement :

| Départ possible | Paires éligibles | Disparues depuis | Jours de recherche |
|---|---:|---:|---:|
| 2019-01-01 | 17 | 3 | 1 795 |
| 2019-07-01 | 32 | 7 | 1 614 |
| **2020-01-01** | **70** | **28** | **1 430** |

Trente, pour deux raisons. Les frais supposés (0,15 % par côté) ne sont crédibles que sur des paires
liquides. Et des prix rarement mis à jour semblent peu corrélés aux autres, ce qui donnerait une
fausse impression de diversité.

## Le panneau obtenu

`BTC` `ETH` `BNB` `XRP` `EOS` `LTC` `TRX` `LINK` `VET` `ADA` `MATIC` `BTT` `ETC` `ATOM` `XLM` `FET`
`ONT` `IOST` `NEO` `XMR` `XTZ` `BAT` `WIN` `ALGO` `QTUM` `ZEC` `DASH` `IOTA` `ONE` `ERD`

- **Cinq ont cessé de coter depuis** : EOS, BTT, XMR, MATIC et ERD. Un panneau de survivants les
  aurait effacées.
- **Vingt-huit sont utilisables** dans la fenêtre d'évaluation : BTT et ERD s'arrêtent trop tôt.

## Ce que montrent leurs corrélations

| Mesure sur 1 429 jours | Valeur |
|---|---:|
| corrélation moyenne entre deux cryptos | **0,617** |
| part du mouvement expliquée par un seul facteur commun | **63,5 %** |
| corrélation moyenne une fois le mouvement commun retiré | **−0,031** |
| valeur attendue si les restes étaient indépendants, $-1/(B-1)$ | −0,037 |

Autrement dit, les cryptos forment presque un seul marché. Mais après avoir retiré la moyenne du
jour, ce qui reste est propre à chacune. C'est là qu'il peut y avoir plusieurs paris distincts, et
c'est ce qui conduit aux portefeuilles **long-court** du [chapitre 9](09-momentum.md).

## Limites assumées

- La place elle-même est une survivante : on étudie Binance parce qu'elle existe encore.
- Une paire totalement effacée des listes de la place serait invisible.
- Les changements de nom ne sont pas reconstruits : la série s'arrête.
- L'USDT n'est pas exactement un dollar.
