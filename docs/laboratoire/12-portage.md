# 12. Le portage des perpétuels : une prime connue de tous

[Sommaire](README.md) · précédent : [Les mondes inventés](11-mondes-inventes.md) · suivant : [Le bilan](13-bilan.md)

**Résultat : indécidable.** La prime était grande en 2021 et négative ensuite ; les données ne permettent pas
de dire si elle reviendra.

## Le mécanisme

Un contrat **perpétuel** suit le prix d'une crypto sans date d'expiration. Pour qu'il ne s'en éloigne
pas, un paiement a lieu toutes les 8 heures : le **financement** (*funding*). Quand le contrat vaut plus que la
crypto, ceux qui parient à la hausse paient ceux qui parient à la baisse.

On peut encaisser ce paiement sans parier sur le prix : acheter la crypto et vendre le contrat.

```python
# research/crypto/portage.py
def rendement_du_jour(spot: float, perpetuel: float, funding: float) -> float:
    """Long spot, court perpétuel : la hausse du marché s'annule, le funding reste."""
    return spot - perpetuel + funding
```

Si la crypto monte de 5 %, on gagne 5 % d'un côté et on les perd de l'autre. Il reste le financement.

**Qui paie ?** Les spéculateurs qui veulent du levier. **Pourquoi cela dure ?** Il faut du capital, de la
marge, et accepter le risque que la plateforme fasse faillite.

## Séparer le coupon et la prime

La formule du contrat prévoit un taux de base de 0,01 % toutes les 8 heures, soit 10,95 % par an :

$$
0{,}0001 \times 3 \times 365 = 0{,}1095.
$$

C'est un coupon écrit dans le contrat, pas une découverte. La question porte sur ce qui dépasse : l'**excès**.

## Mesure sur 28 contrats

![Excès par année](../figures/24_portage_exces.png)

| Période | Financement | Net du panier | Excès sur le coupon |
|---|---:|---:|---:|
| 2020 | 22,7 % | 20,9 % | +10,6 % |
| 2021 | 38,9 % | 38,1 % | **+27,9 %** |
| 2022 | −1,0 % | −1,3 % | **−11,6 %** |
| 2023 (jusqu'à fin novembre) | 5,6 % | 5,3 % | −5,2 % |

Une étude académique très diffusée a décrit cette prime en décembre 2022. Avant cette date, l'excès
moyen valait +9,3 % par an ; après, −5,6 %. Mais le déclin commence **avant** l'article : la date sert
d'étiquette, pas d'explication.

## Pourquoi on ne peut pas trancher

L'excès vit par longues périodes. Un quart de sa variance a une demi-vie d'environ 71 jours. Des
centaines de jours voisins racontent la même histoire.

La variance d'une moyenne est alors multipliée par $\varphi$ :

$$
\mathrm{Var}(\bar x) = \frac{\sigma^2 \varphi}{N}, \qquad N_{\text{eff}} = \frac{N}{\varphi} .
$$

```python
# research/crypto/dependance.py
def observations_effectives(n: int, facteur: float) -> float:
    """N / facteur : ce que valent n jours quand la série se répète."""
    return n / facteur
```

Ici $\varphi \approx 56$. Les 1 055 jours mis de côté ne valent qu'environ **19 observations
indépendantes**. Le plus petit excès détectable serait de **35 % par an**, alors qu'on cherche à voir
moins de 5 %. Ouvrir les données scellées n'aurait rien appris. Elles sont restées fermées.

## Les tests usuels se trompaient aussi

Cinq façons de calculer l'incertitude ont été essayées sur des séries simulées aussi persistantes,
sans aucune prime. Les quatre plus courantes donnaient 8 à 20 % de fausses découvertes pour 7 %
tolérés, et jusqu'à 26 % quand la persistance était un peu plus forte. Une seule tenait, la plus
prudente.
