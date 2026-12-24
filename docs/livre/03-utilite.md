# Note 3 — Le risque et l'utilité

[Sommaire](README.md) · précédent : [Bellman](02-bellman.md) · suivant : [Exécution](04-execution.md) · livre : ch. 7 et 8

## Un gain moyen ne suffit pas

Pile : +100 €. Face : −90 €. L'espérance est de +5 €, et beaucoup refusent. Une fonction d'utilité
$U$ concave décrit ce refus : perdre fait plus mal que gagner ne fait plaisir.

L'**équivalent certain** est le montant sûr qu'on accepterait à la place du pari :

$$
x_{CE} = U^{-1}\left(\mathbb{E}[U(x)]\right), \qquad \text{prime de risque} = \mathbb{E}[x] - x_{CE} .
$$

Pour un petit risque, la prime vaut environ $\tfrac{1}{2}A(\bar x)\thinspace \sigma^2$, où
$A = -U''/U'$ mesure l'aversion. C'est une approximation : elle se dégrade quand les mouvements
sont violents, comme en crypto.

## Deux familles d'utilité

| | CARA | CRRA |
|---|---|---|
| Ce qui est constant | l'aversion en euros | l'aversion en proportion de la richesse |
| Forme | $(1-e^{-ax})/a$ | $x^{1-\gamma}/(1-\gamma)$, ou $\log x$ si $\gamma = 1$ |
| Conséquence | le même pari en euros, riche ou pauvre | le même pourcentage, riche ou pauvre |

Avec CARA et un gain en cloche, le résultat est très simple :

$$
x_{CE} = \mu - \frac{a\sigma^2}{2} .
$$

```python
# research/livre/decision.py
def equivalent_certain_cara(mu: float, sigma: float, aversion: float) -> float:
    """x_CE = μ − aσ²/2 : montant sûr qui vaut un gain gaussien, pour une aversion `a`."""
    return mu - aversion * sigma ** 2 / 2
```

Maximiser cette quantité, c'est arbitrer entre moyenne et variance avec une aversion **déclarée**. Le
ratio de Sharpe divise par la volatilité sans jamais dire à quel point on craint le risque. Les deux
ne répondent pas à la même question.

## De l'utilité à la taille de position

Avec une utilité CRRA, un actif de rendement $\mu$ et de volatilité $\sigma$, et un taux sans risque
$r$, la part à investir (Merton) est :

$$
\pi^\star = \frac{\mu - r}{\gamma\thinspace \sigma^2} .
$$

Avec $\gamma = 1$, on retrouve le critère de Kelly. Le
[§10 du README](../../README.md#10-dimensionner--martingale-kelly-et-merton) l'applique au NASDAQ-100
et montre surtout l'incertitude sur le résultat : $\mu$ est si mal connu que l'intervalle va d'une
position légèrement vendeuse à un levier de 2,7.

## Un piège de notation

Dans le livre, $\pi$ désigne tantôt une politique, tantôt une part investie ; $\gamma$, tantôt un
facteur d'actualisation, tantôt une aversion au risque. Il faut revérifier à chaque chapitre.
