# 8. La largeur : trente actifs, combien de paris ?

[Sommaire](README.md) · précédent : [Ce qu'on peut trancher](07-decidabilite.md) · suivant : [Le momentum entre cryptos](09-momentum.md)

## L'idée

Si $B$ paris sont indépendants, le plancher est divisé par $\sqrt{B}$. S'ils se ressemblent, beaucoup
moins. Avec une corrélation moyenne $\bar\rho$ :

$$
B_{\text{eff}} = \frac{B}{1 + (B-1)\bar\rho} .
$$

```python
# research/crypto/largeur.py
def largeur_equicorrelee(n: int, rho: float) -> float:
    """B_eff = B / (1 + (B−1)ρ). Vingt actifs corrélés à 0,3 n'en valent que trois."""
    return n / (1.0 + (n - 1) * rho)
```

Vingt actifs corrélés à 0,3 ne valent que **trois** paris. Et ce nombre plafonne : à 0,3, une
infinité d'actifs n'en vaudrait que 3,3.

![Largeur effective](../figures/20_largeur_effective.png)

## Mesure sur le panneau

Le plan a été écrit avant la mesure, avec sa règle : poursuivre seulement si le plancher passe sous
0,029.

| Type de signal | Paris effectifs sur 28 | Plancher (546 jours) |
|---|---:|---:|
| le même pour toutes (« la crypto va monter ») | **1,58** | 0,085 |
| propre à chacune, calcul prudent | 8,3 | 0,037 |
| propre à chacune, calcul favorable | 21,1 | 0,023 |

Prévoir la direction du marché sur 28 cryptos revient à faire un pari et demi. Comparer les cryptos
**entre elles** en offre entre huit et vingt et un. La réponse était donc « oui, sous condition » : il
fallait mesurer la largeur du signal exact avant de le tester.

## La largeur d'un vrai portefeuille

La formule simple suppose que tout se ressemble. Pour un portefeuille réel, de poids $w_t$ et de
covariance $\Sigma$ une fois la moyenne du jour retirée, on utilise :

$$
B_{\text{eff}} = \frac{\mathrm{tr}\Sigma}{\mathbb{E}\left[u_t^\top \Sigma\thinspace u_t\right]}, \qquad u_t = \frac{w_t}{\lVert w_t\rVert} .
$$

```python
# research/crypto/largeur.py
def largeur_portefeuille(poids: np.ndarray, covariance: np.ndarray) -> float:
    """tr Σ / E[u'Σu], u = w/‖w‖ : largeur du portefeuille réellement tenu.

    `poids` a la forme (jours, actifs). Rien n'est centré dans le temps : centrer
    effacerait la part stable d'un pari persistant et surestimerait la largeur.
    """
    u = poids / np.linalg.norm(poids, axis=1, keepdims=True)
    return float(np.trace(covariance) / np.einsum("ti,ij,tj->t", u, covariance, u).mean())
```

C'est l'inverse de la variance de la corrélation quotidienne quand le signal ne vaut rien. Un test du
dépôt le vérifie par simulation.

## L'erreur trouvée après coup

Avant le test du [chapitre 9](09-momentum.md), une autre formule annonçait **19,9** paris. L'écart
observé ensuite en impliquait **14,8**. La formule corrélait les poids dans le temps, donc retirait à
chaque actif sa position moyenne : la part stable du pari disparaissait du calcul. L'estimateur
ci-dessus donne 17,8. Le verdict du test n'en dépendait pas, mais tous les planchers suivants ont été
refaits.
