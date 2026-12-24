# 5. Mesurer l'incertitude

[Sommaire](README.md) · précédent : [Ne pas lire l'avenir](04-causalite.md) · suivant : [Les frais](06-frais.md)

## Le piège des fenêtres qui se chevauchent

Question testée : les douze derniers mois du NASDAQ-100, sans le plus récent, annoncent-ils les 21
séances suivantes ? Chaque jour donne une observation, soit 6 411. Mais deux jours voisins partagent
20 séances sur 21. L'information réelle est plus proche de $6\thinspace 411 / 21 \approx 305$ observations.

![Intervalle naïf et intervalle corrigé](../figures/18_chevauchement_hac.png)

| | Erreur-type | $t$ | Conclusion apparente |
|---|---:|---:|---|
| sans correction | 0,0136 | 1,20 | « c'est presque ça » |
| avec correction | 0,0486 | **0,34** | rien |

L'estimation est la même, +0,0163. Seule la confiance change, d'un facteur **3,59**.

## La correction de Newey-West

Quand les observations se ressemblent d'un jour à l'autre, la variance d'une moyenne contient aussi
leurs covariances $\gamma_j$ :

$$
\widehat{\mathrm{Var}}(\bar x) = \frac{1}{n}\left[\gamma_0 + 2\sum_{j=1}^{L}\left(1-\frac{j}{L+1}\right)\gamma_j\right].
$$

Les poids décroissants garantissent une variance positive.

```python
# research/crypto/dependance.py
def erreur_type_hac(x: np.ndarray, retards: int) -> float:
    """Erreur-type de Newey-West d'une moyenne, poids de Bartlett."""
    e = np.asarray(x, float) - np.mean(x)
    n = len(e)
    s = float(e @ e)
    for j in range(1, retards + 1):
        s += 2.0 * (1.0 - j / (retards + 1.0)) * float(e[j:] @ e[:-j])
    return float(np.sqrt(s) / n)
```

## Le rééchantillonnage par blocs

Deuxième avis, sans formule. On reconstruit des milliers d'histoires en recollant des **morceaux**
de la vraie série, pas des jours isolés : la mémoire courte est conservée.

```python
# research/crypto/dependance.py
def bootstrap_par_blocs(x: np.ndarray, bloc: int, tirages: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Moyennes rééchantillonnées par blocs mobiles : la mémoire courte est conservée."""
    x = np.asarray(x, float)
    n, k = len(x), int(np.ceil(len(x) / bloc))
    debuts = rng.integers(0, n - bloc + 1, size=(tirages, k))
    indices = (debuts[:, :, None] + np.arange(bloc)).reshape(tirages, -1)[:, :n]
    return x[indices].mean(axis=1)
```

Pour le momentum annuel, l'intervalle à 95 % va de −0,089 à +0,120. Il contient zéro.

## Demander trois avis

Le protocole de ce test exigeait que trois méthodes concordent :

| Méthode | Résultat |
|---|---|
| Newey-West | p = 0,74 |
| blocs, 10 000 tirages | p = 0,80 |
| 21 découpages sans chevauchement | 62 % du même signe, il en fallait 80 % |

Verdict calculé : **rejet**, zéro méthode sur trois.

## Comparer deux modèles : toujours par paires

Des arbres de décision prédisent-ils le Bitcoin du lendemain mieux qu'une simple droite ? Comparer
deux scores séparés ne suffit pas, car les deux modèles subissent les mêmes jours. On mesure donc la
différence d'erreur **jour par jour**, puis son intervalle.

Protocole : quatre indicateurs de prix, 730 jours d'apprentissage, 182 de test, huit fenêtres
successives, 1 456 jours évalués.

| | Corrélation hors échantillon | Intervalle à 95 % |
|---|---:|---|
| droite (moindres carrés) | +0,054 | [−0,008 ; +0,109] |
| arbres (XGBoost) | +0,040 | [−0,002 ; +0,079] |

La différence d'erreur « droite moins arbres » va de −0,000247 à −0,000088. L'intervalle est
entièrement négatif : **la droite se trompe moins**. L'hypothèse est rejetée. Et aucun des deux
modèles n'a une corrélation clairement différente de zéro.

Un contrôle a refroidi l'enthousiasme restant : un modèle qui prédit une constante obtenait −0,030,
presque la même taille que le +0,040 des arbres. À cette échelle, une corrélation isolée ne dit rien.

## Compter ses essais

Si l'on essaie $N$ stratégies nulles et qu'on garde la meilleure, son Sharpe est gonflé. Le **Sharpe
dégonflé** (Bailey et López de Prado) compare le résultat au meilleur attendu par chance. Le premier
modèle obtenait 0,118 pour 34 essais connus, contre 0,95 demandé.

L'erreur-type du Sharpe comporte aussi un terme souvent oublié (Lo, 2002) :

$$
\mathrm{SE}(\widehat{SR}) = \sqrt{\frac{1 + \widehat{SR}^2/2}{n}} .
$$

Il manquait dans notre première version. Les intervalles étaient trop étroits, donc trop flatteurs.
