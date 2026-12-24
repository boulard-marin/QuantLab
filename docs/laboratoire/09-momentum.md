# 9. Le momentum entre cryptos

[Sommaire](README.md) · précédent : [La largeur](08-largeur.md) · suivant : [La carte des idées](10-carte-des-idees.md)

**Résultat : rejet.** La prévision est légèrement négative, et les frais l'auraient tuée de toute façon.

## L'hypothèse

Les cryptos qui ont le mieux fait sur 21 jours continuent de mieux faire que les autres le lendemain.
Mécanisme supposé : l'information se diffuse lentement et les acheteurs suivent les gagnants. La
littérature trouve cet effet sur certaines périodes, avec des réplications partagées.

## Le portefeuille

Chaque jour, on classe les cryptos selon leur rendement passé. On achète le haut du classement et on
vend le bas, 1 $ de chaque côté, avec un poids proportionnel au rang. La hausse générale du marché
s'annule presque.

```python
# research/crypto/long_court.py
def poids_de_rang(signal: np.ndarray) -> np.ndarray:
    """1 $ à l'achat, 1 $ à la vente ; poids proportionnels au rang centré du signal."""
    rang = np.argsort(np.argsort(signal)).astype(float)
    w = rang - rang.mean()
    return 2.0 * w / np.abs(w).sum()
```

## L'identité qui relie prévision et gain

Comme les poids se compensent ($\sum_i w_i = 0$), on peut retirer la moyenne du jour des rendements
sans rien changer. Notons $e = R - \bar R$. Le gain est un produit scalaire, donc :

$$
P_t = \sum_i w_i R_i = \underbrace{IC_t}_{\text{prévision}} \times \underbrace{\lVert w_t\rVert\thinspace \lVert e_t\rVert}_{M_t,\ \text{dispersion du jour}} .
$$

C'est une égalité exacte, pas une approximation. $IC_t$ est la corrélation du jour entre les poids et
les rendements.

```python
# research/crypto/long_court.py
def decomposer(poids: np.ndarray, rendements: np.ndarray) -> tuple[float, float, float]:
    """(gain, IC, M) avec gain = IC × M exactement, M = ‖w‖·‖R − R̄‖."""
    e = rendements - rendements.mean()
    m = float(np.linalg.norm(poids) * np.linalg.norm(e))
    return float(poids @ rendements), ic_transversal(poids, rendements), m
```

En moyenne, si la prévision ne dépend pas de la dispersion, le seuil de rentabilité vaut :

$$
IC^\star = \frac{c\thinspace \bar\tau}{\mathbb{E}[M]} .
$$

## Ce qu'on savait avant de tester

| Grandeur | Valeur |
|---|---:|
| rotation par jour | 0,627 |
| frais par an | 34,3 % |
| seuil de rentabilité $IC^\star$ | 0,0189 |
| plancher de détection sur 546 jours | 0,0238 |
| requis pour prouver un profit | **0,0427** |

Le test pouvait donc **détecter** un effet, mais presque sûrement pas **prouver un profit**. C'était
écrit avant l'exécution.

## Le résultat

Une seule exécution, sur 546 jours (juin 2022 à novembre 2023) et 28 cryptos.

![Résultat du momentum](../figures/21_momentum_transversal.png)

| Règle scellée | Observé | Issue |
|---|---:|---|
| borne basse à 95 % de l'IC moyen > 0 | −0,0347 | **REJET** |
| au moins 500 jours | 546 | passe |
| première moitié positive | +0,0060 | passe |
| seconde moitié positive | −0,0368 | échoue |
| contrôle négatif sous 0,0238 | 0,0099 | passe |

| Économie | Par jour |
|---|---:|
| gain brut | +1,75 point de base |
| frais | −9,39 |
| **net** | **−7,64** |

Sharpe net −0,90, perte maximale −51 %, sensibilité au marché 0,04.

L'IC moyen vaut −0,0154, avec un intervalle à 95 % de −0,0385 à **+0,0076**. Même la borne haute est
sous le seuil de 0,0189. La rentabilité n'est pas seulement non démontrée : elle est **exclue** pour
ce portefeuille, sur cette période.

## Un détail étrange, et ce qu'on n'en fait pas

Le gain brut est positif alors que la prévision est négative. L'identité l'explique : le signal
marchait plutôt les jours très dispersés et échouait les jours calmes. C'est une piste, pas une
preuve. La tester demanderait une nouvelle hypothèse, un nouveau protocole et un essai de plus au
compteur.

De même, l'IC négatif ne démontre pas l'effet inverse. Le test ne portait que sur un sens.

## La variante plus lente

Pour réduire les frais, on peut garder chaque portefeuille sept jours et n'en renouveler qu'un
septième par jour.

```python
# research/crypto/long_court.py
def portefeuille_chevauchant(poids: np.ndarray, detention: int) -> np.ndarray:
    """Moyenne des `detention` derniers portefeuilles : on n'en renouvelle qu'une part par jour."""
    return np.stack([poids[max(0, t - detention + 1): t + 1].mean(axis=0)
                     for t in range(len(poids))])
```

| | Chaque jour | Sept jours |
|---|---:|---:|
| rotation par jour | 0,627 | 0,217 |
| frais par an | 34,3 % | 11,9 % |
| seuil $IC^\star$ | 0,0189 | 0,0071 |
| plancher (deux essais dans la famille) | 0,0238 | 0,0265 |
| **requis** | 0,0427 | 0,0336 |

Les frais ne sont presque plus un problème ; le bruit, si. Après le rejet de la version quotidienne,
cette variante a été **abandonnée sans être testée**.
