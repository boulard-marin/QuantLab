# 11. Les mondes inventés : notre test sait-il dire « il n'y a rien » ?

[Sommaire](README.md) · précédent : [La carte des idées](10-carte-des-idees.md) · suivant : [Le portage des perpétuels](12-portage.md)

**Résultat : deux familles arrêtées avant d'avoir touché aux vraies données.**

## Le principe

Un test réglé à 5 % doit crier au loup 5 fois sur 100 quand il n'y a rien. Pour le vérifier, on
fabrique des marchés où l'on **sait** qu'il n'y a rien à découvrir, on y lance la procédure entière,
et on compte les fausses découvertes.

La règle, écrite avant le calcul : **7 % au plus, dans chacun des treize mondes**. Sinon, on arrête.
Aucune autre version ne sera cherchée.

## Les treize mondes

| Monde | Le piège qu'il contient |
|---|---|
| base | volatilité variable, extrêmes fréquents |
| volatilité très instable | périodes calmes et tempêtes plus marquées |
| dérives, dérives par régimes | chaque actif a sa propre tendance |
| bêta lié à la volatilité (3 versions) | les actifs agités suivent plus le marché, en marché plat, haussier ou baissier |
| facteur lent | une influence cachée qui dure des mois |
| combiné | plusieurs pièges à la fois |
| CAPM haussier, baissier, très baissier | seul le risque de marché est rémunéré |
| bêta instable | la sensibilité au marché change avec le temps |

Mille répliques par monde.

![Fausses découvertes par monde](../figures/23_mondes_synthetiques.png)

## Le piège principal : le pari caché sur le marché

Acheter les cryptos calmes et vendre les agitées semble neutre. Ce ne l'est pas : les agitées
amplifient le marché. Le portefeuille est en réalité **vendeur du marché**. S'il baisse, on croit
avoir découvert un effet de volatilité. Pour l'illiquidité, c'est l'inverse : on est acheteur caché.

On le voit avec un monde minimal, où chaque rendement vaut bêta × marché + bruit :

```python
# research/crypto/mondes.py
def monde_capm(n_jours: int, n_actifs: int, sharpe_marche: float,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rendements = bêta × marché + bruit. Seul le bêta est rémunéré : aucun autre effet."""
    betas = rng.uniform(0.5, 1.5, n_actifs)
    vol_marche, vol_propre = 0.035, 0.04
    derive = sharpe_marche * vol_marche / np.sqrt(365)
    marche = rng.normal(derive, vol_marche, n_jours)
    bruit = rng.normal(0, vol_propre, (n_jours, n_actifs))
    return marche[:, None] * betas + bruit, betas
```

```python
# research/crypto/mondes.py
def taux_de_fausses_alertes(sharpe_marche: float, repliques: int, graine: int,
                            n_jours: int = 1400, n_actifs: int = 28) -> float:
    """Part des mondes vides où un signal lié au bêta serait déclaré « découvert » à 5 %."""
    rng = np.random.default_rng(graine)
    alertes = 0
    for _ in range(repliques):
        r, betas = monde_capm(n_jours, n_actifs, sharpe_marche, rng)
        w = long_court.poids_de_rang(betas)
        e = r - r.mean(axis=1, keepdims=True)
        ic = (e @ w) / (np.linalg.norm(w) * np.linalg.norm(e, axis=1))
        alertes += ic.mean() / dependance.erreur_type_hac(ic, 10) > 1.645
    return alertes / repliques
```

Avec ce code (400 répliques, graine 7), un portefeuille classé par bêta est déclaré « découvert » :

| Tendance du marché (Sharpe annuel) | Fausses découvertes |
|---:|---:|
| 0 | 4 % |
| +1,0 | **45 %** |
| +1,5 | **71 %** |
| −1,0 | 0 % |

Le test statistique est juste. C'est la question posée qui est mauvaise.

## Corriger, et découvrir que cela ne suffit pas

On peut retirer le pari caché en estimant le bêta de chaque crypto sur 90, 180 ou 365 jours.

| Procédure | Pire monde | Fausses découvertes | Limite |
|---|---|---:|---:|
| faible volatilité, bêta sur 90 jours | combiné | 7,5 % | 7 % |
| faible volatilité, bêta sur 180 jours | bêta instable | 7,5 % | 7 % |
| faible volatilité, bêta sur 365 jours | bêta instable | 8,3 % | 7 % |
| illiquidité, poids bruts | CAPM haussier | **18,1 %** | 7 % |
| illiquidité, neutralisée sur 90 jours | CAPM haussier | **9,9 %** | 7 % |

Une fenêtre courte estime mal le bêta. Une fenêtre longue le suit trop tard. Pour la faible
volatilité, l'échec est de peu. La règle a été appliquée quand même : l'assouplir après avoir lu le
résultat reviendrait à déplacer les buts.

## La limite à connaître

Ces mondes sont inventés, et peuvent être plus durs que la réalité. Pour l'illiquidité, le modèle de
volume reliait la liquidité à la volatilité deux à trois fois plus fort que dans le vrai panneau (en
corrélation des poids : environ −0,65 contre −0,24). L'arrêt signifie « notre procédure n'est pas
fiable dans tous les cas prévus », pas « l'effet n'existe pas ».
