# Note 4 — L'exécution d'un ordre

[Sommaire](README.md) · précédent : [Utilité](03-utilite.md) · suivant : [Usage](05-usage.md) · livre : §10.2

## Le dilemme

Il faut vendre un bloc de titres avant une date.

- **Trop vite** : on épuise les acheteurs disponibles et le prix baisse sous nos propres ordres.
- **Trop lentement** : le prix a le temps de bouger tout seul, et l'échéance approche.

## Deux impacts à ne pas confondre

| | Impact temporaire | Impact permanent |
|---|---|---|
| Ce qui se passe | cet ordre s'exécute moins bien que le prix affiché | le prix reste plus bas ensuite |
| Qui le paie | cet ordre seul | **tous les ordres suivants** |

## Le problème en termes de décision

| Élément | Ici |
|---|---|
| état | la date et ce qui reste à vendre (dans le livre, aussi le prix) |
| action | combien vendre maintenant |
| fin | tout doit être vendu |

Notre version réduite suppose un coût temporaire proportionnel au carré de la quantité, et un impact
permanent proportionnel à la quantité, payé par tout ce qui reste. On résout en partant de la fin :

```python
# research/livre/decision.py
def vendre_en_plusieurs_fois(quantite: int, periodes: int, impact_temporaire: float,
                             impact_permanent: float) -> tuple[list[int], float]:
    """Découpage optimal d'une vente, par induction rétrograde.

    Vendre n titres coûte `impact_temporaire·n²` tout de suite, et abaisse de
    `impact_permanent·n` le prix de tout ce qui reste à vendre.
    """
    cout = np.array([impact_temporaire * r ** 2 for r in range(quantite + 1)], float)
    choix = [np.arange(quantite + 1)]                    # dernier pas : on solde tout
    for _ in range(periodes - 1):
        suivant, cout, action = cout, np.empty(quantite + 1), np.empty(quantite + 1, int)
        for reste in range(quantite + 1):
            n = np.arange(reste + 1)
            total = impact_temporaire * n ** 2 + impact_permanent * n * (reste - n) + suivant[reste - n]
            action[reste], cout[reste] = int(total.argmin()), float(total.min())
        choix.append(action)
    plan, reste = [], quantite
    for action in reversed(choix):
        plan.append(int(action[reste]))
        reste -= plan[-1]
    return plan, float(cout[quantite])
```

## Exemple

Cent titres, cinq périodes, impact temporaire de 0,01.

| Impact permanent | Plan optimal | Coût total |
|---:|---|---:|
| 0 | 20 · 20 · 20 · 20 · 20 | 20 |
| 0,004 | 20 · 20 · 20 · 20 · 20 | 36 |
| 0,018 | 20 · 20 · 20 · 20 · 20 | 92 |
| 0,022 | 0 · 0 · 0 · 0 · 100 | 100 |

Le résultat surprend : l'impact permanent ne change pas le découpage, jusqu'à un point de bascule.
Avec $\eta$ pour l'impact temporaire et $g$ pour le permanent, le coût total se réécrit :

$$
\eta\sum_i n_i^2 + g\sum_{i<j} n_i n_j = \left(\eta - \frac{g}{2}\right)\sum_i n_i^2 + \frac{g N^2}{2} .
$$

Le dernier terme ne dépend pas du plan. Tant que $g < 2\eta$, il faut rendre $\sum n_i^2$ le plus
petit possible, donc vendre par parts égales. Au-delà de $g = 2\eta$, le signe s'inverse et tout
vendre en une fois devient préférable.

Pour étaler la vente autrement, plus fort au début par exemple, il faut ajouter la peur du risque de prix, ce que le livre
fait avec une fonction d'utilité.

## Ce que cette note a changé

Nos calculs supposaient des frais proportionnels, aucun impact permanent et une taille illimitée.
Ce n'est pas faux pour de petits ordres sur des actifs liquides, mais ce n'était **écrit nulle
part**. C'est devenu une hypothèse déclarée. Le modèle de frais n'a pas été modifié après coup : le
changer après avoir vu des résultats aurait été une façon de les arranger.
