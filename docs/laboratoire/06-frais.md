# 6. Les frais : la prévision minimale qui se paie elle-même

[Sommaire](README.md) · précédent : [Mesurer l'incertitude](05-statistiques.md) · suivant : [Ce qu'on peut trancher](07-decidabilite.md)

## La question

Une prévision peut être vraie et perdre de l'argent. Quelle qualité minimale doit-elle avoir pour
couvrir les frais ?

## La comptabilité exacte

Avec une position $p_t$ décidée la veille, un rendement $R_t$ et un coût $c$ par côté :

$$
r_t = p_t R_t - c\thinspace |p_t - p_{t-1}| .
$$

Passer de +1 à −1 échange **deux** unités, donc coûte $2c$. À 0,15 % par côté, un retournement coûte
0,30 %.

## Le seuil

On suppose une seule chose : le rendement moyen dépend linéairement de la prévision. Notons $\rho$ la
corrélation entre prévision et rendement, $\sigma$ la volatilité du jour, $q$ la probabilité de changer
de sens d'un jour à l'autre, et $\kappa = \mathbb{E}|f| / \sigma_f \approx 0{,}80$ pour une prévision en
cloche. Le gain moyen vaut $\kappa\rho\sigma$ et le coût moyen $2cq$. On obtient :

$$
\boxed{\thickspace \rho^\star = \frac{2cq}{\kappa\thinspace \sigma}\thickspace }
$$

```python
# research/crypto/couts.py
def seuil_un_actif(cout_par_cote: float, q: float, sigma: float,
                   kappa: float = KAPPA_GAUSSIEN) -> float:
    """ρ* = 2cq / (κσ) : corrélation sous laquelle un signal ±1 perd de l'argent.

    `q` est la probabilité que la position s'inverse d'un jour à l'autre.
    """
    if cout_par_cote < 0 or not 0 <= q <= 1 or sigma <= 0 or kappa <= 0:
        raise ValueError("paramètres sans signification économique")
    return 2.0 * cout_par_cote * q / (kappa * sigma)
```

## Exemple : le Bitcoin

Avec $c = 0{,}0015$, $q = 0{,}388$ et $\sigma = 0{,}0361$ :

$$
\rho^\star = \frac{2 \times 0{,}0015 \times 0{,}388}{0{,}798 \times 0{,}0361} \approx 0{,}040 .
$$

Les modèles du [chapitre 5](05-statistiques.md) atteignaient environ **0,029** à l'intérieur de
chaque fenêtre de test. Il manque un quart du chemin avant même de parler de profit.

## Ce que la formule apprend

- **Changer moins souvent d'avis** compte autant que mieux prévoir. Pour une prévision de mémoire
  $\varphi$, $q = \arccos(\varphi)/\pi$ : sans mémoire on se retourne un jour sur deux, avec
  $\varphi = 0{,}95$ un jour sur dix.
- **La hausse du marché n'est pas du talent.** Le seuil ne compte que le choix des moments. Être
  investi dans un marché qui monte rapporte aussi, sans rien prévoir.
- **Ne jamais baisser les frais après coup.** Ils sont dans le protocole scellé.

## Le cas de plusieurs actifs

Pour un portefeuille acheteur et vendeur, la formule change et devient plus simple :
$IC^\star = c\thinspace \tau / \mathbb{E}[M]$. Elle est démontrée au [chapitre 9](09-momentum.md).

## Les limites du modèle de frais

Le coût est proportionnel et constant. Nous supposons donc que nos ordres ne déplacent pas le prix.
C'est raisonnable pour de petits montants et faux pour de gros. La lecture du livre de Rao et Jelvis a
rendu cette hypothèse visible : voir [l'exécution d'un ordre](../livre/04-execution.md).
