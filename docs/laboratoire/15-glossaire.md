# 15. Glossaire et formules

[Sommaire](README.md) · précédent : [Les erreurs](14-erreurs.md)

## Les mots

| Mot | Sens |
|---|---|
| **AUC** | probabilité de classer un jour de hausse au-dessus d'un jour de baisse ; 0,5 = hasard |
| **Bêta** | de combien un actif bouge quand le marché bouge de 1 % |
| **Biais du survivant** | ne garder que les actifs qui existent encore |
| **Bonferroni** | diviser le seuil d'erreur par le nombre de tests |
| **Causal** | qui n'utilise que l'information disponible à la date |
| **Contrôle négatif** | signal sans information : il doit échouer |
| **Contrôle positif** | signal truqué : il doit réussir |
| **Décidable** | dont la réponse est accessible avec les données disponibles |
| **Embargo** | jours laissés vides entre apprentissage et test |
| **Financement (*funding*)** | paiement périodique entre acheteurs et vendeurs d'un perpétuel |
| **HAC** | erreur-type corrigée de la ressemblance entre jours voisins |
| **Hors échantillon** | sur des données que le modèle n'a pas vues |
| **IC** | corrélation entre prévision et réalité |
| **Indécidable** | ni prouvé ni réfuté, et les données ne suffiront pas |
| **Largeur effective** | nombre de paris indépendants équivalent |
| **Long-court** | acheter les uns, vendre les autres, pour annuler le marché |
| **Perpétuel** | contrat à terme sans échéance |
| **Point de base** | un centième de pour cent |
| **Pré-enregistrement** | protocole écrit et scellé avant le test |
| **Prior** | ce qu'on croit avant de regarder, d'après le mécanisme et les études |
| **Puissance** | probabilité de voir un effet quand il existe ; ici 80 % |
| **Rotation (*turnover*)** | part du capital échangée par jour |
| **Sharpe** | gain moyen divisé par sa volatilité, annualisé |
| **Walk-forward** | apprendre sur le passé, tester sur la suite, avancer, recommencer |

## Les formules

| Grandeur | Formule | Code |
|---|---|---|
| Fausse découverte après $n$ essais | $1-(1-\alpha)^n$ | [`detection.py`](../../research/crypto/detection.py) |
| Plancher de détection | $z/\sqrt{N B_{\text{eff}}}$ | [`detection.py`](../../research/crypto/detection.py) |
| Années nécessaires | $(z/IR)^2$ | [`detection.py`](../../research/crypto/detection.py) |
| Seuil, un actif | $2cq/(\kappa\sigma)$ | [`couts.py`](../../research/crypto/couts.py) |
| Inversions d'un signal lisse | $\arccos(\varphi)/\pi$ | [`couts.py`](../../research/crypto/couts.py) |
| Seuil, long-court | $c\thinspace \tau/\mathbb{E}[M]$ | [`couts.py`](../../research/crypto/couts.py) |
| Gain d'un long-court | $IC\cdot\lVert w\rVert\cdot\lVert e\rVert$ | [`long_court.py`](../../research/crypto/long_court.py) |
| Largeur, corrélation égale | $B/(1+(B-1)\bar\rho)$ | [`largeur.py`](../../research/crypto/largeur.py) |
| Largeur d'un portefeuille | $\mathrm{tr}\Sigma/\mathbb{E}[u^\top\Sigma u]$ | [`largeur.py`](../../research/crypto/largeur.py) |
| Gonflement d'une moyenne AR(1) | $(1+\varphi)/(1-\varphi)$ | [`dependance.py`](../../research/crypto/dependance.py) |
| Hasard apparié | $\tau/2e$ et $\tau/2(1-e)$ | [`hasard.py`](../../research/crypto/hasard.py) |

Partout, $z = 1{,}645 + 0{,}842 = 2{,}4865$ : 5 % de fausses alertes d'un seul côté, 80 % de puissance.

## Trois exercices

1. **Vingt cryptos corrélées à 0,6. Combien de paris ?**
   $20/(1+19\times 0{,}6) = 1{,}6$.
2. **Un signal change de sens un jour sur dix, l'actif bouge de 2 % par jour, les frais sont de
   0,05 % par côté. Quel seuil ?** $2\times 0{,}0005\times 0{,}1/(0{,}798\times 0{,}02) = 0{,}006$.
3. **Une stratégie gagne avec un ratio de 1 pendant un an. Est-ce une preuve ?** Non : il faut environ
   6,2 ans.

## Références

- Bailey, D. et López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).
- Boudoukh, J., Richardson, M. et Whitelaw, R. (2008). The Myth of Long-Horizon Predictability. *Review of Financial Studies* 21(4).
- Grinold, R. (1989). The Fundamental Law of Active Management. *Journal of Portfolio Management* 15(3).
- He, S., Manela, A., Ross, O. et von Wachter, V. (2022). Fundamentals of Perpetual Futures. arXiv:2212.06888.
- Lo, A. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- Newey, W. et West, K. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3).
- Politis, D. et Romano, J. (1994). The Stationary Bootstrap. *JASA* 89(428).
- Rao, A. et Jelvis, T. (2023). *Foundations of Reinforcement Learning with Applications in Finance*. Voir [les notes de lecture](../livre/README.md).
