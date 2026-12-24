# 7. Ce qu'on peut trancher, et ce qu'on ne pourra jamais trancher

[Sommaire](README.md) · précédent : [Les frais](06-frais.md) · suivant : [La largeur](08-largeur.md)

C'est l'idée la plus utile du projet : **avant de tester, vérifier que le test peut répondre.**

## Le plancher de détection

Une corrélation estimée sur $N$ jours a une erreur d'environ $1/\sqrt{N}$. Pour la voir quatre fois
sur cinq, avec 5 % de fausses alertes, il faut qu'elle dépasse :

$$
\text{plancher} = \frac{z_{0{,}05} + z_{0{,}80}}{\sqrt{N}} = \frac{2{,}4865}{\sqrt{N}} .
$$

```python
# research/crypto/detection.py
def plancher(n_jours: int, largeur: float = 1.0, n_tests: int = 1) -> float:
    """z / √(N·B) : corrélation minimale détectable à 80 % de puissance."""
    return z_total(n_tests=n_tests) / math.sqrt(n_jours * largeur)
```

Avec 1 456 jours, le plancher vaut **0,065**. Une prévision de 0,029, si elle existe, est invisible.

## Prouver un profit demande plus que voir un effet

Il faut dépasser le seuil de rentabilité **et** le bruit :

$$
\text{requis} = \rho^\star + \frac{z}{\sqrt{N}} .
$$

```python
# research/crypto/detection.py
def requis(seuil: float, n_jours: int, largeur: float = 1.0, n_tests: int = 1) -> float:
    """Pour prouver la rentabilité, il faut dépasser le seuil ET le bruit de mesure."""
    return seuil + plancher(n_jours, largeur, n_tests)
```

Sur un seul actif quotidien, en cherchant le meilleur cas possible (mémoire du signal, durée de
détention, prévision parfaite), le minimum trouvé par simulation est d'environ **0,076**. Le niveau
observé en est à 38 %. Changer de modèle, d'horizon ou d'indicateurs ne déplace pas ce mur.

| Mémoire du signal | détention 1 j | 2 j | 5 j | 10 j | 21 j |
|---|---:|---:|---:|---:|---:|
| aucune | 0,118 | 0,183 | 0,375 | hors de portée | hors de portée |
| 1 jour | 0,101 | 0,117 | 0,197 | 0,394 | hors de portée |
| 5 jours | 0,083 | 0,083 | 0,096 | 0,126 | 0,238 |
| 20 jours | 0,077 | **0,076** | 0,077 | 0,085 | 0,104 |
| 69 jours | 0,081 | 0,079 | 0,080 | 0,083 | 0,088 |

La mémoire est donnée en demi-vie. Détenir plus longtemps réduit les frais, mais réduit aussi le nombre d'observations. Le gain se perd.

## Chaque essai relève le mur

| Tests dans la même famille | Plancher (1 456 jours) |
|---:|---:|
| 1 | 0,0652 |
| 3 | 0,0778 |
| 5 | 0,0830 |
| 10 | 0,0896 |

Chercher davantage dans les mêmes données rend chaque découverte plus difficile à établir.

## En années

Pour une stratégie, on parle plutôt de ratio d'information annuel $IR$, le gain moyen rapporté à son
risque. Le temps nécessaire est $(2{,}4865/IR)^2$ :

```python
# research/crypto/detection.py
def annees_requises(ratio_information: float) -> float:
    """(z/IR)² : années nécessaires pour établir un ratio d'information annuel."""
    return (z_total() / ratio_information) ** 2
```

| Ratio d'information | 0,3 | 0,5 | 0,8 | 1,0 | 1,5 |
|---|---:|---:|---:|---:|---:|
| Années de données | 68,7 | 24,7 | 9,7 | 6,2 | 2,7 |

Un ratio de 0,5 est déjà honorable. Il faut un quart de siècle pour le prouver proprement. Trois mois
de bons résultats ne prouvent donc rien, et trois mois de pertes non plus.

![Plancher de détection](../figures/19_plancher_detection.png)

## Que faire alors ?

Trois leviers seulement abaissent le plancher : **plus de temps**, **plus de paris indépendants**, ou
une **information plus forte**. Le deuxième est l'objet du [chapitre 8](08-largeur.md).

## Une erreur de simulation instructive

La première simulation de contrôle annonçait 0 % de fausses alertes, ce qui semblait parfait. En
réalité, la prévision simulée valait zéro, la corrélation était indéfinie et comptée comme « pas
d'alerte ». Le test n'avait jamais été exécuté. Depuis, les cas indéfinis sont comptés à part, et le
taux mesuré est de 4,7 à 5,4 %, comme prévu.
