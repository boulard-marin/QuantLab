# Note 1 — Les processus de Markov

[Sommaire](README.md) · suivant : [Bellman](02-bellman.md) · livre : ch. 1 et 3

## L'idée

Un processus est de Markov si, connaissant le présent, le passé n'apporte plus rien pour prévoir la
suite :

$$
\mathbb{P}(S_{t+1} \mid S_t, S_{t-1}, \dots, S_0) = \mathbb{P}(S_{t+1} \mid S_t) .
$$

Tout dépend donc de ce qu'on met dans l'**état**. Un prix seul n'est pas de Markov si la volatilité
compte ; le couple (prix, volatilité) l'est peut-être. On peut toujours grossir l'état. Le coût vient
plus tard, en calcul et en données.

## Les objets

| Objet | Rôle |
|---|---|
| états | les situations possibles ; certains sont terminaux |
| matrice de transition $P$ | probabilité de passer d'un état à l'autre ; chaque ligne somme à 1 |
| loi de départ $\mu$ | où l'on commence ; utile seulement pour simuler |
| récompense $R$ | ce que rapporte une transition |
| facteur $\gamma$ | poids du futur, entre 0 et 1 |

Séparer $P$ et $\mu$ est utile : les règles d'un jeu ne changent pas selon la position de départ.

## La valeur d'un état

Ajoutons des récompenses. Le retour est la somme actualisée des gains **à venir** :

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots
$$

La valeur d'un état est son retour moyen, $V(s) = \mathbb{E}[G_t \mid S_t = s]$. Elle vérifie
$V = R + \gamma P V$, d'où une solution directe :

$$
V = (I - \gamma P)^{-1} R .
$$

```python
# research/livre/decision.py
def valeur_exacte(P: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    """V = (I − γP)⁻¹ R : valeur d'un processus de Markov à récompense, sans itération."""
    return np.linalg.solve(np.eye(len(R)) - gamma * P, R)
```

L'inverse existe dès que $\gamma < 1$. Son coût croît comme le cube du nombre d'états : exact, et vite
impraticable.

## Exemple

Deux régimes, calme et agité. Le calme rapporte +1 et dure (90 % de chances de rester), l'agité
rapporte −1 (60 % de chances de rester). Avec $\gamma = 0{,}95$, la valeur du régime **agité** est
positive : environ 9,0, contre 12,8 pour le calme. Le mauvais régime vaut quelque chose parce qu'on en sort.

## Le lien avec les marchés

Le [§5 du README](../../README.md#5-arbres-de-probabilités-et-chaînes-de-markov) applique ces chaînes
au NASDAQ-100. Résultat : les régimes de **volatilité** ont une mémoire nette, les signes des
rendements presque aucune.

Une hypothèse du livre demande de la prudence : les probabilités de transition ne changent pas avec
le temps. Un marché, lui, change. On peut ajouter la date à l'état, mais chaque état n'est alors vu
qu'une fois.
