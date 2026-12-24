# Note 2 — Décider : les équations de Bellman

[Sommaire](README.md) · précédent : [Markov](01-markov.md) · suivant : [Utilité](03-utilite.md) · livre : ch. 4 et 5

## Ajouter une décision

À chaque pas, on choisit une action $a$. Une **politique** $\pi$ dit quoi faire dans chaque état. Une
fois la politique fixée, on retombe sur le cas de la note 1 : décision + politique = processus de
Markov avec récompenses.

## Deux équations

Évaluer une politique donnée :

$$
V^\pi(s) = \sum_a \pi(a \mid s)\left[R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\thinspace V^\pi(s')\right] .
$$

Trouver la meilleure :

$$
V^\star(s) = \max_a \left[R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\thinspace V^\star(s')\right] .
$$

La seconde ne diffère que par un maximum. Elle n'est plus linéaire et ne se résout pas par une
inversion de matrice.

## Pourquoi l'itération converge

Appliquer le membre de droite rapproche deux fonctions quelconques d'un facteur $\gamma$ au moins.
C'est une contraction, et le théorème de Banach garantit un point fixe unique, atteint depuis
n'importe quel départ. Il donne aussi une erreur calculable :

$$
\lVert V^\star - V_{k+1} \rVert_\infty \le \frac{\gamma}{1-\gamma}\thinspace \lVert V_{k+1} - V_k \rVert_\infty .
$$

C'est ce qui permet d'écrire un critère d'arrêt honnête :

```python
# research/livre/decision.py
def iteration_de_valeur(P: np.ndarray, R: np.ndarray, gamma: float,
                        tolerance: float = 1e-10) -> tuple[np.ndarray, np.ndarray, int]:
    """V ← max_a {R(s,a) + γ Σ P(s'|s,a) V(s')}. `P` : (actions, états, états).

    On s'arrête quand la borne de Banach γ/(1−γ)·‖ΔV‖ garantit l'erreur demandée.
    """
    if not 0 <= gamma < 1:
        raise ValueError("la convergence exige γ < 1")
    V, tours = np.zeros(P.shape[1]), 0
    while True:
        Q = R.T + gamma * np.einsum("ast,t->as", P, V)
        nouveau, tours = Q.max(axis=0), tours + 1
        if gamma / (1 - gamma) * np.abs(nouveau - V).max() < tolerance:
            return nouveau, Q.argmax(axis=0), tours
        V = nouveau
```

Si $\gamma = 1$, la garantie disparaît. La fonction refuse ce cas.

## L'horizon fini : partir de la fin

Quand le problème a une dernière date, il n'y a rien à itérer. On calcule la dernière étape, puis
l'avant-dernière, et ainsi de suite. C'est l'**induction rétrograde**. Elle sert souvent en finance :
option américaine, vente d'un bloc d'actions, retraite. La [note 4](04-execution.md) en donne un
exemple complet.

## Trois méthodes, trois besoins

| Méthode | Il faut connaître les probabilités ? | Coût |
|---|:---:|---|
| Inversion de matrice | oui | cube du nombre d'états, une fois |
| Itération de valeur | oui | carré du nombre d'états, par action et par tour |
| Apprentissage par renforcement | non, on apprend d'exemples | beaucoup d'exemples |

Sur un marché, on ne connaît pas les probabilités et les exemples sont rares. C'est le nœud du
problème.
