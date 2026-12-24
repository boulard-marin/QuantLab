# Note 5 — Ce que le livre a changé ici

[Sommaire](README.md) · précédent : [Exécution](04-execution.md)

## Trois problèmes différents

| | Prévoir | Évaluer une politique | Contrôler |
|---|---|---|---|
| Question | que vaudra $Y$ demain ? | que rapporte cette règle ? | quelle est la meilleure règle ? |
| Outil | statistique | équation de Bellman | équation d'optimalité |
| Dans ce projet | oui | non | non |

**Faux ami :** en apprentissage par renforcement, le mot *prediction* désigne la colonne du milieu,
pas la première.

Et un backtest n'est aucune des trois. C'est **un** tirage de l'histoire, alors que la valeur d'une
politique est une moyenne sur toutes les histoires possibles.

## Pourquoi pas d'apprentissage par renforcement

Il devient utile quand **l'action change la suite**. Si nos petits ordres ne déplacent pas le prix,
le marché de demain est le même quoi qu'on fasse. Il ne reste alors qu'une prévision suivie d'une
règle simple, et l'apprentissage par renforcement n'ajoute que des réglages, donc des occasions de
se tromper.

Il redeviendrait pertinent dans deux cas : exécuter de gros ordres, ou gérer un stock avec des
contraintes.

## Ce que le livre a apporté

| Notion | Usage |
|---|---|
| marche aléatoire, brownien, lemme d'Itô | [§3 du README](../../README.md#3-le-modèle-de-référence--du-pile-ou-face-au-mouvement-brownien) |
| chaînes de Markov, loi stationnaire | [§5](../../README.md#5-arbres-de-probabilités-et-chaînes-de-markov) |
| utilité, Kelly, Merton | [§10](../../README.md#10-dimensionner--martingale-kelly-et-merton) |
| impact temporaire et permanent | [limites du modèle de frais](../laboratoire/06-frais.md) |
| vocabulaire précis : prévision, évaluation, contrôle | tous les documents |

## Ce qu'il ne traite pas

D'après les chapitres lus et la table des matières, le livre apprend à **formuler et résoudre** un
problème de décision. Il ne parle pas de compter ses essais, de sceller un protocole ou de se méfier
d'un backtest trop beau. Cette partie vient d'autres sources, et c'est l'essentiel des
[quinze chapitres du laboratoire](../laboratoire/README.md).
