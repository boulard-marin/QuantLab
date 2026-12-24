# Le livre : *Foundations of Reinforcement Learning with Applications in Finance*

Ashwin Rao et Tikhon Jelvis, Chapman & Hall / CRC Press, 2023, 522 pages, ISBN 978-1-032-12412-4.

C'est la première lecture du projet. Ce dossier contient des **notes personnelles**, rédigées en
français avec nos propres mots, nos exemples et notre code.

> **Le livre lui-même n'est pas dans ce dépôt**, car ses droits d'auteur en interdisent la reproduction.
> Les auteurs en proposent une version PDF gratuite :
> [stanford.edu/~ashlearn/RLForFinanceBook/book.pdf](https://stanford.edu/~ashlearn/RLForFinanceBook/book.pdf).
> Leur code est ici : [github.com/TikhonJelvis/RL-book](https://github.com/TikhonJelvis/RL-book).

## Les notes

| Note | Chapitres | En une phrase |
|---|---|---|
| [1. Les processus de Markov](01-markov.md) | 1, 3 | l'état présent résume tout le passé utile |
| [2. Décider : les équations de Bellman](02-bellman.md) | 4, 5 | la valeur d'aujourd'hui dépend de celle de demain |
| [3. Le risque et l'utilité](03-utilite.md) | 7, 8 | combien vaut un gain incertain |
| [4. L'exécution d'un ordre](04-execution.md) | 10 | vendre vite ou vendre bien |
| [5. Ce que le livre a changé ici](05-usage.md) | tous | pourquoi il n'y a pas d'apprentissage par renforcement dans ce projet |

## Ce qui a été lu

| Partie du livre | État |
|---|---|
| Ch. 1 Vue d'ensemble, ch. 3 Processus de Markov, ch. 4 Décision | lu |
| Ch. 5 Programmation dynamique | lu |
| Ch. 7 Utilité | lu |
| Ch. 8 Allocation d'actifs, ch. 9 Produits dérivés | parcouru |
| Ch. 10 Exécution (§10.2) | lu |
| Annexe C (brownien, Itô) | utilisée dans le [README principal](../../README.md) |
| Ch. 11 à 14 (Monte-Carlo, TD, Q-learning, gradient de politique), ch. 17 | non étudié ici |

Une note n'est écrite que pour un chapitre lu.

## Le code des exercices

[`research/livre/decision.py`](../../research/livre/decision.py), testé dans
[`tests/test_crypto.py`](../../tests/test_crypto.py).
