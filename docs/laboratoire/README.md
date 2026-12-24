# Le laboratoire crypto — tout ce qui a été fait, chapitre par chapitre

Le [README principal](../../README.md) raconte le premier programme : un seul indice, le
NASDAQ-100, et un modèle XGBoost. Ce dossier raconte le second : le Bitcoin d'abord, puis un
panneau de **trente cryptomonnaies**, avec un protocole beaucoup plus strict.

Le résultat tient en une phrase : **aucune des idées testées n'a passé tous les contrôles**. Le
travail a surtout servi à savoir *pourquoi*, et à reconnaître d'avance une question à laquelle les
données ne peuvent pas répondre.

## Lire dans l'ordre

| # | Chapitre | La question |
|---|---|---|
| 1 | [La méthode](01-methode.md) | Comment s'empêcher de se raconter des histoires ? |
| 2 | [Les données](02-donnees.md) | D'où viennent les prix, et que vaut leur passé ? |
| 3 | [Les trente cryptos](03-trente-cryptos.md) | Comment choisir les actifs sans connaître les gagnants ? |
| 4 | [Ne pas lire l'avenir](04-causalite.md) | Un indicateur triche-t-il sans qu'on le voie ? |
| 5 | [Mesurer l'incertitude](05-statistiques.md) | Un chiffre est-il réel ou est-ce du bruit ? |
| 6 | [Les frais](06-frais.md) | Quelle prévision minimale paie ses propres coûts ? |
| 7 | [Ce qu'on peut trancher](07-decidabilite.md) | Combien de données faut-il pour conclure ? |
| 8 | [La largeur](08-largeur.md) | Trente actifs, combien de paris différents ? |
| 9 | [Le momentum entre cryptos](09-momentum.md) | Les gagnantes d'hier gagnent-elles demain ? |
| 10 | [La carte des idées](10-carte-des-idees.md) | Quelles familles valent un test ? |
| 11 | [Les mondes inventés](11-mondes-inventes.md) | Notre test sait-il dire « il n'y a rien » ? |
| 12 | [Le portage des perpétuels](12-portage.md) | Une prime connue de tous existe-t-elle encore ? |
| 13 | [Le bilan](13-bilan.md) | Qu'est devenue chaque hypothèse ? |
| 14 | [Les erreurs](14-erreurs.md) | Qu'est-ce qui a cassé, et qu'en a-t-on tiré ? |
| 15 | [Glossaire et formules](15-glossaire.md) | Que veut dire ce mot ? |

Les notes de lecture du livre de référence sont dans [`docs/livre/`](../livre/README.md).

## Le chemin suivi

```mermaid
flowchart LR
  A[Une idée] --> B{Qui paie,<br/>et pourquoi ?}
  B -- personne --> X[Écartée]
  B -- mécanisme clair --> C{Les frais laissent-ils<br/>quelque chose ?}
  C -- non --> X
  C -- oui --> D{Assez de données<br/>pour trancher ?}
  D -- non --> Y[Indécidable :<br/>on arrête]
  D -- oui --> E{Le test tient-il sur<br/>des mondes vides ?}
  E -- non --> Y
  E -- oui --> F[Protocole scellé]
  F --> G[Une seule exécution]
  G --> H[Verdict écrit d'avance]
```

## Le code

Les versions courtes et lisibles des outils sont dans [`research/crypto/`](../../research/crypto/).
Elles se testent sans aucune donnée de marché :

```bash
python -m pytest tests/test_crypto.py
python -m research.crypto.figures      # redessine les figures 18 à 24
```

Un test vérifie que chaque extrait de code de ces pages est identique au fichier d'où il vient, et
un autre que la plupart des formules redonnent les chiffres annoncés.

## Ce qui n'est pas ici

Ce dossier présente les méthodes et des résultats **terminés**. Il n'est pas exhaustif : certaines
recherches restent privées, en particulier les règles suivies par le carnet papier. Les données
brutes ne sont pas redistribuées, et les mesures faites sur les vraies données
([`chiffres.json`](../../research/crypto/chiffres.json)) ne peuvent donc pas être recalculées
depuis ce dépôt seul.
