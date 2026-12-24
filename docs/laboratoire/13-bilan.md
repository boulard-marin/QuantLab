# 13. Le bilan : qu'est devenue chaque hypothèse ?

[Sommaire](README.md) · précédent : [Le portage des perpétuels](12-portage.md) · suivant : [Les erreurs](14-erreurs.md)

## Les hypothèses

| Hypothèse | Marché | Issue | Raison principale |
|---|---|---|---|
| XGBoost prédit le sens du lendemain | NASDAQ-100 | **rejetée** | AUC 0,497 ; 72 % des hasards font mieux |
| Le momentum annuel annonce le mois suivant | NASDAQ-100 | **rejetée** | $t$ = 0,34 une fois le chevauchement corrigé |
| Des arbres battent une droite | Bitcoin | **rejetée** | la droite se trompe moins |
| Les gagnantes de 21 jours continuent | 28 cryptos | **rejetée** | IC −0,015 ; net −7,64 points de base par jour |
| La même, détenue sept jours | 28 cryptos | abandonnée avant test | requis hors de portée, prior effondré |
| Les cryptos calmes font mieux | 28 cryptos | arrêtée avant test | la procédure échoue sur des mondes vides |
| Les cryptos peu liquides font mieux | 28 cryptos | arrêtée avant test | idem, jusqu'à 18 % de fausses découvertes |
| Le retournement à 1 ou 7 jours | 28 cryptos | écarté | les frais |
| Le portage dépasse encore son coupon | 28 perpétuels | indécidable | 1 055 jours valent 19 observations |

La liste n'est pas complète : elle ne contient que ce qui est terminé et publiable.

## Un arrêt est un résultat

Chaque arrêt est daté, motivé, et accompagné de conditions de réouverture écrites d'avance : des
données nouvelles, une procédure qui passe la calibration, ou un mécanisme plus fort. « Je n'ai plus
envie » et « je suis sûr que ça marche » n'en font pas partie.

## Quatre filtres pour la suite

Toute idée passe désormais ces questions, dans cet ordre, du moins cher au plus cher :

1. **Le payeur.** Qui perd cet argent, et pourquoi continuera-t-il ?
2. **La barrière.** Pourquoi les professionnels ne l'ont-ils pas déjà pris ?
3. **La preuve.** Les données peuvent-elles trancher en un temps raisonnable ?
4. **L'exécution.** Reste-t-il quelque chose après les frais réels, au prix réellement obtenu ?

## Ce qui est acquis

- Un protocole qui dit non, y compris à des idées qui plaisaient.
- Un moyen de savoir **avant** le test si la question a une réponse possible.
- Un panneau de cryptos qui garde ses morts.
- Des outils vérifiés : plus de 1 300 tests automatiques dans la version complète, dont une
  sélection est publiée ici.

## Ce qui ne l'est pas

Aucun avantage démontré sur le marché. Aucun ordre réel passé. Un compte de démonstration et un
[carnet papier](https://boulard-marin.github.io/QuantLab/) servent à mesurer l'écart entre le calcul
et l'exécution, pas à prouver une performance.
