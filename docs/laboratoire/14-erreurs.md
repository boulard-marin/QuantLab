# 14. Les erreurs, et ce qu'elles ont changé

[Sommaire](README.md) · précédent : [Le bilan](13-bilan.md) · suivant : [Glossaire et formules](15-glossaire.md)

Une bonne partie des contrôles existe parce que quelque chose a cassé.

## Des calculs faux

| Ce qui s'est passé | Ce qui a changé |
|---|---|
| Le détecteur de fuite annonçait un écart nul sur une vraie fuite | les valeurs absentes sont comparées à part |
| L'erreur-type du Sharpe oubliait le terme $SR^2/2$ | formule complète, intervalles plus larges |
| Année de 252 jours sur un marché ouvert 365 jours : Sharpe sous-estimé de 17 % | la durée de l'année est un paramètre déclaré |
| `écart-type > 0` laissait passer un modèle constant, à cause d'un résidu de calcul de $10^{-21}$ | on teste l'étendue exacte, maximum moins minimum |
| Un index en double transformait 5 lignes en 6 observations | les doublons sont refusés |
| Le rendement futur était programmé trois fois, avec trois conventions | un seul module fait foi |

## Des contrôles qui ne contrôlaient rien

| Ce qui s'est passé | Ce qui a changé |
|---|---|
| Le pare-feu des données était écrit, testé… et branché nulle part | l'exécution d'une expérience passe obligatoirement par lui |
| Quatre seuils essayés comptaient pour un seul essai | le seuil fait partie de l'identité de l'essai |
| Une simulation annonçait 0 % de fausses alertes sans avoir testé | les cas indéfinis sont comptés |
| Des frais nuls étaient acceptés | refus à la construction |
| Le contrôle « modèle neuf à chaque fenêtre » comparait des adresses mémoire, que Python réutilise | un marqueur est porté par l'objet |

Le deuxième est le plus grave. Il permettait de fouiller autant qu'on veut sans que le compteur bouge.

## Des conclusions trop rapides

| Ce qui s'est passé | Ce qui a changé |
|---|---|
| Un résultat « par régime » utilisait des seuils calculés sur le futur | retiré, remplacé par des seuils causaux |
| Une largeur de 19,9 paris, 14,8 en réalité | nouvel estimateur, planchers refaits |
| Un catalogue déclarait vierge un jeu déjà utilisé | la date de première utilisation est enregistrée |
| La bonne performance de la version d'origine était calculée sans frais | les frais font tomber son Sharpe de 0,50 à 0,28 |

## Une fuite évitée de peu

Pour le panneau de trente cryptos, on allait couper les données aux 70 %, comme pour le Bitcoin. Cela
aurait mis neuf mois d'Ether, de Litecoin et des autres **dans la période scellée du Bitcoin**. Or ils
bougent ensemble. L'erreur a été vue en écrivant le plan, avant le téléchargement.

Les fuites peuvent aussi passer par la bande : la taille d'un fichier scellé, le nombre de lignes, la
durée d'un calcul en disent déjà un peu.

## Ce qu'on en retient

1. Un contrôle doit être essayé sur un cas qu'il **doit** refuser.
2. Un outil construit mais non branché donne une fausse sécurité.
3. Le résultat trop parfait est le premier à vérifier.
4. On corrige une erreur à côté du résultat publié, avec sa date. On ne réécrit pas le résultat.
