# 2. Les données : d'où viennent les prix, et que vaut leur passé ?

[Sommaire](README.md) · précédent : [La méthode](01-methode.md) · suivant : [Les trente cryptos](03-trente-cryptos.md)

## Les séries utilisées

| Jeu | Contenu | Période de recherche | Taille |
|---|---|---|---:|
| NASDAQ-100 | indice quotidien, Yahoo Finance | 2000 → 2026 | 6 684 séances |
| Bitcoin | BTC/USDT au comptant, Binance, quotidien | 2017-08-17 → 2023-11-30 | 2 297 jours |
| Panneau crypto | 30 paires USDT au comptant, Binance, quotidien | 2020-01-01 → 2023-11-30 | jusqu'à 1 429 rendements par paire |
| Perpétuels | 28 contrats, prix et financement toutes les 8 h | 2019-12-31 → 2023-11-30 | 1 430 jours |

Pour les jeux crypto, tout ce qui suit le 30 novembre 2023 a été séparé avant lecture.

## Un choix écrit avant le téléchargement

Pour les jeux crypto, un document fixe **avant** la première requête : la source, la paire, la
fréquence, les dates, la frontière, les frais et la règle de décision. Sinon, impossible de prouver
que la série n'a pas été retenue parce qu'elle donnait de bons résultats.

Quelques conventions décidées à ce moment-là :

| Convention | Valeur | Raison |
|---|---|---|
| Fuseau | UTC | l'horloge de la place |
| Année | 365 jours | la crypto ne ferme pas ; à 252 jours, le Sharpe est sous-estimé de 17 % |
| Commission | 0,10 % par côté | tarif preneur standard au comptant |
| Glissement | 0,05 % par côté | hypothèse prudente |
| Révision des frais | à la hausse seulement | les baisser après coup serait de la triche |

## « Le fichier est intact » ne veut pas dire « le passé est vrai »

Une empreinte SHA-256 prouve que le fichier n'a pas changé **depuis qu'on l'a téléchargé**. Elle ne
dit rien des corrections faites avant par le fournisseur. Yahoo recalcule l'historique à chaque
dividende ; Binance prévient que ses archives peuvent être mises à jour.

La provenance n'est donc pas un oui ou un non, mais **huit questions séparées** :

| Question | Peut-on y répondre ? |
|---|---|
| Le fichier lu est-il celui de l'empreinte ? | oui, par calcul |
| Sait-on d'où il vient, par quel appel, quand ? | oui, par le manifeste |
| L'ajustement des prix est-il connu ? | déclaré par la source, pas vérifiable |
| La source réécrit-elle son passé ? | parfois oui, elle le dit elle-même |
| Ces valeurs étaient-elles celles affichées à l'époque ? | non, faute de copies datées |
| Garde-t-on nous-mêmes des copies datées ? | oui, depuis la première collecte |
| Verrait-on une correction ? | oui, en comparant deux copies |
| Le choix du jeu a-t-il utilisé des résultats futurs ? | aucun mécanisme ne le prouve |

Une règle gouverne ce tableau : **l'absence de preuve n'est jamais comptée comme une preuve**.

## Les copies datées

Chaque collecte conserve les réponses brutes de la source. Une seconde collecte du Bitcoin, 47 jours
après la première, a rendu un historique identique au bit près. C'est rassurant sur 47 jours et cela
ne prouve rien pour les années d'avant.

Un piège technique est apparu ici. La lecture rapide d'un CSV par pandas arrondit parfois le dernier
bit d'un nombre. L'empreinte du fichier produit changeait alors sans qu'aucune donnée ait changé. Il
a fallu imposer une lecture exacte (`float_precision="round_trip"`).

## Contaminer un jeu de données

Un jeu déjà regardé ne redevient jamais neuf. Trois degrés sont suivis pour chaque série :

1. **vierge** : aucune mesure ;
2. **observé** : une statistique descriptive a été calculée, il faut la déclarer ;
3. **brûlé** : des hypothèses y ont été testées, aucune découverte n'y sera pleinement crédible.

Le NASDAQ-100 est brûlé depuis longtemps. C'est la raison du passage à la crypto.
