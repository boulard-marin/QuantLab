# 10. La carte des idées : que vaut-il la peine de tester ?

[Sommaire](README.md) · précédent : [Le momentum entre cryptos](09-momentum.md) · suivant : [Les mondes inventés](11-mondes-inventes.md)

Au lieu de tester cinq nouvelles idées, donc de brûler cinq essais, on a calculé pour chacune le
**requis** : seuil de rentabilité plus plancher de détection. Ce calcul n'utilise que les positions,
jamais les rendements qui suivent. Il ne consomme aucun essai.

![Carte de décidabilité](../figures/22_carte_decidabilite.png)

| Famille | Ce qu'on achète | Rotation par jour | Frais par an | Seuil | **Requis** |
|---|---|---:|---:|---:|---:|
| Illiquidité | les moins faciles à échanger | 0,045 | 2,5 % | 0,0009 | **0,0165** |
| Faible volatilité | les plus calmes | 0,216 | 11,8 % | 0,0045 | **0,0203** |
| Volume anormal | celles dont le volume bondit | 0,495 | 27,1 % | 0,0102 | **0,0246** |
| Momentum (pour repère) | les gagnantes de 21 jours | 0,610 | 33,4 % | 0,0126 | 0,0274 |
| Retournement 7 jours | les perdantes de la semaine | 1,016 | 55,6 % | 0,0209 | **0,0374** |
| Retournement 1 jour | les perdantes de la veille | 2,649 | 145 % | 0,0546 | **0,0708** |

Calculs sur les 1 429 jours de recherche ; la référence est 0,029. Le chapitre précédent portait sur
546 jours plus calmes, d'où un seuil différent pour le momentum. Pour les retournements, le plancher
compte deux essais dans la même famille, au lieu d'un.

## Lecture

- **Le retournement est tué par ses frais.** Celui d'un jour échange 2,65 fois le capital chaque
  jour : 145 % par an avant d'avoir gagné quoi que ce soit.
- **L'illiquidité ne coûte presque rien**, car le classement bouge à peine. Tout son requis vient du
  bruit.
- **Être décidable n'est pas être vrai.** La carte dit quelles questions ont une réponse possible,
  pas laquelle.

## Le prior

Une question décidable mérite encore un mécanisme. La littérature a été lue avant de choisir :

| Famille | État des preuves publiées sur les grandes cryptos |
|---|---|
| Illiquidité | faible : l'effet se confond souvent avec la taille |
| Faible volatilité | contesté : le signe change selon l'étude |
| Volume anormal | contesté : le signe change aussi |
| Retournement | faible : c'est plutôt du momentum chez les grandes |

Faible volatilité puis illiquidité ont été retenues pour l'étape suivante. Elles n'ont pas atteint
le test réel, et le [chapitre 11](11-mondes-inventes.md) dit pourquoi.
