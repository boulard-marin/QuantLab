# 1. La méthode : s'empêcher de se raconter des histoires

[Sommaire](README.md) · suivant : [Les données](02-donnees.md)

## Le problème

Vingt idées sans aucune valeur, testées au seuil habituel de 5 %, donnent au moins une « découverte »
dans **64 %** des cas : $1 - 0{,}95^{20} = 0{,}64$. Le danger principal n'est donc pas le bug. C'est
d'essayer beaucoup, de garder ce qui plaît et d'oublier le reste.

Le protocole attaque ce problème par cinq règles.

## Règle 1 : une hypothèse commence par un payeur

Avant toute donnée, il faut écrire **qui perd l'argent qu'on espère gagner**, et pourquoi cette
personne continuerait. Un acheteur pressé, un fonds obligé de rééquilibrer, un spéculateur qui paie
pour son levier : ce sont des mécanismes. « La courbe monte souvent après un croisement » n'en est
pas un.

## Règle 2 : tout est scellé avant de regarder

Le protocole entier est écrit avant le test : données, période, indicateur, horizon, frais, mesure
principale, seuils et verdict associé à chaque issue. On en calcule l'empreinte SHA-256. Changer une
virgule change l'empreinte, donc crée une **autre** expérience.

```python
# research/crypto/sceau.py
def empreinte(objet: dict) -> str:
    """SHA-256 d'une forme JSON canonique : même contenu, même empreinte."""
    texte = json.dumps(objet, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()
```

Le verdict n'est pas rédigé après lecture des chiffres. Il est **calculé** par les règles scellées :

```python
# research/crypto/sceau.py
def decider(regles: list[dict], mesures: dict[str, float]) -> str:
    """Applique des règles écrites d'avance ; REJET l'emporte sur INCONCLUSIF.

    Une règle : {"mesure": "ic_borne_basse", "min": 0.0, "si_echec": "REJET"}.
    """
    echecs = {r["si_echec"] for r in regles if not mesures[r["mesure"]] > r["min"]}
    return "REJET" if "REJET" in echecs else "INCONCLUSIF" if echecs else "ACCEPTATION"
```

Trois issues existent. `REJET` : une condition essentielle échoue. `INCONCLUSIF` : la preuve manque.
`ACCEPTATION` : tout passe, et cela n'autorise qu'une chose, un nouveau test sur des données neuves.

## Règle 3 : une part des données reste fermée

La partie la plus récente est séparée **avant** toute lecture, et n'est ouverte qu'une fois. Le code
de recherche n'y a pas accès : il passe par une passerelle qui refuse la demande et consigne le refus.

Une fuite peut aussi être **indirecte**. Les cryptos montent et descendent ensemble : regarder
l'Ether de 2024, c'est déjà deviner le Bitcoin de 2024. La frontière du panneau de trente cryptos a
donc été alignée sur celle du Bitcoin, au 1ᵉʳ décembre 2023, au lieu d'être choisie.

## Règle 4 : chaque essai compte

Un journal en ajout seul enregistre chaque protocole essayé. Chaque ligne contient l'empreinte de la
précédente : retoucher une ligne ancienne casse toute la suite.

```python
# research/crypto/sceau.py
class Journal:
    """Journal en ajout seul : chaque ligne contient l'empreinte de la précédente."""

    def __init__(self) -> None:
        self.lignes: list[dict] = []

    def ajouter(self, essai: dict) -> str:
        precedent = self.lignes[-1]["chaine"] if self.lignes else "0" * 64
        chaine = empreinte({"precedent": precedent, "essai": essai})
        self.lignes.append({"essai": essai, "chaine": chaine})
        return chaine

    def intact(self) -> bool:
        """Détecte une retouche ; NE détecte PAS les dernières lignes supprimées."""
        precedent = "0" * 64
        for ligne in self.lignes:
            if ligne["chaine"] != empreinte({"precedent": precedent, "essai": ligne["essai"]}):
                return False
            precedent = ligne["chaine"]
        return True

    def nombre_d_essais(self) -> int:
        """Protocoles distincts : quatre seuils essayés comptent quatre fois."""
        return len({empreinte(ligne["essai"]) for ligne in self.lignes})
```

Deux détails appris en route :

- **Quatre seuils essayés sont quatre essais.** Une première version ne notait pas le seuil : on
  pouvait en balayer cent sans que le compteur bouge.
- **La chaîne ne protège pas la fin.** Supprimer les dernières lignes laisse un journal cohérent. Un
  test documente cette limite au lieu de la cacher. Il faut un témoin extérieur, comme Git.

## Règle 5 : comparer au bon hasard

Battre zéro ne prouve rien quand le marché monte. Une stratégie investie 66 % du temps gagne déjà
par sa seule présence. Le bon adversaire est un signal **tiré au sort**, aussi souvent investi et
aussi remuant que la stratégie : il touche la même hausse et paie les mêmes frais. La seule
différence restante est le choix des moments.

```python
# research/crypto/hasard.py
def signal_aleatoire_apparie(n: int, exposition: float, rotation: float,
                             rng: np.random.Generator) -> np.ndarray:
    """Chaîne de Markov 0/1 de même exposition `e` et de même rotation `τ`.

    Impossible si τ > 2·min(e, 1−e) : on refuse, plutôt que de rendre un faux témoin.
    """
    if not 0 < exposition < 1:
        raise ValueError("exposition strictement entre 0 et 1")
    if not 0 <= rotation <= 2 * min(exposition, 1 - exposition):
        raise ValueError("aucun signal ne peut avoir cette exposition et cette rotation")
    sortie = rotation / (2 * exposition)
    entree = rotation / (2 * (1 - exposition))
    tirages = rng.random(n)
    s = np.empty(n)
    s[0] = float(rng.random() < exposition)
    for t in range(1, n):
        s[t] = float(tirages[t] >= sortie) if s[t - 1] else float(tirages[t] < entree)
    return s
```

La chaîne de Markov a deux probabilités, entrer et sortir. Avec une exposition $e$ et une rotation
$\tau$ par jour, à l'équilibre :

$$
p_{\text{sortie}} = \frac{\tau}{2e}, \qquad p_{\text{entrée}} = \frac{\tau}{2(1-e)}, \qquad
\tau \le 2\min(e,\thinspace 1-e) .
$$

La dernière condition n'est pas un détail. Si elle est violée, aucun signal de ce type n'existe, et
la fonction refuse au lieu de rendre un faux témoin.

## Ce que cela a donné la première fois

Le premier modèle rejugé avec des règles écrites d'avance prédisait le sens du NASDAQ-100 du lendemain avec
XGBoost.

| Mesure | Valeur | Lecture |
|---|---:|---|
| AUC hors échantillon | 0,4974 | 0,5 = pile ou face |
| Sharpe net | 0,28 | l'indice conservé fait 0,85 |
| Tirages au hasard qui font mieux | 72 % | le modèle est sous la médiane du hasard |
| Sharpe dégonflé, 34 essais connus | 0,118 | il faudrait 0,95 |
| Contrôle positif (signal truqué) | AUC 0,985 | la chaîne de calcul, elle, sait apprendre |

La dernière ligne rend les autres lisibles. On injecte un signal fabriqué : le modèle le retrouve.
L'échec vient donc du marché, pas d'un bug.

> Ces chiffres diffèrent de ceux du [§7 du README](../../README.md#7-le-moteur-xgboost-en-walk-forward) :
> quatre indicateurs au lieu de dix-huit, une autre période, d'autres frais. C'est une expérience
> distincte.
