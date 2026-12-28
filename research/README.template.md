<!--
  FICHIER SOURCE DU README. Ne pas éditer README.md à la main :
  modifier ce gabarit puis lancer `python -m research.build_readme`.
  Chaque emplacement « chemin|format » entre doubles accolades est lu dans research/results/results.json,
  produit par `python -m research.run_all`.
-->

# QuantLab — un laboratoire de recherche quantitative : NASDAQ-100 et trente cryptomonnaies

> **La question.** Peut-on prévoir le rendement de demain du NASDAQ-100 avec
> des indicateurs techniques et un modèle d'apprentissage automatique ? Et si
> un backtest dit « oui », comment savoir s'il dit vrai ?
>
> Ce dépôt répond en neuf étapes, du pile-ou-face au mouvement brownien, de
> l'arbre de probabilités au Sharpe dégonflé. **Chaque chiffre et chaque
> figure des §1 à §10 sont produits par le code du dépôt** (`research/`),
> avec une graine fixe et des données identifiées par leur empreinte SHA-256.
>
> Un **second programme** ([§11](#11-second-programme--trente-cryptomonnaies)) reprend la question
> sur le Bitcoin puis sur **trente cryptomonnaies**, avec un protocole scellé d'avance. Il est
> raconté en [quinze chapitres](docs/laboratoire/README.md), avec le code des méthodes et des
> [notes de lecture](docs/livre/README.md) sur le livre qui a servi de point de départ.

![Python](https://img.shields.io/badge/Python-{{environment/python}}-2a78d6)
![XGBoost](https://img.shields.io/badge/XGBoost-{{environment/xgboost}}-eb6834)
![Reproductible](https://img.shields.io/badge/graine-{{environment/seed}}-1baf7a)
![Tests](https://img.shields.io/badge/tests-pytest-eda100)

---

## Résumé en trente secondes

| # | Question | Réponse mesurée | Où |
|---|---|---|---|
| 1 | Les rendements quotidiens sont-ils gaussiens ? | Non : kurtosis en excès **{{c1/describe/excess_kurtosis|.1f fr}}**, **{{c1/describe/n_abs_z_gt4}}** jours au-delà de 4 σ contre **{{c1/describe/expected_abs_z_gt4_normal|.2f fr}}** attendus | [§2](#2-observer-avant-de-modéliser) |
| 2 | Le marché a-t-il une mémoire ? | Celle du **risque**, pas celle de la direction : ρ̂₁(\|r\|) = **{{c3/acf_abs_lag1|.2f fr}}**, ρ̂₁(r) = **{{c3/acf_r_lag1|.3f fr}}** | [§4](#4-la-mémoire-du-marché--le-risque-oui-la-direction-presque-pas) |
| 3 | Demain dépend-il d'aujourd'hui ? | À peine : P(H\|H) = {{c4/p_up_given_up|.3f fr}} contre P(H\|B) = {{c4/p_up_given_down|.3f fr}} (χ², p = {{c4/chi2_sign_p|.3f fr}}) | [§5](#5-arbres-de-probabilités-et-chaînes-de-markov) |
| 4 | Les 18 indicateurs informent-ils ? | Aucun IC ne dépasse **{{c6/max_abs_ic/Hold-out|.3f fr}}** sur le hold-out ; {{c6/n_sign_flips}} sur 18 changent de signe | [§6](#6-les-indicateurs-portent-ils-de-linformation-) |
| 5 | Le modèle V2 bat-il le Buy & Hold sur le hold-out ? | Sharpe net **{{c7/table/XGBoost V2 (18 indicateurs, tuné)/sharpe|.2f fr}}** contre **{{c7/table/Buy & Hold ^NDX/sharpe|.2f fr}}** ; IC 95 % de l'écart [{{c8/delta_sharpe_ci95/0|+.2f fr}} ; {{c8/delta_sharpe_ci95/1|+.2f fr}}] | [§7](#7-le-moteur-xgboost-en-walk-forward), [§8](#8-inférence--le-résultat-est-il-réel-) |
| 6 | Après le gel du modèle, sur des données jamais vues ? | {{c9/n_days}} séances : V2 **{{c9/v2/total_return|+.1%}}**, Buy & Hold **{{c9/bh/total_return|+.1%}}** — non concluant par construction | [§9](#9-le-seul-vrai-hors-échantillon--après-le-gel) |
| 7 | Quelle taille de position ? | Kelly/Merton π\* = **{{c5/merton/pi_star|.2f fr}}**, mais son IC 95 % va de {{c5/merton/pi_star_ci/0|.2f fr}} à {{c5/merton/pi_star_ci/1|.2f fr}} | [§10](#10-dimensionner--martingale-kelly-et-merton) |

| 8 | Les cryptos gagnantes continuent-elles de gagner ? | Non : IC {{crypto/momentum_transversal/ic|.3f fr}}, net **{{crypto/momentum_transversal/net_pb|.2f fr}}** points de base par jour après frais | [§11](#11-second-programme--trente-cryptomonnaies) |
| 9 | Trente cryptos, combien de paris ? | **{{crypto/panneau/largeur_commune|.1f fr}}** si l'on parie sur le marché, {{crypto/panneau/largeur_specifique_prudente|.0f}} à {{crypto/panneau/largeur_specifique|.0f}} si on les compare entre elles | [§11](#11-second-programme--trente-cryptomonnaies) |

**Conclusion honnête.** Le marché est presque une martingale pour la
direction et franchement prévisible pour la volatilité. Le modèle XGBoost
de l'audit 2026-08 bat nettement un timing aléatoire de même exposition
(p = {{c8/random_timing/p_value|.3f fr}}) et son Sharpe survit à la correction pour 33 essais —
mais il **ne se distingue pas statistiquement du Buy & Hold**, il ne prédit
pas la direction (AUC {{c7/audit_view/v2/auc|.3f fr}}, IC contenant 0,5), et son avantage
semble venir de ce qu'il **se retire quand la volatilité monte**. Le dépôt
documente *pourquoi*, et ce qu'il faudrait pour trancher.

---

## Trades simulés et carnet papier

[![Vitrine de démonstration](docs/figures/vitrine.png)](https://boulard-marin.github.io/QuantLab/)

**[Ouvrir la vitrine interactive](https://boulard-marin.github.io/QuantLab/)** : une seule
page HTML, en lecture seule, construite depuis les fichiers CSV de `reports/`.

- **Compte de démonstration** : 100 000 € fictifs sur MetaTrader 5 depuis le 15 décembre 2026. Les
  ordres du carnet y sont passés par un robot. L'écart avec le carnet mesure le coût de l'exécution.
- **Carnet papier** : 40 000 € **fictifs**, suivis en direct. Les stratégies viennent d'un projet
  privé ; aucune n'est validée. Avant chaque entrée, seule l'**empreinte SHA-256** de l'annonce est
  publiée ; le résultat suit à la clôture, gagnant ou perdant. L'historique Git sert de témoin
  (messages de commit nettoyés le 24 décembre 2026 ; dates et contenus inchangés).
- **Simulations** : chaque trade simulé des stratégies des
  [§7](#7-le-moteur-xgboost-en-walk-forward) et
  [§9](#9-le-seul-vrai-hors-échantillon--après-le-gel), sous un nom de code, frais compris, toujours
  comparé à l'indice conservé.

Aucun ordre réel n'a été passé. La page n'appelle aucun serveur et n'exécute que son propre script,
désigné par son empreinte. Elle se reconstruit par `python -m research.build_dashboard`, et les
trades simulés par `python -m research.build_trades`. Ses onglets « Nasdaq-100 », « 30 cryptos » et
« Méthode » résument les deux programmes ; les séries du Nasdaq viennent de `python -m research.build_marches`.

---

## Sommaire

0. [Reproduire chaque chiffre](#0-reproduire-chaque-chiffre)
1. [Hypothèse initiale](#1-hypothèse-initiale--le-marché-est-il-une-martingale-)
2. [Observer avant de modéliser](#2-observer-avant-de-modéliser)
3. [Le modèle de référence : du pile-ou-face au mouvement brownien](#3-le-modèle-de-référence--du-pile-ou-face-au-mouvement-brownien)
4. [La mémoire du marché](#4-la-mémoire-du-marché--le-risque-oui-la-direction-presque-pas)
5. [Arbres de probabilités et chaînes de Markov](#5-arbres-de-probabilités-et-chaînes-de-markov)
6. [Les indicateurs portent-ils de l'information ?](#6-les-indicateurs-portent-ils-de-linformation-)
7. [Le moteur XGBoost en walk-forward](#7-le-moteur-xgboost-en-walk-forward)
8. [Inférence : le résultat est-il réel ?](#8-inférence--le-résultat-est-il-réel-)
9. [Le seul vrai hors-échantillon : après le gel](#9-le-seul-vrai-hors-échantillon--après-le-gel)
10. [Dimensionner : martingale, Kelly et Merton](#10-dimensionner--martingale-kelly-et-merton)
11. [Second programme : trente cryptomonnaies](#11-second-programme--trente-cryptomonnaies) · [les quinze chapitres](docs/laboratoire/README.md)
12. [Limites](#12-limites)
13. [Conclusions et suite](#13-conclusions-et-suite)
14. [Architecture du dépôt](#14-architecture-du-dépôt) · [Références](#références) · [Notes sur le livre](docs/livre/README.md)

---

## 0. Reproduire chaque chiffre

Il faut Git et Python 3.12. Dans PowerShell, une ligne à la fois :

```powershell
git clone https://github.com/boulard-marin/QuantLab.git
cd QuantLab
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python src/data/download_nasdaq100.py    # prix du ^NDX jusqu'au 2026-07-31
venv\Scripts\python -m research.run_all               # 16 figures + results.json (dix à quinze minutes)
venv\Scripts\python -m research.build_readme          # réinjecte les chiffres dans ce README
venv\Scripts\python -m research.crypto.figures        # figures 18 à 24, sans donnée à télécharger
venv\Scripts\python -m pytest                         # tests des formules et des documents
```

Les figures arrivent dans `docs/figures/`, les chiffres dans `research/results/results.json`.
Seul le [§9](#9-le-seul-vrai-hors-échantillon--après-le-gel) ne se rejoue pas : il utilise le modèle figé, qui n'est
pas versionné. Ses chiffres publiés sont alors conservés tels quels.

| Élément | Valeur |
|---|---|
| Instantané d'audit ^NDX | `{{data/audit/file}}`, {{data/audit/first}} → {{data/audit/last}}, {{data/audit/n_rows}} lignes |
| SHA-256 attendu | `{{data/audit/sha256}}` (conforme : **{{data/audit/sha256_matches_reference}}**) |
| Instantané frais (post-gel) | `{{data/fresh/file}}`, jusqu'au {{data/fresh/last}} ; écart max. avec l'audit sur les {{data/fresh/n_overlap}} dates communes : {{data/fresh/max_rel_diff_vs_audit_on_overlap|.1e}} |
| Taux sans risque | ^IRX (T-bill 13 semaines), `{{data/fresh/irx_file}}` |
| Environnement | Python {{environment/python}}, NumPy {{environment/numpy}}, pandas {{environment/pandas}}, SciPy {{environment/scipy}}, Matplotlib {{environment/matplotlib}}, XGBoost {{environment/xgboost}} |
| Graine | `{{environment/seed}}` (la date du gel du modèle : rien n'a été « choisi » après coup) |

Les données Yahoo Finance ne sont pas redistribuées (`data/raw/` est ignoré
par Git) : on versionne leur **empreinte**, et `run_all` signale tout écart.
Un téléchargement ultérieur peut différer légèrement (révisions du
fournisseur) ; les conclusions qualitatives ne devraient pas en dépendre,
les décimales si.

---

## 1. Hypothèse initiale : le marché est-il une martingale ?

L'hypothèse nulle de tout le laboratoire est la plus sévère possible : le
log-prix $X_t = \log S_t$ est une **marche aléatoire à dérive constante** —
une martingale une fois la dérive $m$ retirée :

$$
\mathbb{E}\left[\thinspace r_{t+1} \mid \mathcal{F}_t\thinspace \right] = m, \qquad r_{t+1} = X_{t+1} - X_t ,
$$

où $\mathcal{F}_t$ est toute l'information disponible à la clôture du jour $t$.
Si c'est vrai, **aucun** indicateur calculé à partir du passé ne peut prévoir
la direction de demain mieux que la constante $m$. Un algorithme de trading
n'a de valeur que s'il réfute cette hypothèse — et la réfutation doit
survivre aux coûts, au hasard et au nombre d'essais.

Cette hypothèse se teste de plusieurs façons, qui structurent la suite :

| Conséquence de H₀ | Test | Section |
|---|---|---|
| distribution des incréments sans mémoire | autocorrélations, Ljung-Box | §4 |
| variance proportionnelle à l'horizon | ratio de variance de Lo-MacKinlay | §4 |
| état de demain indépendant d'aujourd'hui | arbre de probabilités, χ² | §5 |
| indicateurs sans pouvoir prédictif | coefficient d'information | §6 |
| un modèle entraîné ne bat pas le hasard | walk-forward + inférence | §7–9 |
| SL/TP n'altère pas l'espérance | théorème d'arrêt | §10 |

---

## 2. Observer avant de modéliser

![Prix et drawdown](docs/figures/01_prix_drawdown.png)

Sur {{c1/describe/n}} séances, le NASDAQ-100 a rapporté un log-rendement moyen
de **{{c1/describe/mean_ann|.1%}} par an** pour une volatilité de
**{{c1/describe/vol_ann|.1%}}**. Ce rendement s'est payé d'une chute de
**{{c1/max_dd|.1%}}** entre le pic du {{c1/max_dd_peak}} et le creux du
{{c1/max_dd_trough}} — et il a fallu attendre le **{{c1/max_dd_recovery}}**
pour revoir le plus haut. Quinze ans sous l'eau : c'est le premier fait
qu'une stratégie doit regarder en face.

![Distribution des rendements](docs/figures/02_distribution.png)

| Statistique (log-rendements quotidiens) | Valeur | Sous une loi normale |
|---|---:|---:|
| Asymétrie | {{c1/describe/skew|.3f fr}} | 0 |
| Kurtosis en excès | **{{c1/describe/excess_kurtosis|.2f fr}}** | 0 |
| Pire / meilleure séance | {{c1/describe/min|.1%}} / {{c1/describe/max|+.1%}} | — |
| Séances au-delà de 4 σ | **{{c1/describe/n_abs_z_gt4}}** | {{c1/describe/expected_abs_z_gt4_normal|.2f fr}} |
| Jarque-Bera | {{c1/describe/jarque_bera|,.0f fr}} | ≈ χ²(2) |

**Lecture.** La statistique de Jarque-Bera
$JB = \tfrac{n}{6}\left(S^2 + \tfrac{(K-3)^2}{4}\right)$ rejette la normalité
sans appel. Les queues sont environ cent fois plus peuplées que ne le prédit
la loi normale : tout calcul de risque fondé sur $\sigma$ seul sous-estime les
crashs. Le QQ-plot en S en est la signature visuelle.

---

## 3. Le modèle de référence : du pile-ou-face au mouvement brownien

Avant de chercher un signal, il faut savoir à quoi ressemble **l'absence**
de signal. Le modèle nul classique est le mouvement brownien géométrique
(GBM). On le construit ici pas à pas, en suivant l'annexe C de
*Foundations of Reinforcement Learning with Applications in Finance*
(Rao & Jelvis, 2023), le livre de mathématiques qui sert de référence au
laboratoire.

**Étape 1 — la marche aléatoire (annexe C.1).** $Z_{t+1} = Z_t + Y_t$ avec
$\mathbb{P}[Y_t = \pm 1] = \tfrac12$. Ses incréments sont indépendants, de
moyenne nulle (propriété de **martingale**) et de variance égale au nombre de
pas. Surtout, sa **variation quadratique** $\sum (Z_{j+1}-Z_j)^2 = t$ est
*certaine* : il n'y a pas d'espérance dans cette égalité.

**Étape 2 — le brownien comme marche renormalisée (C.2).** On accélère le
temps d'un facteur $`n`$ et on réduit les pas de $`\sqrt n`$ :
$`z^{(n)}_t = Z_{nt}/\sqrt{n}`$. Quand $`n \to \infty`$, le théorème central
limite donne $`z_t \mid z_s \sim \mathcal{N}(z_s,\thinspace t-s)`$ et la règle
infinitésimale $`(dz_t)^2 = dt`$.

![Marche aléatoire et variation quadratique](docs/figures/03_marche_aleatoire_brownien.png)

À droite, l'expérience décisive : pour un GBM, la variance cumulée
$\sum r^2$ devrait suivre la droite $\sigma^2 t$. Celle du NASDAQ-100 avance
**par sauts** — 2000-2002, 2008, mars 2020. Le marché n'a pas une horloge
constante : la volatilité elle-même est aléatoire. On y reviendra au §4.

**Étape 3 — le lemme d'Itô (C.6, éq. C.1).** Pour $dY_t = \mu_t\thinspace dt + \sigma_t\thinspace dz_t$
et $f$ deux fois dérivable,

$$
df(t, Y_t) = \left(\frac{\partial f}{\partial t} + \mu_t \frac{\partial f}{\partial Y} + \frac{\sigma_t^2}{2}\frac{\partial^2 f}{\partial Y^2}\right)dt + \sigma_t \frac{\partial f}{\partial Y}\thinspace dz_t .
$$

**Étape 4 — le GBM (C.7).** Avec $dS_t = \mu S_t\thinspace dt + \sigma S_t\thinspace dz_t$ et
$f = \log S$, Itô donne $d\log S_t = (\mu - \tfrac{\sigma^2}{2})\thinspace dt + \sigma\thinspace dz_t$,
d'où

$$
\log S_T \sim \mathcal{N}\left(\log S_0 + (\mu - \tfrac{\sigma^2}{2})T,\thickspace \sigma^2 T\right),
\qquad \mathbb{E}[S_T] = S_0 e^{\mu T},
\qquad \mathrm{Var}[S_T] = S_0^2 e^{2\mu T}\left(e^{\sigma^2 T}-1\right).
$$

Le terme $-\sigma^2/2$ est le **frein de volatilité** : avec
$\sigma$ = {{c2/sigma|.1%}}, il retranche **{{c2/vol_drag|.1%}} par an** au
rendement *médian* sans toucher au rendement *moyen*
(μ = {{c2/mu_arith|.1%}} contre μ − σ²/2 = {{c2/mu_log|.1%}}).

**Vérification Monte-Carlo** ({{c2/gbm_moments_check/n_paths|,d fr}} trajectoires, horizon 1 an) :

| Moment de $S_T/S_0$ | Formule (annexe C.7) | Simulation |
|---|---:|---:|
| Espérance $e^{\mu T}$ | {{c2/gbm_moments_check/E_ST_theory|.4f fr}} | {{c2/gbm_moments_check/E_ST_mc|.4f fr}} |
| Médiane $e^{(\mu-\sigma^2/2)T}$ | {{c2/gbm_moments_check/median_ST_theory|.4f fr}} | {{c2/gbm_moments_check/median_ST_mc|.4f fr}} |
| Variance | {{c2/gbm_moments_check/Var_ST_theory|.4f fr}} | {{c2/gbm_moments_check/Var_ST_mc|.4f fr}} |

### Trois mondes simulés contre la réalité

![Trois mondes](docs/figures/04_trois_mondes.png)

On simule {{c2/n_sims|,d fr}} histoires de 26 ans dans trois mondes de plus en plus réalistes :
un GBM (normal, σ constant), un bootstrap i.i.d. des vrais rendements (queues
épaisses, sans mémoire), un bootstrap **par blocs** de 63 jours (queues
épaisses *et* grappes de volatilité).

| Monde | Drawdown max. médian | P(drawdown ≤ réel {{c2/real_mdd|.0%}}) | P(pire année ≤ réelle {{c2/real_worst_year|.0%}}) |
|---|---:|---:|---:|
| GBM | {{c2/worlds/GBM (normal, σ constant)/mdd_median|.0%}} | {{c2/worlds/GBM (normal, σ constant)/p_mdd_le_real|.1%}} | {{c2/worlds/GBM (normal, σ constant)/p_worst_year_le_real|.2%}} |
| Bootstrap i.i.d. | {{c2/worlds/Bootstrap i.i.d./mdd_median|.0%}} | {{c2/worlds/Bootstrap i.i.d./p_mdd_le_real|.1%}} | {{c2/worlds/Bootstrap i.i.d./p_worst_year_le_real|.2%}} |
| Bootstrap par blocs | {{c2/worlds/Bootstrap par blocs (63 j)/mdd_median|.0%}} | {{c2/worlds/Bootstrap par blocs (63 j)/p_mdd_le_real|.1%}} | {{c2/worlds/Bootstrap par blocs (63 j)/p_worst_year_le_real|.2%}} |

**Ce que l'expérience enseigne.** Sur 26 ans, le drawdown maximal dépend
surtout de σ : les trois mondes donnent la même distribution. Mais la **pire
année** réelle est quasi impossible sans mémoire de la volatilité
(GBM : {{c2/worlds/GBM (normal, σ constant)/p_worst_year_le_real|.2%}} des simulations) et redevient plausible
quand on conserve les grappes ({{c2/worlds/Bootstrap par blocs (63 j)/p_worst_year_le_real|.1%}}). Le
risque de court terme vit dans la dépendance temporelle de σ, pas dans la
forme de la loi. À gauche, la trajectoire réelle passe sous le 5ᵉ centile du
GBM pendant {{c2/frac_days_below_gbm_p05|.0%}} des séances : 2000-2003 est
un événement extrême pour ce modèle.

---

## 4. La mémoire du marché : le risque oui, la direction presque pas

![Autocorrélations et volatilité](docs/figures/05_memoire_volatilite.png)

L'autocorrélation empirique $\hat\rho(k) = \sum_t (x_t-\bar x)(x_{t-k}-\bar x) / \sum_t (x_t-\bar x)^2$
est comparée à la bande $\pm 1{,}96/\sqrt n$ = ±{{c3/band|.3f fr}} du bruit blanc.

- **Rendements** : {{c3/n_acf_r_outside_band}} décalages sur 100 sortent de la bande
  (5 attendus par hasard), et le premier, ρ̂₁ = **{{c3/acf_r_lag1|.3f fr}}**, est
  négatif. Ljung-Box(10) rejette l'absence d'autocorrélation
  (Q = {{c3/ljung_box_r/Q|.0f}}), mais l'effet est minuscule : un ρ de
  {{c3/acf_r_lag1|.3f fr}} n'explique que ρ² ≈ 0,6 % de la variance de demain.
- **Rendements absolus** : **{{c3/n_acf_abs_outside_band}} décalages sur 100** sont
  significatifs, ρ̂₁ = {{c3/acf_abs_lag1|.2f fr}} et encore {{c3/acf_abs_lag100|.2f fr}} à
  100 jours. Ljung-Box sur r² : Q = {{c3/ljung_box_r2/Q|,.0f fr}}. C'est le fait stylisé
  le plus robuste de la finance : la **volatilité se regroupe** (Cont, 2001).

![Ratio de variance](docs/figures/06_ratio_variance.png)

**Ratio de variance (Lo & MacKinlay, 1988).** Sous la marche aléatoire, la
variance croît linéairement avec l'horizon :

$$
VR(q) = \frac{\mathrm{Var}(r_t + \dots + r_{t-q+1})}{q\thinspace \mathrm{Var}(r_t)} = 1 + 2\sum_{k=1}^{q-1}\left(1-\frac{k}{q}\right)\rho(k) .
$$

Mesuré : VR(2) = {{c3/variance_ratio/2/vr|.3f fr}} (z = {{c3/variance_ratio/2/z|.2f fr}}),
VR(10) = {{c3/variance_ratio/10/vr|.3f fr}} (z = {{c3/variance_ratio/10/z|.2f fr}}),
VR(252) = {{c3/variance_ratio/252/vr|.3f fr}} (z = {{c3/variance_ratio/252/z|.2f fr}}).
Le NASDAQ-100 présente un **léger retour à la moyenne** de court terme,
significatif jusqu'à un mois avec la statistique $`z^\star `$ robuste aux grappes de
volatilité, et qui s'efface à un an. Les sous-périodes divergent aux longs
horizons (où l'estimateur est aussi le plus biaisé) : le phénomène n'est pas
stable, ce qui est une mise en garde pour tout modèle qui s'en nourrirait.

---

## 5. Arbres de probabilités et chaînes de Markov

Rao & Jelvis (§3.2) introduisent la propriété de Markov par des exemples de
prix : l'état suivant ne dépend que de l'état courant,
$\mathbb{P}[S_{t+1} \mid S_t, S_{t-1}, \dots, S_0] = \mathbb{P}[S_{t+1} \mid S_t]$
(définition 3.3.1). Testons-la sur l'objet le plus simple : la couleur de la
journée, hausse (H) ou baisse (B).

![Arbre de probabilités](docs/figures/07_arbre_probabilites.png)

L'arbre se lit comme au lycée : la probabilité d'un chemin est le produit des
probabilités de ses branches, $\mathbb{P}(H \to H) = \mathbb{P}(H)\thinspace \mathbb{P}(H \mid H)$.
Si les jours étaient indépendants, chaque feuille vaudrait le produit des
marginales — c'est la ligne « si indépendant ». Les écarts sont de l'ordre de
0,006 : le test du χ² donne p = {{c4/chi2_sign_p|.3f fr}}, à la frontière exacte
du seuil de 5 %. Le seul indice d'une mémoire va dans le sens du §4 :
après deux baisses, P(H) = {{c4/p_up_given_downdown|.3f fr}} ; après deux
hausses, {{c4/p_up_given_upup|.3f fr}}. Un petit rebond, pas une tendance.

**Changer d'état pour trouver une chaîne qui a de la mémoire.** Prenons comme
état le **régime de volatilité** d'un mois (blocs disjoints de
{{c4/regimes/block_days}} séances, pour éviter que des fenêtres chevauchantes
ne fabriquent artificiellement de la persistance).

![Régimes de volatilité](docs/figures/08_regimes_markov.png)

- La matrice de transition $P$ est très loin de l'indépendance
  (χ² = {{c4/regimes/chi2|.0f}}, p = {{c4/regimes/chi2_p|.1e}}) : un mois agité est
  suivi d'un mois agité avec probabilité **{{c4/regimes/P/2/2|.2f fr}}**, et
  presque jamais d'un mois calme ({{c4/regimes/P/2/0|.2f fr}}).
- Durée moyenne d'un régime : $1/(1-P_{ii})$, soit
  {{c4/regimes/expected_duration_blocks/2|.1f fr}} mois pour le régime agité contre
  {{c4/regimes/expected_duration_blocks/1|.1f fr}} pour le normal.
- **Distribution stationnaire** (définition 3.7.1 du livre) : $\pi^\top = \pi^\top P$,
  donc $\pi$ est le vecteur propre de $P^\top$ associé à la valeur propre 1.
  Calculé : ({{c4/regimes/stationary/0|.3f fr}} ; {{c4/regimes/stationary/1|.3f fr}} ; {{c4/regimes/stationary/2|.3f fr}}) —
  proche de 1/3 par construction des terciles, ce qui valide le calcul.
- Le régime courant prédit fortement la **volatilité** du mois suivant
  ({{c4/regimes/conditional_next/Calme/next_vol_mean|.0%}} → {{c4/regimes/conditional_next/Agité/next_vol_mean|.0%}}) mais pas
  son **rendement** : les intervalles de confiance se chevauchent.

**Synthèse des §4-5.** Le marché est (presque) une martingale pour la
direction et une chaîne de Markov très persistante pour le risque. Un
algorithme réaliste peut espérer gérer le risque bien plus sûrement qu'il
ne peut prévoir la direction.

---

## 6. Les indicateurs portent-ils de l'information ?

Le moteur de QuantLab utilise 18 indicateurs techniques (RSI, MACD, ATR,
volatilités, momentum, régimes…, détaillés au §14). Avant tout modèle, on
mesure leur **coefficient d'information** : la corrélation de rang de
Spearman entre l'indicateur au jour $t$ et le rendement $t \to t+1$.

![Coefficient d'information](docs/figures/09_information_indicateurs.png)

- Plus grand |IC| : {{c6/max_abs_ic/Conception (avant hold-out)|.3f fr}} en conception,
  {{c6/max_abs_ic/Hold-out|.3f fr}} sur le hold-out.
- Avec 18 tests, le seuil de Bonferroni $z_{1-0{,}025/18}/\sqrt n$ s'impose
  pour contrôler les faux positifs. Indicateurs qui le franchissent en conception :
  {{c6/significant_bonferroni/Conception (avant hold-out)}} ; sur le hold-out :
  {{c6/significant_bonferroni/Hold-out}}.
- **{{c6/n_sign_flips}} indicateurs sur 18 changent de signe** entre les deux
  périodes : l'information, quand elle existe, n'est pas stable.

Un IC de 0,03 n'est pas rien — la « loi fondamentale » de Grinold,
$IR \approx IC\sqrt{\text{largeur}}$, en ferait un signal exploitable s'il était
stable et appliqué à de nombreux actifs indépendants. Sur **un seul** indice,
la largeur vaut 1 pari par jour, très corrélé à lui-même : c'est le cœur de la
difficulté.

---

## 7. Le moteur XGBoost en walk-forward

### Le protocole

Le moteur (`src/models/xgb_walkforward.py`) prédit $\hat p_t = \mathbb{P}(r_{t+1} > 0 \mid x_t)$
par gradient boosting d'arbres peu profonds. XGBoost minimise une log-vraisemblance
régularisée, $\sum_i \ell(y_i, \hat y_i) + \sum_k \left(\gamma T_k + \tfrac{\lambda}{2}\lVert w_k\rVert^2\right)$,
en ajoutant à chaque étape l'arbre qui suit le gradient de la perte. La
stratégie est investie le lendemain si $\hat p_t > 0{,}54$, sinon en cash.

![Schéma du walk-forward](docs/figures/10_schema_walkforward.png)

Le walk-forward est le seul backtest honnête pour une série temporelle : à
chaque fenêtre, le modèle est ré-entraîné sur les 756 séances passées et
prédit les 21 suivantes, qu'il n'a jamais vues. L'audit 2026-08 a ajouté une
seconde barrière : les hyperparamètres sont choisis par validation imbriquée
sur les **75 % les plus anciens** ; les 25 % récents (hold-out,
{{c7/holdout_start}} → {{c7/holdout_end}}, {{c7/n_oos_days}} séances,
{{c7/n_windows}} fenêtres) ne servent qu'à l'évaluation.

### Reproduction indépendante de l'audit

| Métrique de l'audit (rf 4 %, cash à 0, sans coûts) | Publié (2026-08) | Recalculé ici |
|---|---:|---:|
| AUC V2 | 0,5209 | {{c7/audit_view/v2/auc|.4f fr}} |
| Taux de réussite V2 | 58,43 % | {{c7/audit_view/v2/win_rate|.2f fr}} % |
| CAGR V2 | 28,21 % | {{c7/audit_view/v2/cagr|.2f fr}} % |
| Sharpe V2 | 1,135 | {{c7/audit_view/v2/sharpe|.3f fr}} |
| Max drawdown V2 | −23,23 % | {{c7/audit_view/v2/max_dd|.2f fr}} % |
| Profit factor V2 | 1,360 | {{c7/audit_view/v2/profit_factor|.3f fr}} |
| CAGR baseline | 17,99 % | {{c7/audit_view/baseline/cagr|.2f fr}} % |

Les ordres de grandeur sont reproduits, pas les décimales. Deux causes
identifiées : la version d'XGBoost a changé depuis l'audit (le modèle de
production signale avoir été sérialisé par une version antérieure), et
**le tuning ne se reproduit pas** : rejoué aujourd'hui, il choisit
`learning_rate = {{c7/tuning/best/learning_rate}}` au lieu de
`{{c7/tuning/frozen/learning_rate}}` figé dans le code — la combinaison de production
n'arrive que **{{c7/tuning/frozen_tuning_rank}}ᵉ sur {{c7/tuning/n_combos}}**.
Ce n'est pas surprenant : les 32 AUC de validation s'étalent de
{{c7/tuning/auc_min|.3f fr}} à {{c7/tuning/auc_max|.3f fr}}, alors que l'erreur-type d'une AUC
mesurée sur 4 × 63 séances vaut ≈ {{c7/tuning/auc_se_252d|.3f fr}}. Le tuning trie du bruit.

### Le backtest, corrigé

Trois corrections par rapport aux métriques historiques : le cash rapporte
le taux ^IRX au lieu de 0, chaque changement de position coûte
**{{c7/cost_bp|.0f}} points de base**, et le Sharpe est calculé en excès du taux
sans risque **réellement observé** (et non d'un 4 % constant).

![Backtest hold-out](docs/figures/11_backtest_holdout.png)

| Hold-out, net de coûts | CAGR | Volatilité | Sharpe | Max DD | Exposition | Changements / an |
|---|---:|---:|---:|---:|---:|---:|
| Buy & Hold ^NDX | {{c7/table/Buy & Hold ^NDX/cagr|.1%}} | {{c7/table/Buy & Hold ^NDX/vol|.1%}} | {{c7/table/Buy & Hold ^NDX/sharpe|.2f fr}} | {{c7/table/Buy & Hold ^NDX/max_dd|.1%}} | 100 % | 0 |
| Tendance SMA200 | {{c7/table/Tendance SMA200/cagr|.1%}} | {{c7/table/Tendance SMA200/vol|.1%}} | {{c7/table/Tendance SMA200/sharpe|.2f fr}} | {{c7/table/Tendance SMA200/max_dd|.1%}} | {{c7/table/Tendance SMA200/exposure|.0%}} | {{c7/table/Tendance SMA200/trades_per_year|.0f}} |
| XGBoost baseline | {{c7/table/XGBoost baseline (13 indicateurs)/cagr|.1%}} | {{c7/table/XGBoost baseline (13 indicateurs)/vol|.1%}} | {{c7/table/XGBoost baseline (13 indicateurs)/sharpe|.2f fr}} | {{c7/table/XGBoost baseline (13 indicateurs)/max_dd|.1%}} | {{c7/table/XGBoost baseline (13 indicateurs)/exposure|.0%}} | {{c7/table/XGBoost baseline (13 indicateurs)/trades_per_year|.0f}} |
| **XGBoost V2** | **{{c7/table/XGBoost V2 (18 indicateurs, tuné)/cagr|.1%}}** | {{c7/table/XGBoost V2 (18 indicateurs, tuné)/vol|.1%}} | **{{c7/table/XGBoost V2 (18 indicateurs, tuné)/sharpe|.2f fr}}** | {{c7/table/XGBoost V2 (18 indicateurs, tuné)/max_dd|.1%}} | {{c7/table/XGBoost V2 (18 indicateurs, tuné)/exposure|.0%}} | {{c7/table/XGBoost V2 (18 indicateurs, tuné)/trades_per_year|.0f}} |

**Sensibilité aux coûts** (Sharpe V2) : {{c7/cost_sensitivity_sharpe/XGBoost V2 (18 indicateurs, tuné)/0.0|.2f fr}} sans coût,
{{c7/cost_sensitivity_sharpe/XGBoost V2 (18 indicateurs, tuné)/5.0|.2f fr}} à 5 pb,
{{c7/cost_sensitivity_sharpe/XGBoost V2 (18 indicateurs, tuné)/10.0|.2f fr}} à 10 pb.
Avec {{c7/table/XGBoost V2 (18 indicateurs, tuné)/trades_per_year|.0f}} changements par an, chaque point de base compte :
à 10 pb, l'avantage sur la règle SMA200 (3 changements par an) disparaît.

### Le jardin des chemins qui bifurquent

Combien le résultat dépend-il du choix des hyperparamètres ? On a rejoué
**les 32 combinaisons** de la grille sur le même hold-out.

![Jardin des chemins](docs/figures/12_jardin_des_chemins.png)

- Le classement du tuning ne prédit pas le hold-out : corrélation de rang
  **{{c7/tuning/rank_corr_tuning_vs_holdout_auc|.2f fr}}** entre AUC de validation et AUC hors-échantillon.
- Les 32 Sharpe nets vont de {{c7/garden/sharpe_min|.2f fr}} à {{c7/garden/sharpe_max|.2f fr}}
  (médiane {{c7/garden/sharpe_median|.2f fr}}) ; la combinaison figée est
  {{c7/garden/rank_of_v2}}ᵉ. **Les {{c7/garden/n_beating_bh}} combinaisons battent le Buy & Hold** :
  ce qui compte n'est pas le réglage fin, c'est ce que *toute* la famille de
  modèles fait — on l'identifie au §8.
- Le profit factor de l'audit varie de {{c7/garden/pf_audit_min|.3f fr}} à {{c7/garden/pf_audit_max|.3f fr}}
  selon la combinaison : le seuil « > 1,30 » de l'audit est franchi ou non selon un choix que le tuning ne sait pas faire.

### Que vaut la probabilité prédite ?

![Calibration](docs/figures/13_calibration.png)

L'AUC du hold-out vaut {{c7/audit_view/v2/auc|.4f fr}}, IC 95 % bootstrap
[{{c7/auc_v2_ci/0|.3f fr}} ; {{c7/auc_v2_ci/1|.3f fr}}] : **0,5 est dans l'intervalle**. La
courbe de calibration est presque plate — la fréquence de hausse reste près
du taux de base quelle que soit la probabilité prédite. Comme classifieur de
direction, le modèle n'est pas distinguable d'une pièce. Et pourtant la
stratégie gagne… C'est le paradoxe que résout le chapitre suivant.

---

## 8. Inférence : le résultat est-il réel ?

Un Sharpe de {{c8/sharpe_v2|.2f fr}} sur {{c7/n_oos_days}} séances peut-il être un accident ? Trois
tests, trois hypothèses nulles différentes.

![Inférence](docs/figures/14_inference.png)

| Hypothèse nulle | Test | Résultat | Verdict |
|---|---|---|---|
| V2 ne fait pas mieux que le Buy & Hold | bootstrap stationnaire **apparié** (blocs de 21 j) de $SR_{V2} - SR_{BH}$ | écart {{c8/delta_sharpe_obs|+.2f fr}}, IC 95 % [{{c8/delta_sharpe_ci95/0|+.2f fr}} ; {{c8/delta_sharpe_ci95/1|+.2f fr}}], p = {{c8/p_bootstrap_delta_gt0|.2f fr}} | **non rejetée** |
| Le timing de V2 n'est pas meilleur que le hasard | 3 000 stratégies aléatoires de **même exposition** ({{c8/random_timing/exposure|.0%}}) et **même persistance** (chaîne de Markov ajustée sur V2) | Sharpe nul médian {{c8/random_timing/null_median|.2f fr}}, 95ᵉ centile {{c8/random_timing/null_p95|.2f fr}} ; p = {{c8/random_timing/p_value|.3f fr}} | **rejetée** |
| Le Sharpe est > 0 par sélection parmi 33 essais | Sharpe dégonflé (Bailey & López de Prado) avec Var(SR) mesurée sur les 32 combinaisons | SR₀ = {{c8/dsr/33/sr0_ann|.2f fr}}, DSR = {{c8/dsr/33/dsr|.3f fr}} | **rejetée** |

Le ratio de Sharpe probabiliste (PSR) corrige l'erreur d'estimation du Sharpe
de l'asymétrie $\gamma_3$ et de la kurtosis $\gamma_4$ :

$$
\widehat{PSR}(SR^\star ) = \Phi\left(\frac{(\widehat{SR} - SR^\star )\sqrt{n-1}}{\sqrt{1 - \gamma_3 \widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}\right),
\qquad
SR_0 = \sqrt{\mathrm{Var}(SR)}\left((1-\gamma)\Phi^{-1}\left(1-\tfrac1N\right) + \gamma\thinspace \Phi^{-1}\left(1-\tfrac1{Ne}\right)\right).
$$

Le DSR est élevé parce que les 32 combinaisons sont très corrélées
(Var(SR) = {{c8/var_sr_trials|.3f fr}}) : choisir parmi elles coûte peu. Mais le DSR
répond à « le Sharpe est-il positif ? », pas à « bat-il l'indice ? » : la
probabilité que le vrai Sharpe de V2 dépasse celui du Buy & Hold vaut
{{c8/psr_sr_gt_bh|.2f fr}} — sous le seuil de 0,95.

### D'où vient l'avantage ? De la volatilité, pas de la direction

Le modèle ne prédit pas la direction (§7), mais il sait **quand ne pas être là**.
Sur le hold-out, découpé en terciles de volatilité réalisée sur 21 jours :

| Régime (vol. 21 j passée) | Exposition de V2 | Sharpe du Buy & Hold dans ce régime | Vol. annualisée |
|---|---:|---:|---:|
| Calme | {{c8/by_volatility/Calme/exposure_v2|.0%}} | {{c8/by_volatility/Calme/bh_sharpe|.2f fr}} | {{c8/by_volatility/Calme/bh_vol_ann|.0%}} |
| Normal | {{c8/by_volatility/Normal/exposure_v2|.0%}} | {{c8/by_volatility/Normal/bh_sharpe|.2f fr}} | {{c8/by_volatility/Normal/bh_vol_ann|.0%}} |
| Agité | **{{c8/by_volatility/Agité/exposure_v2|.0%}}** | **{{c8/by_volatility/Agité/bh_sharpe|.2f fr}}** | {{c8/by_volatility/Agité/bh_vol_ann|.0%}} |

V2 se retire plus souvent quand la volatilité est haute, précisément là où
le rendement par unité de risque est le plus faible. C'est la persistance de
la volatilité du §4-5 — une chaîne de Markov à forte mémoire — que
l'arbre exploite, avec des indicateurs (`Vol_Regime_Pctile`, `ATR_Expansion`)
qui la mesurent. Cette lecture est une **hypothèse**, formulée après avoir vu
le hold-out : elle doit être testée sur des données neuves, avec une règle
écrite à l'avance (§13).

---

## 9. Le seul vrai hors-échantillon : après le gel

Le hold-out 2020-2026 a un défaut irréparable : il a été **regardé**
pendant l'audit (le notebook 12 affiche ses métriques, et l'objectif
« profit factor > 1,30 » y était vérifié). Il n'existe qu'un test propre :
des séances **postérieures au gel** du modèle. Le modèle de production
({{c9/model_version}}) a été entraîné le {{c9/trained_on}} sur des données
arrêtées au {{c9/data_as_of}} ; on l'applique tel quel, sans ré-entraînement.

![Après le gel](docs/figures/15_apres_le_gel.png)

| {{c9/start}} → {{c9/end}} ({{c9/n_days}} séances) | V2 figé | Buy & Hold |
|---|---:|---:|
| Rendement total | {{c9/v2/total_return|+.1%}} | {{c9/bh/total_return|+.1%}} |
| Drawdown maximal | {{c9/v2/max_dd|.1%}} | {{c9/bh/max_dd|.1%}} |
| Exposition | {{c9/v2/exposure|.0%}} | 100 % |
| AUC (direction) | {{c9/auc|.2f fr}} | — |
| Taux de hausse quand investi / taux de base | {{c9/up_rate_when_invested|.1%}} / {{c9/base_up_rate|.1%}} | — |

V2 a moins perdu que l'indice, uniquement parce qu'il était partiellement
investi ; sa capacité à prévoir la direction est nulle sur cette période
(AUC {{c9/auc|.2f fr}}). L'IC 95 % de l'écart de rendement,
[{{c9/diff_total_return_ci95/0|+.1%}} ; {{c9/diff_total_return_ci95/1|+.1%}}], contient zéro.

**Ce test ne pouvait pas conclure, et c'est calculable d'avance.** Pour
détecter un Sharpe $SR$ avec un risque α = 5 % et une puissance de 80 %, il faut

$$
n \approx \left(\frac{z_{0{,}975} + z_{0{,}80}}{SR/\sqrt{252}}\right)^2
$$

séances : {{c9/required_days_for_sharpe/1.0|,.0f fr}} pour SR = 1, **{{c9/required_days_for_sharpe/0.5|,.0f fr}}** pour SR = 0,5
(plus de trente ans de bourse). Quatre-vingts séances ne
peuvent ni confirmer ni infirmer un avantage réaliste. La seule attitude
rigoureuse est de **laisser courir le test** et de le relire à échéance fixée d'avance.

---

## 10. Dimensionner : martingale, Kelly et Merton

### Le stop-loss et le take-profit ne créent pas d'avantage

Le signal quotidien place un stop à −1 ATR et un objectif à +2 ATR (ratio
1:2). Pour une **martingale**, le théorème d'arrêt optionnel donne
$\mathbb{E}[X_\tau] = X_0$, donc $p\cdot 2a - (1-p)\cdot a = 0$ et

$$
\mathbb{P}(\text{TP avant SL}) = \frac{a}{a + 2a} = \frac13 .
$$

Avec dérive $\nu$ et variance $\sigma^2$, la fonction d'échelle
$s(x) = e^{-2\nu x/\sigma^2}$ donne $\mathbb{P} = \frac{s(0)-s(-d)}{s(u)-s(-d)}$.
Le ratio 1:2 ne fait que **déplacer** la probabilité de gain : il ne crée
pas d'espérance. Le « seuil de rentabilité de 33 % » souvent cité *est* la
probabilité d'un marché sans avantage.

![Martingale et Kelly discret](docs/figures/16_martingale_kelly_discret.png)

| Mesure sur ^NDX 2000-2026 ({{c5/barrier/n_entries|,d fr}} entrées, durée médiane {{c5/barrier/median_days|.0f}} j) | Valeur |
|---|---:|
| P(TP avant SL) observée | **{{c5/barrier/p_win|.3f fr}}** |
| Théorème d'arrêt, sans dérive | {{c5/barrier/p_theory_driftless|.3f fr}} |
| Avec la dérive haussière historique de l'indice | {{c5/barrier/p_theory_with_drift|.3f fr}} |
| Fraction de Kelly $f^\star  = p - (1-p)/b$ à p observé, b = 2 | {{c5/barrier/kelly_f_star_at_p_emp|.1%}} |

L'excédent observé au-dessus de 1/3 vient en partie de la **dérive** de
l'indice (n'importe quel achat en profite) ; le reste, de la
non-normalité et du retour à la moyenne du §4. Attention : les entrées
quotidiennes se chevauchent, l'erreur-type naïve
({{c5/barrier/naive_se|.3f fr}}) sous-estime l'incertitude, comme le montre la
dispersion d'une année à l'autre.

### Kelly, l'utilité logarithmique et le problème de Merton

Le critère de Kelly maximise la croissance $\mathbb{E}[\log W]$. C'est
exactement l'utilité **CRRA** de Rao & Jelvis (§7.7) avec $\gamma = 1$
($U = \log W$). Pour un actif risqué de dérive $\mu$, de volatilité $\sigma$,
et un actif sans risque $r$, le lemme d'Itô appliqué à $\log W_t$ (§7.8) donne

$$
d(\log W_t) = \left(r + \pi(\mu - r) - \frac{\pi^2\sigma^2}{2}\right)dt + \pi\sigma\thinspace dz_t
\quad\Longrightarrow\quad
\pi^\star  = \frac{\mu - r}{\gamma\thinspace \sigma^2},
$$

la fraction optimale du problème de Merton (§8.2), qui coïncide avec celle du
CARA à un an (§7.6, $`\pi^\star = (\mu-r)/(a\sigma^2)`$).

![Merton et Kelly continu](docs/figures/17_merton_kelly_continu.png)

- Estimé : μ = {{c5/merton/mu|.1%}}, σ = {{c5/merton/sigma|.1%}}, r = {{c5/merton/r|.2%}}
  ⇒ **π\* = {{c5/merton/pi_star|.2f fr}}** (le maximum historique est atteint à
  {{c5/merton/pi_hist_argmax|.2f fr}}, la théorie et l'histoire concordent).
- Mais l'erreur-type de μ sur 26 ans vaut $\sigma/\sqrt{T}$ = {{c5/merton/se_mu|.1%}} par an,
  d'où un **IC 95 % de π\* allant de {{c5/merton/pi_star_ci/0|.2f fr}} à {{c5/merton/pi_star_ci/1|.2f fr}}** :
  on ne sait même pas si le levier optimal est supérieur à 1.
- À $2\pi^\star $, la croissance théorique retombe au taux sans risque ; dans
  {{c5/merton/p_growth_lt_r_at_2pistar|.0%}} des histoires rééchantillonnées, elle passe dessous.
  Asymétrie décisive : sur-parier coûte bien plus que sous-parier, d'où la
  pratique du **demi-Kelly** retenue par le moteur.

---

## 11. Second programme : trente cryptomonnaies

Un seul indice, déjà regardé cent fois, ne pouvait plus rien prouver. Le second programme repart de
données neuves et d'une règle simple : **écrire le verdict avant de voir le résultat**. Chaque point
ci-dessous a son chapitre détaillé dans [`docs/laboratoire/`](docs/laboratoire/README.md).

### Le protocole

| Étape | Ce qu'elle empêche | Chapitre |
|---|---|---|
| Nommer celui qui paie | chercher des motifs sans cause | [1](docs/laboratoire/01-methode.md) |
| Choisir données et univers avant de télécharger | garder la série qui arrange | [2](docs/laboratoire/02-donnees.md), [3](docs/laboratoire/03-trente-cryptos.md) |
| Fermer la partie récente des données | régler le modèle sur l'examen | [1](docs/laboratoire/01-methode.md) |
| Abîmer le futur et vérifier que rien ne bouge | lire l'avenir sans le savoir | [4](docs/laboratoire/04-causalite.md) |
| Sceller le protocole par une empreinte SHA-256 | déplacer les buts | [1](docs/laboratoire/01-methode.md) |
| Compter tous les essais | la découverte par chance | [1](docs/laboratoire/01-methode.md), [5](docs/laboratoire/05-statistiques.md) |
| Calculer d'avance si la question a une réponse | des mois de travail pour rien | [7](docs/laboratoire/07-decidabilite.md) |
| Lancer le test sur des marchés vides | un test qui crie toujours au loup | [11](docs/laboratoire/11-mondes-inventes.md) |

### Les trente actifs

Les trente paires contre USDT au plus fort volume médian **avant** le 1ᵉʳ janvier 2020, disparues
comprises. Jusqu'à {{crypto/panneau/rendements|,d}} rendements quotidiens par paire, et {{crypto/panneau/utilisables}} paires utilisables dans
la période de test.

<details>
<summary>La liste complète</summary>

{{crypto/panneau/paires}}

</details>

Leur corrélation moyenne est de **{{crypto/panneau/correlation_moyenne|.2f fr}}** : un seul facteur explique {{crypto/panneau/part_premiere_composante|.0% fr}} des mouvements. Une
fois la moyenne du jour retirée, elle tombe à {{crypto/panneau/correlation_residuelle|.2f fr}}.

![Largeur effective](docs/figures/20_largeur_effective.png)

### Prévoir ne suffit pas : il faut payer les frais et sortir du bruit

Pour un signal qui achète ou vend un seul actif, la corrélation minimale rentable est

$$
\rho^\star = \frac{2\thinspace c\thinspace q}{\kappa\thinspace \sigma},
$$

avec $c$ les frais par côté, $q$ la fréquence des changements de sens, $\sigma$ la volatilité et
$\kappa \approx 0{,}80$. Pour le Bitcoin, $\rho^\star \approx$ {{crypto/arbres_contre_droite/seuil|.3f fr}}. Et pour **voir** un effet
sur $N$ jours avec $B$ paris indépendants, il doit dépasser $2{,}49/\sqrt{N B}$ :

```python
# research/crypto/detection.py
def requis(seuil: float, n_jours: int, largeur: float = 1.0, n_tests: int = 1) -> float:
    """Pour prouver la rentabilité, il faut dépasser le seuil ET le bruit de mesure."""
    return seuil + plancher(n_jours, largeur, n_tests)
```

Ce calcul n'utilise aucun rendement futur, donc ne consomme aucun essai. Il trie les idées :

![Carte de décidabilité](docs/figures/22_carte_decidabilite.png)

### Le test du momentum

Chaque jour, acheter les cryptos qui ont le plus monté sur 21 jours et vendre les autres, 1 $ de
chaque côté. Une seule exécution, sur {{crypto/momentum_transversal/jours}} jours.

![Résultat du momentum](docs/figures/21_momentum_transversal.png)

| Mesure | Valeur |
|---|---:|
| Corrélation moyenne prévision / réalité (IC) | {{crypto/momentum_transversal/ic|.4f fr}} |
| Intervalle à 95 % | [{{crypto/momentum_transversal/ic95/0|.4f fr}} ; {{crypto/momentum_transversal/ic95/1|+.4f fr}}] |
| IC minimal pour payer les frais | {{crypto/momentum_transversal/seuil|.4f fr}} |
| Gain brut, frais, net (points de base par jour) | {{crypto/momentum_transversal/brut_pb|+.2f fr}} ; −{{crypto/momentum_transversal/frais_pb|.2f fr}} ; **{{crypto/momentum_transversal/net_pb|.2f fr}}** |
| Sharpe net, perte maximale | {{crypto/momentum_transversal/sharpe_net|.2f fr}} ; {{crypto/momentum_transversal/perte_max|.0% fr}} |

Même la borne haute de l'intervalle est sous le seuil : sur cette période, la rentabilité est
**exclue**, pas seulement non démontrée.

### Ce que sont devenues les hypothèses

| Hypothèse | Marché | Issue |
|---|---|---|
| XGBoost prédit le sens du lendemain (protocole écrit d'avance) | NASDAQ-100 | **rejetée** : AUC {{crypto/premier_modele/auc|.3f fr}}, {{crypto/premier_modele/part_hasard_meilleur|.0% fr}} des tirages au hasard font mieux |
| Le momentum annuel annonce le mois suivant | NASDAQ-100 | **rejetée** : p = {{crypto/momentum_12_1/p_hac|.2f fr}} après correction du chevauchement |
| Des arbres battent une droite | Bitcoin | **rejetée** : la droite se trompe moins |
| Les gagnantes de 21 jours continuent | 28 cryptos | **rejetée** |
| Les cryptos calmes, ou peu liquides, font mieux | 28 cryptos | **arrêtées avant test** : la procédure se trompe trop sur des marchés vides |
| Le retournement à court terme | 28 cryptos | **écarté** : jusqu'à {{crypto/carte/Retournement 1 jour/frais_annuels|.0% fr}} de frais par an |
| Le portage des perpétuels dépasse son coupon | 28 contrats | **indécidable** : {{crypto/portage/jours_disponibles|,d}} jours valent 19 observations |

Le [chapitre 14](docs/laboratoire/14-erreurs.md) raconte les erreurs commises en route. La liste ne
contient que des travaux terminés et publiables ; les règles suivies par le carnet papier restent
privées.

---

## 12. Limites

Ce que ce laboratoire **ne** démontre **pas**, et pourquoi :

1. **Peu d'actifs, peu d'histoire.** Les §1 à §10 ne portent que sur ^NDX
   2000-2026, soit un pari par jour, très autocorrélé. Le §11 ajoute trente
   cryptos, mais sur quatre ans seulement et une seule place de marché.
2. **Hold-out contaminé.** Le hold-out 2020-2026 a été observé pendant la
   conception de V2 (features ajoutées, objectif de profit factor vérifié) ;
   ses chiffres sont des **bornes optimistes**. Le test post-gel est propre
   mais trop court (§9).
3. **Antériorité non horodatée publiquement.** Le gel du modèle au
   2026-08-05 n'est attesté que par les métadonnées du fichier `.pkl` et sa
   date de modification, pas par un commit public antérieur aux données
   testées.
4. **Non-reproductibilité exacte.** Le tuning rejoué choisit une autre
   combinaison et les métriques de l'audit ne sont reproduites qu'à quelques
   points près (version d'XGBoost, parallélisme). Les conclusions de ce
   README reposent sur la **famille** des 32 combinaisons, précisément pour
   ne pas dépendre de ce choix.
5. **Sélection de variables sur toute la tranche évaluée.** Le filtre
   anti-corrélation du moteur est calculé sur l'ensemble des données passées
   au walk-forward, hold-out compris : une fuite d'information faible (sur
   le *choix* des colonnes, pas sur la cible), héritée du moteur et non corrigée ici.
6. **Coûts simplifiés.** Coût fixe par changement de position (sensibilité
   0-10 pb fournie) ; le financement overnight d'un CFD, l'écart
   clôture/exécution réelle et l'impact de marché ne sont pas modélisés.
7. **Données de fournisseur.** Yahoo Finance, non redistribué ; un
   rechargement peut différer (révisions). L'empreinte SHA-256 permet de le détecter.
8. **Second programme non rejouable ici.** Les mesures du §11 viennent d'un
   dépôt privé. Les méthodes sont publiées et testées, les données brutes et
   les protocoles scellés ne le sont pas.
9. **Seuils descriptifs.** Les terciles de volatilité des §5 et §8 sont
   calculés sur l'échantillon entier : ce sont des descriptions, pas des règles
   de trading exploitables en temps réel.

---

## 13. Conclusions et suite

| Affirmation | Statut | Preuve |
|---|---|---|
| Les rendements quotidiens du NASDAQ-100 ne sont pas gaussiens | **établi** | §2 : JB, queues ×100 |
| La volatilité est persistante et prévisible | **établi** | §4 : ACF de \|r\|, Ljung-Box ; §5 : χ² des régimes |
| La direction de demain est (presque) imprévisible | **établi** | §4-6 : ρ̂₁ = {{c3/acf_r_lag1|.3f fr}}, aucun IC significatif après Bonferroni |
| Le ratio SL/TP 1:2 ne crée pas d'avantage | **démontré** | §10 : théorème d'arrêt, vérifié par Monte-Carlo dans les tests |
| Le timing de V2 vaut mieux qu'un timing aléatoire | **soutenu** | §8 : p = {{c8/random_timing/p_value|.3f fr}}, mais sur un hold-out déjà regardé |
| V2 bat le Buy & Hold en rendement ajusté du risque | **non démontré** | §8 : IC du ΔSharpe contient 0 ; §9 : {{c9/n_days}} séances non concluantes |
| Le momentum à 21 jours est rentable sur 28 cryptos | **exclu** sur la période testée | §11 : borne haute de l'IC sous le seuil des frais |
| Un seul actif quotidien suffit à prouver un petit effet | **réfuté** | §11 : 25 ans nécessaires pour un ratio d'information de 0,5 |
| L'avantage vient du timing de volatilité | **hypothèse** | §8 : formulée *a posteriori*, à tester |

**La démarche, en une phrase.** Partir de l'hypothèse la plus sévère (la
martingale), la confronter aux données par des tests dont on connaît la loi
sous H₀, compter ses essais, et ne croire un backtest que s'il survit au
hasard, aux coûts et au temps.

**Suite du programme** (chaque étape écrite *avant* de regarder les données
qu'elle utilisera) :

1. **Pré-enregistrer** l'hypothèse « timing de volatilité » : une règle fixe
   (exposition décroissante avec le percentile de volatilité), son seuil, son
   critère de succès et sa date de relecture — avant d'ouvrir des données neuves.
2. **Élargir** : appliquer la même règle à d'autres indices non utilisés ici,
   pour augmenter la largeur sans nouveau degré de liberté.
3. **Modéliser la volatilité** explicitement (GARCH, processus d'Ornstein-Uhlenbeck
   pour le log-variance, annexe C.8 du livre) plutôt que de la laisser
   implicite dans un classifieur de direction.
4. **Laisser courir** le test post-gel du modèle V2 et le relire à une date
   fixée d'avance, sans ré-entraîner entre-temps.

---

## 14. Architecture du dépôt

```
QuantLab/
├── research/                      ← le laboratoire (ce README en sort)
│   ├── lab/
│   │   ├── stats.py               ACF, Ljung-Box, ratio de variance, Markov, PSR/DSR, bootstrap stationnaire
│   │   ├── sim.py                 marche aléatoire, GBM exact (Itô), Kelly, Merton, barrières
│   │   ├── backtest.py            position → rendement net (cash ^IRX, coûts), métriques
│   │   ├── data.py                instantanés, SHA-256, rafraîchissement explicite
│   │   └── style.py               un seul style graphique pour les 17 figures
│   ├── chapitres/c1…c9_*.py       un module par section du récit, chacun `run(ctx) -> dict`
│   ├── crypto/                    second programme : onze outils courts, figures 18 à 24, chiffres.json
│   ├── livre/decision.py          exercices : Bellman, exécution d'un ordre, équivalent certain
│   ├── run_all.py                 exécute tout → docs/figures/ + research/results/results.json
│   ├── build_readme.py            gabarit + results.json → README.md (échoue si un chiffre manque)
│   └── README.template.md
├── src/                           ← le moteur de trading
│   ├── features/feature_engineering.py   18 indicateurs (13 historiques + 5 de l'audit 2026-08)
│   ├── models/xgb_walkforward.py         walk-forward XGBoost, filtre anti-corrélation, tuning imbriqué
│   ├── backtesting/performance.py        métriques historiques de l'audit
│   ├── risk/kelly_sizer.py, atr_risk_manager.py   demi-Kelly dynamique, SL/TP en ATR
│   └── daily_signal_xtb.py               signal quotidien ^NDX (rapport console, ordre passé à la main)
├── notebooks/                     notebooks historiques 01, 11, 12 et scripts de ré-entraînement
├── docs/
│   ├── laboratoire/               le second programme en quinze chapitres
│   ├── livre/                     notes personnelles sur Rao & Jelvis (2023)
│   ├── figures/                   24 figures générées
│   └── AUDIT_QUANTLAB_2026.md     audit du moteur (2026-08)
├── tests/test_research_lab.py     chaque formule du README testée (moments du GBM, Kelly, VR, Markov…)
├── tests/test_crypto.py           formules du second programme, extraits de code et liens des documents
└── archive_legacy_2026-08/        connecteurs MT5 / Alpaca / Twelve Data retirés du flux
```

### Les 18 indicateurs du moteur

| Famille | Indicateurs | Définition (au jour t, information ≤ t) |
|---|---|---|
| Rendement | `Log_Return`, `ZScore_Return` | $\log(C_t/C_{t-1})$ ; z-score sur 20 j |
| Volatilité | `Vol_10d`, `Vol_20d`, `Vol_50d`, `Vol_Regime_Pctile` | écart-type glissant annualisé ; rang centile de `Vol_20d` sur 252 j |
| Tendance / momentum | `Momentum_20`, `Momentum_50`, `Momentum_Accel`, `MACD_Signal`, `Market_Regime` | $C_t/\mathrm{SMA}_n$ ; variation sur 5 j ; ligne signal MACD(12,26,9) ; $C_t$ vs SMA200 |
| Oscillateur | `RSI_14` | $100 - 100/(1+RS)$, moyennes de Wilder |
| Amplitude | `Range_Ratio`, `ATR_14_norm`, `ATR_Expansion`, `VIX_Proxy_Z` | $(H-L)/C$ ; ATR(14) de Wilder / C ; ATR vs moyenne 50 j ; z-score 252 j |
| Volume | `Volume_Ratio`, `Volume_Vol_Interaction` | volume / moyenne 20 j ; × `Vol_20d` |

Les indicateurs corrélés à plus de 0,90 sont éliminés avant chaque
entraînement : le modèle V2 en conserve {{c9/features|len}}.

### Le signal quotidien

`python src/daily_signal_xtb.py` télécharge ^NDX, charge le modèle V2 figé,
calcule $\hat p = \mathbb{P}(\text{hausse demain})$ et affiche un rapport
(verdict, demi-Kelly si $\hat p \ge 0{,}58$, SL/TP en ATR) pour un ordre passé
**manuellement**. Ce README montre pourquoi ce signal doit être considéré
comme une **expérience en cours**, pas comme un avantage démontré.

---

## Références

- Rao, A. & Jelvis, T. (2023). *Foundations of Reinforcement Learning with Applications in Finance*. CRC Press. — §3.2, déf. 3.3.1 et 3.7.1 (processus de Markov, distribution stationnaire) ; §7.6–7.8 (CARA, CRRA, portefeuille lognormal) ; §8.2 (problème de Merton) ; annexe C (marche aléatoire, brownien, intégrale et lemme d'Itô, GBM, Ornstein-Uhlenbeck).
- Bailey, D. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk* 15(2). — ratio de Sharpe probabiliste.
- Bailey, D. & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).
- Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance* 1(2).
- Grinold, R. & Kahn, R. (2000). *Active Portfolio Management*. McGraw-Hill. — loi fondamentale de la gestion active.
- Jarque, C. & Bera, A. (1980). Efficient tests for normality, homoscedasticity and serial independence. *Economics Letters* 6(3).
- Kelly, J. L. (1956). A New Interpretation of Information Rate. *Bell System Technical Journal* 35(4).
- Ljung, G. & Box, G. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2).
- Lo, A. & MacKinlay, A. C. (1988). Stock market prices do not follow random walks. *Review of Financial Studies* 1(1).
- Merton, R. (1969). Lifetime Portfolio Selection under Uncertainty. *Review of Economics and Statistics* 51(3).
- Politis, D. & Romano, J. (1994). The Stationary Bootstrap. *JASA* 89(428).

---

*QuantLab — projet personnel d'apprentissage de la recherche quantitative.
Rien ici n'est un conseil en investissement ; aucune performance passée ou
simulée ne préjuge des performances futures.*
