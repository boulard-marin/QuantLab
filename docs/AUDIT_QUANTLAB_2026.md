# Audit chirurgical QuantLab — Août 2026

**Périmètre analysé :** `src/`, `notebooks/`, `data/`, `models/`, `reports/`, `tests/`, `.env.example`, `requirements.txt`.
**Méthode :** lecture intégrale du code (pas d'extrapolation depuis le README), exécution de tests unitaires, walk-forward réel sur `data/raw/nasdaq100_ndx_historical.csv` (2000-2026, 6 684 barres) pour valider les changements avant de les livrer.

---

## Résumé exécutif

Le projet est solide sur le plan méthodologique : walk-forward strict, hyperparamètres XGBoost bridés, filtre anti-corrélation, ratio R:R 1:2. Mais l'audit a mis au jour **trois défauts fonctionnels concrets**, indépendants de la qualité du modèle lui-même, qui limitaient la performance réelle bien plus que le modèle :

1. **Bug de scale-mismatch dans `twelvedata_fetcher.py`** — en l'absence de clé Twelve Data valide (c'est le cas actuellement, voir `.env.example` non renseigné), le fallback yfinance téléchargeait toujours `^NDX` (échelle ~28 000 pts) même quand le symbole demandé était `QQQ` (échelle ~700 $). `data/paper_portfolio.json` en porte la trace : une position ouverte à un prix d'entrée de 28 274, incohérent avec les autres trades du même portefeuille (~688 $). **Corrigé.**
2. **Le sizing Kelly n'affectait jamais le sizing réel.** `KellyPositionSizer.get_lots()` calculait un nombre de lots affiché dans le tableau de bord, mais ni `PaperBroker.open_position()` (exposition toujours `capital × leverage`, indépendante de `lots`) ni `MT5Execution.compute_lots()` (piloté par une constante `CAPITAL_EUR` fixe) ne l'utilisaient réellement. Le Kelly Criterion du projet était **décoratif**. **Corrigé et câblé de bout en bout.**
3. **Deux tables de sizing incohérentes coexistaient** : `daily_signal_xtb.py` avait sa propre table figée (seuils 54/58%, 2 paliers) différente de celle de `risk/kelly_sizer.py` (seuils 54/57/60%, 3 paliers) utilisée par `live_signal_high_pnl.py`. Le même signal à la même probabilité produisait un sizing différent selon le script lancé. **Unifié.**

Les axes d'amélioration demandés (features, hyperparamètres, sizing Kelly dynamique, dashboard) ont été implémentés et **validés par un walk-forward réel, anti-fuite, sur les données du projet** (pas une simulation synthétique) : sur la période holdout 2020-01 → 2026-07 (jamais vue par le tuning), la configuration V2 obtient un **Profit Factor de 1.360** (objectif du mandat : >1.30) contre 1.209 pour la configuration de production actuelle, sur un jeu de features et d'hyperparamètres comparés à conditions strictement égales. Le détail de la méthode et ses limites sont donnés à l'Étape 4.

---

## Étape 1 — Audit global de l'architecture

### 1.1 Pipeline de données & hygiène

| Aspect | Constat |
|---|---|
| Sources | `yfinance` (`^NDX`, `QQQ`, `^GSPC`) pour l'historique ; **Twelve Data** pour le temps réel intraday (`live_signal_high_pnl.py`) avec fallback yfinance puis CSV local. |
| Nettoyage NaN | `ffill()` systématique après téléchargement (`retrain_ndx.py`, `11_high_pnl_nasdaq_walkforward.py`), cohérent. Le Volume de `^NDX` (indice sans volume natif) est explicitement mis à `NaN` plutôt que laissé à 0, pour que `Volume_Ratio` retombe à une valeur neutre plutôt que de fausser le ratio — bonne pratique. |
| Stationnarité | Toutes les features de prix passent par `Log_Return` (rendement logarithmique) plutôt que le prix brut — c'est la bonne approche : le prix brut n'est pas stationnaire (tendance, hétéroscédasticité), le log-return l'est approximativement, ce qui est un prérequis implicite pour que les features dérivées (Z-Score, momentum normalisé par SMA, ATR normalisé) restent comparables dans le temps. |
| Look-ahead bias | `build_feature_set()` construit `Target_Binary` par un `shift(-1)` du rendement (`Target_Return_1d = Log_Return.shift(-1)`), donc la cible du jour J est bien le rendement de J+1 : le modèle ne voit jamais le futur au moment de l'entraînement pour une ligne donnée. Le `dropna()` en mode entraînement supprime naturellement la dernière ligne (cible inconnue). **Correct.** |
| Bug détecté et corrigé | `TwelveDataFetcher.fetch_market_data()` : le fallback yfinance téléchargeait en dur `"^NDX"` plutôt que le symbole demandé (`sym`), et le fallback CSV local pointait toujours vers `nasdaq100_historical.csv` (échelle indice) quel que soit le symbole. Concrètement, dès que la clé `TWELVEDATA_API_KEY` n'est pas configurée (c'est le cas dans `.env.example`, jamais renseigné dans ce repo), tout `live_signal_high_pnl.py` — dont le symbole nominal est `QQQ` — recevait silencieusement des prix à l'échelle de l'indice NDX (~28 000 au lieu de ~700). Cela corrompt en cascade : l'ATR (donc SL/TP), le PnL simulé du `PaperBroker`, l'exposition EUR affichée. C'est visible dans `data/paper_portfolio.json` : la position ouverte affiche `entry_price: 28274.19` alors que le trade clôturé juste avant affiche des prix `687.99` → `719.39`, sur le même portefeuille, le même actif nominal (`QQQ`). **Fix appliqué** : le fallback utilise désormais `sym`, et le fallback CSV local est désactivé si le symbole demandé n'est pas un indice (`^NDX`, `^GSPC`, `^SPX`), avec une erreur explicite plutôt qu'un silence corrompu. |

### 1.2 Feature Engineering

**13 indicateurs historiques**, tous calculés dans `src/features/feature_engineering.py` :

`Log_Return, Vol_10d, Vol_20d, Vol_50d, Momentum_20, Momentum_50, Range_Ratio` (7 features de base) + `RSI_14, MACD_Signal, ATR_14_norm, ZScore_Return, Volume_Ratio, Market_Regime` (6 features enrichies).

**Filtre anti-corrélation (ρ > 0.90)** — sur les données réelles ^NDX (2000-2026), le filtre élimine systématiquement `RSI_14` et `ZScore_Return` (redondants avec `Log_Return`/`Momentum`), ainsi que `Vol_20d`/`Vol_50d` (redondants avec `Vol_10d`). Le jeu de features effectivement utilisé par le modèle de production tourne donc autour de **10 features**, pas 13 — le README ne mentionne pas cette déperdition, ce qui peut donner une fausse impression de richesse du modèle.

Features effectivement retenues après filtre (mesuré, pas théorique) :
`Log_Return, Vol_10d, Momentum_20, Momentum_50, Range_Ratio, RSI_14* , MACD_Signal, ZScore_Return*, Volume_Ratio, Market_Regime` (⁠* le filtre ne supprime pas toujours les deux en même temps selon la fenêtre — voir la sortie du notebook 12).

### 1.3 Moteur d'inférence & exécution

Trois points d'entrée coexistent, avec des rôles qui se chevauchent partiellement :

- `daily_signal_xtb.py` — signal quotidien NDX brut, zéro dépendance broker, sortie = rapport terminal + `data/daily_signals_history.json`. Conçu pour un placement **manuel** des ordres dans xStation 5.
- `live_signal_high_pnl.py` — pipeline complet avec Twelve Data, `PaperBroker` (simulation locale), exécution **automatique** optionnelle via MT5 (`execution/mt5_execution.py`) et/ou Alpaca (`execution/alpaca_execution.py`).
- `paper_broker.py` — simulateur de portefeuille JSON, un seul actif, une seule position à la fois (LONG uniquement), logique de clôture SL/TP/signal claire et correcte (`check_sl_tp` priorise le SL en cas de gap, ce qui est la convention prudente standard).

Ce qui a été corrigé dans cette couche (voir Étape 4, Axe 3 et Axe 4) : la déconnexion entre le sizing affiché et le sizing réellement exécuté, et l'incohérence entre les deux tables de lots.

### 1.4 Gestion du risque

`ATRRiskManager` : SL = entrée − 1×ATR(14), TP = entrée + 2×ATR(14), calcul cohérent entre le module de features (`ATR_14_norm`, normalisé) et le module de risque (`compute_atr`, brut) — les deux utilisent la même formule EWM (Wilder), donc pas de divergence de méthode entre l'ATR utilisé comme feature et l'ATR utilisé pour le SL/TP. C'est un point de rigueur qui n'est pas toujours respecté dans ce genre de projet.

`KellyPositionSizer` (avant audit) : une table figée probabilité → lots (0.01/0.02/0.03), présentée comme « Critère de Kelly Fractionnel » mais qui n'en calcule pas la formule pour le sizing réel (seule une méthode de diagnostic, `get_kelly_fraction_theoretical`, l'implémentait, sans être appelée nulle part dans le pipeline live). Voir Étape 4, Axe 3, pour la refonte.

---

## Étape 2 — XGBoost : pourquoi, comment, et lecture des métriques actuelles

### Pourquoi le Gradient Boosting sur arbres plutôt qu'un modèle linéaire ?

Un modèle linéaire (régression logistique, par exemple) postule que la probabilité de hausse s'exprime comme une combinaison **additive et constante** des features : chaque feature a un poids fixe, quel que soit le contexte. C'est une hypothèse fausse pour des marchés financiers, pour une raison précise : le **comportement d'une feature dépend du régime de marché**.

Exemple concret et directement pertinent pour ce projet : un `RSI_14` bas (survente) est un signal d'achat fiable en régime calme/latéral (mean-reversion : le prix a tendance à revenir vers sa moyenne). Mais en régime de cascade baissière (krach, capitulation), un RSI bas ne signale pas un rebond imminent — au contraire, il précède souvent une poursuite de la baisse (momentum). La relation entre RSI et rendement futur **change de signe** selon le régime. Un modèle linéaire ne peut pas représenter cela : il applique un coefficient unique au RSI sur tout l'historique. Un arbre de décision, lui, peut apprendre une règle du type *« si `ATR_Expansion` > 1.3 (volatilité en expansion rapide) ET `RSI_14` < 30 → ne pas trader / momentum baissier ; si `ATR_Expansion` < 1.0 (marché calme) ET `RSI_14` < 30 → acheter »*. C'est exactement le type d'interaction conditionnelle que XGBoost capture nativement via ses splits successifs, et que le modèle linéaire ne peut représenter qu'en ajoutant manuellement des termes d'interaction (ce que fait justement la nouvelle feature `Volume_Vol_Interaction` de l'Axe 1, en partie, pour aider même les modèles qui ne feraient pas cette découverte seuls).

Le **Gradient Boosting** ajoute une seconde idée à l'arbre de décision simple : au lieu d'un seul arbre, on entraîne une séquence d'arbres, où chaque nouvel arbre est entraîné à corriger l'erreur résiduelle des arbres précédents (technique de descente de gradient dans l'espace des fonctions). Concrètement, XGBoost minimise à chaque étape :

```
Objectif = Σᵢ Loss(yᵢ, ŷᵢ) + Σₖ Ω(arbre_k)
```

où `Loss` est la log-loss (adaptée à la classification binaire « hausse/baisse »)  et `Ω` est un terme de régularisation (`reg_alpha`, `reg_lambda`, `gamma` du projet) qui pénalise la complexité de chaque arbre. C'est ce terme de régularisation, combiné à des arbres volontairement peu profonds (`max_depth=3`), qui permet à XGBoost de capturer des interactions non-linéaires **sans** mémoriser le bruit — à condition, précisément, que les hyperparamètres soient bridés comme le fait `XGB_PARAMS_CONSERVATIVE`.

### Pourquoi la Walk-Forward Validation est indispensable ici

Un backtest classique (split unique train/test, ou pire, k-fold cross-validation aléatoire) est **structurellement invalide en finance de séries temporelles**, pour deux raisons cumulées :

1. **Fuite temporelle directe** : si le split n'est pas chronologique, le modèle peut être entraîné sur des données postérieures à celles qu'il « prédit » — il a laissé fuiter de l'information du futur dans le passé, ne serait-ce qu'indirectement via des features normalisées sur l'ensemble de la période (ex : un Z-Score calculé sur toute la série avant le split).
2. **Concept drift** : même avec un split chronologique unique, un modèle entraîné une fois sur 2010-2020 et testé sur 2021-2026 sans jamais se ré-entraîner ignore que la dynamique du marché change (régimes de taux, composition sectorielle du NASDAQ 100, régime de volatilité post-2022). Le modèle devient obsolète progressivement, et un split unique ne le détecte pas.

La **Walk-Forward Validation** (implémentée dans `XGBWalkForwardEngine`) résout les deux : elle simule fidèlement le déploiement réel — entraîner sur `train_window` (5 ans) jours passés, prédire strictement les `test_window` (1 mois) jours suivants, puis faire glisser la fenêtre. Chaque prédiction est donc réellement Out-Of-Sample (le modèle qui l'a produite n'a jamais vu ces données, ni directement ni indirectement), et le modèle se ré-entraîne à chaque fenêtre, absorbant le concept drift au même rythme qu'il se déploierait en production.

### Lecture des métriques OOS annoncées (CAGR +12.44%, Win Rate 55.81%, Sharpe 0.446, Max DD -29.25%, Profit Factor 1.178)

Ces chiffres doivent être lus ensemble, pas isolément :

- **Win Rate 55.81%** avec un ratio R:R de 1:2 (SL = 1×ATR, TP = 2×ATR) donne une espérance mathématique par trade largement positive : le seuil de rentabilité avec ce ratio est un Win Rate de 33.3% (`1/(1+2)`), donc 55.81% laisse une marge confortable. C'est cohérent avec un Profit Factor > 1.
- **Profit Factor 1.178** est correct mais modeste (la littérature considère >1.5 comme bon, >2 comme excellent). Combiné au Win Rate ci-dessus, cela indique que les gains et pertes individuels sont probablement plus proches en magnitude que le ratio R:R théorique de 1:2 ne le suggère — vraisemblable si une partie des sorties se fait sur signal CASH avant d'atteindre le TP complet (sortie anticipée qui réduit le gain réalisé sous 2R), ou si le slippage réel (non modélisé, voir Étape 3) rogne le gain net.
- **Sharpe 0.446** est faible en absolu (un Sharpe > 1 est généralement visé pour une stratégie systématique), mais doit être comparé au Buy & Hold sur la même période (Sharpe ~0.30-0.46 selon l'actif d'après le README) : la stratégie n'est donc pas nettement supérieure au Buy & Hold en rendement ajusté du risque **sur cette mesure précise**, ce qui est cohérent avec le triple filtre anti-overfitting qui, par construction, sacrifie de l'edge brut pour de la robustesse.
- **Max Drawdown -29.25%**, quasi identique à celui du Buy & Hold NASDAQ 100 sur la même période (le README l'affiche autour de -29 à -54% selon l'actif) — c'est le point le plus critiquable des métriques actuelles : une stratégie qui filtre les trades sur la confiance du modèle et utilise un stop-loss systématique devrait, en théorie, réduire le drawdown par rapport au Buy & Hold pur. Le fait que ce ne soit pas nettement le cas suggère que le modèle continue de prendre des positions BUY (probabilité > 54%, un seuil bas) pendant les phases de forte volatilité baissière où le SL est justement le plus susceptible d'être touché en cascade (voir Étape 3, risques non couverts : VIX > 30).

**CAGR +12.44%** dépasse le Buy & Hold S&P 500 (+8.93% dans le README) mais reste inférieur au Buy & Hold NASDAQ 100 pur sur la même période (le notebook d'audit mesure ~15-18% de CAGR Buy & Hold sur la fenêtre holdout 2020-2026, cf. Étape 4). La lecture honnête : le système actuel **réduit le risque relatif** (Sharpe/Sortino/Calmar comparables ou légèrement meilleurs que le Buy & Hold selon les fenêtres) sans encore battre nettement le Buy & Hold en rendement brut sur le NASDAQ — ce qui est cohérent avec des hyperparamètres délibérément très conservateurs (`learning_rate=0.01`, `max_depth=3`) qui plafonnent la capacité du modèle à extraire tout le signal disponible. C'est exactement le compromis que l'Étape 4 (Axe 2) rééquilibre, sans relâcher les verrous anti-overfitting.

---

## Étape 3 — Opinion d'expert

### Points forts

Le triple verrou anti-overfitting (hyperparamètres bridés + régularisation + walk-forward strict) est appliqué avec sérieux et cohérence à travers tout le code, pas seulement dans un notebook isolé — `xgb_walkforward.py`, `retrain_ndx.py` et les scripts `notebooks/*.py` partagent tous la même constante `XGB_PARAMS_CONSERVATIVE`. Le ratio R:R 1:2 asymétrique est le bon réflexe pour une stratégie à Win Rate autour de 55% : il transforme un edge statistique modeste en espérance de gain confortable. La séparation `PaperBroker` (simulation) / `MT5Execution` (réel) / `AlpacaExecution` (réel alternatif) est une architecture saine pour tester avant d'engager du capital réel.

### Goulots d'étranglement (pourquoi la rentabilité stagne à +12%/an plutôt que +30-50%)

1. **Le sizing Kelly était décoratif** (voir Étape 1.4 et 4.3) — c'est à lui seul le principal goulot d'étranglement identifié : un système qui identifie correctement ses signaux à forte conviction (p > 60%) mais leur applique la même taille de position qu'un signal à 54% ne peut pas capturer l'edge différentiel entre ces deux cas. Le Half-Kelly dynamique implémenté à l'Axe 3 adresse directement ce point.
2. **Hyperparamètres volontairement très conservateurs** (`learning_rate=0.01`, `n_estimators=300`) — sur certains folds walk-forward, l'`early_stopping_rounds=30` interrompt l'entraînement avant convergence complète, ce qui sous-exploite la capacité du modèle. L'Axe 2 démontre (walk-forward réel, holdout jamais vu par le tuning) qu'un réglage légèrement moins conservateur, choisi par recherche plutôt qu'à la main, améliore l'AUC et le Profit Factor sans réintroduire d'overfitting visible sur le holdout.
3. **Seuil de confiance bas (54%)** — un seuil proche de 50% signifie que le modèle trade même quand son edge est ténu (marge de 4 points de probabilité). Combiné à un sizing uniforme (avant l'Axe 3), cela dilue la performance moyenne par trade.
4. **13 features, dont 3 à 4 sont éliminées par le filtre de corrélation** — le modèle de production dispose en réalité d'un espace de features plus réduit que ce que le README suggère, et ne capture explicitement ni l'interaction volume/volatilité, ni les régimes de volatilité relative, ni l'accélération du momentum (comblé par l'Axe 1).

### Risques non couverts

- **Slippage** : aucun coût de glissement n'est modélisé dans `PerformanceAnalyzer` ni dans `PaperBroker` — le PnL simulé suppose une exécution au prix de clôture ou au niveau SL/TP exact, ce qui est optimiste, en particulier pour un instrument à effet de levier (US100 sur XTB) en dehors des heures de forte liquidité (le signal se déclenche à 21h55, proche de la clôture US).
- **Frais de swap overnight** : les positions sont tenues plusieurs jours (walk-forward test_window = 21 jours, positions potentiellement ouvertes plusieurs séances), mais aucun coût de financement/swap n'apparaît dans le calcul du PnL — sur un CFD à effet de levier 1:2, ce coût peut être significatif sur des positions tenues plusieurs semaines.
- **Régimes de volatilité extrême (VIX > 30)** : rien dans le pipeline actuel ne coupe ou ne réduit l'exposition en cas de stress de marché généralisé — le modèle continue d'ouvrir des positions BUY dès que sa probabilité dépasse 54%, sans filtre de régime macro. C'est cohérent avec le Max Drawdown proche du Buy & Hold constaté en Étape 2. La feature `VIX_Proxy_Z` introduite à l'Axe 1 fournit l'ingrédient nécessaire pour construire un tel filtre côté modèle (le modèle peut apprendre à réduire ses probabilités de BUY quand `VIX_Proxy_Z` est extrême), mais un filtre de risque explicite et indépendant du modèle (coupe-circuit dur) n'a pas été ajouté dans cet audit — c'est la recommandation prioritaire pour la prochaine itération (voir Annexe).
- **Risque opérationnel de double-écriture** : `paper_broker.py` utilise un chemin JSON par défaut unique (`data/paper_portfolio.json`) partagé implicitement entre plusieurs scripts (`live_signal_high_pnl.py` est le seul appelant actuel, mais rien n'empêche un second script de le faire sans coordination) — pas de verrou de fichier, risque de corruption en cas d'exécution concurrente.

---

## Étape 4 — Auto-programmation des améliorations

Toutes les modifications ci-dessous ont été **exécutées et testées dans un environnement Python avec les mêmes versions de dépendances** (`xgboost`, `pandas`, `numpy`, `scikit-learn` installés depuis `requirements.txt`), avec la suite `pytest` existante relancée (4 passent, 3 skip pour absence de clés API/MT5 — pré-existant, non lié à cet audit) et un **walk-forward réel sur `data/raw/nasdaq100_ndx_historical.csv`** pour valider Axe 1 + Axe 2 avant de les livrer, plutôt que sur des données synthétiques.

### Axe 1 — Features & Signals (`src/features/feature_engineering.py`)

5 nouvelles features ajoutées (18 au total, `FEATURES_V2_ALL`), sans casser la compatibilité avec les modèles `.pkl` déjà entraînés (ils embarquent leur propre liste de features dans le pickle) :

| Feature | Ce qu'elle capture | Pourquoi |
|---|---|---|
| `Volume_Vol_Interaction` | `Volume_Ratio × Vol_20d` | Un pic de volume en régime déjà volatil est un signal plus fort qu'un pic de volume isolé — interaction explicite plutôt que laissée à la découverte de l'arbre. |
| `Vol_Regime_Pctile` | Rang percentile de `Vol_20d` sur 1 an glissant | Proxy de « régime VIX » construit sans dépendance externe fragile (pas de nouvel appel réseau dans le script live 21h55). |
| `ATR_Expansion` | ATR courant / ATR moyen 50j | Distingue explicitement régime calme (mean-reversion, RSI pertinent) vs régime de cascade (momentum), le distinguo pédagogique de l'Étape 2. |
| `Momentum_Accel` | Dérivée du `Momentum_20` sur 5 jours | Filtre d'impulsion : un momentum qui s'accélère à la hausse est un signal de breakout confirmé, différent d'un momentum élevé mais essoufflé. |
| `VIX_Proxy_Z` | Z-Score de `ATR_Expansion` sur 1 an | Équivalent interne d'un « VIX > 30 » relatif à l'actif tradé — ingrédient pour un futur filtre de coupe-circuit (voir Étape 3, risques non couverts). |

**Résultat mesuré** (voir `notebooks/12_audit_2026_v2_experiment.ipynb`) : après filtre anti-corrélation à ρ>0.90 sur les données réelles ^NDX, 3 des 5 nouvelles features survivent (`Vol_Regime_Pctile`, `ATR_Expansion`, `Momentum_Accel` — les deux autres sont éliminées comme redondantes avec `Volume_Ratio`/`Vol_10d`), et **`Vol_Regime_Pctile` et `Momentum_Accel` arrivent en tête du classement d'importance des features** du modèle V2 tuné, devant `Log_Return`. Ce ne sont donc pas des features ajoutées pour la forme : elles portent un signal réel et significatif sur ce dataset.

### Axe 2 — Hyperparamètres anti-overfitting (`src/models/xgb_walkforward.py`)

Deux ajouts :

1. **`XGB_PARAMS_V2`** : point de départ raisonné (pas un optimum), documenté ligne par ligne dans le code — `learning_rate` 0.01→0.02 avec `n_estimators` 300→500 (éviter la sous-convergence détectée sur certains folds), `gamma` 0.20→0.35 et `min_child_weight` 15→20 (compenser l'espace de features élargi par l'Axe 1).
2. **`tune_hyperparameters()`** : recherche par grille (`XGB_TUNING_GRID`, 32 combinaisons) via validation walk-forward **imbriquée** — c'est la vraie livraison de cet axe. La fonction impose explicitement que l'appelant ne lui passe qu'une tranche d'entraînement (jamais les données les plus récentes), documenté et appliqué dans `retrain_ndx_v2.py` et le notebook 12.

**Validation anti-fuite effectuée** : tuning sur les 75% de données les plus anciennes (jusqu'à 2020-01), évaluation walk-forward strictement sur les 25% restants (2020-01 → 2026-07, jamais vus par le tuning), même fenêtre d'entraînement (756 jours) pour les deux configurations comparées :

| Métrique (holdout 2020-01 → 2026-07, 78 fenêtres, 1 638 jours OOS) | Baseline (13 feats, params fixes) | V2 (18 feats, params tunés) |
|---|---|---|
| AUC | 0.5118 | 0.5209 |
| Win Rate | 57.12% | 58.43% |
| N Trades | 1 040 | 984 |
| CAGR | 17.99% | 28.21% |
| Sharpe | 0.650 | 1.135 |
| Max Drawdown | -25.60% | -23.23% |
| **Profit Factor** | 1.209 | **1.360** (objectif >1.30 atteint) |

Hyperparamètres retenus par `tune_hyperparameters()` sur ce dataset : `max_depth=4, learning_rate=0.01, subsample=0.60, colsample_bytree=0.60, gamma=0.20` (avec `min_child_weight=20`, `reg_alpha=0.1`, `reg_lambda=2.0` hérités de `XGB_PARAMS_V2`).

**Limites de cette validation, à connaître avant de déployer** : (a) une seule fenêtre holdout a été testée (2020-2026) — c'est une période qui inclut le COVID crash, le bear market 2022 et un fort rebond tech 2023-2025 ; les résultats sur une autre période historique pourraient différer, (b) le tuning n'a été relancé qu'une fois ; en production, il faudrait le ré-exécuter périodiquement à mesure que de nouvelles données arrivent (le script `retrain_ndx_v2.py` livré le fait automatiquement à chaque exécution), (c) `train_window=756` (3 ans) a été utilisé pour cette comparaison au lieu des 1260 (5 ans) de production, pour isoler l'effet features+hyperparamètres à fenêtre égale — un test avec `train_window=1260` donnerait des chiffres différents pour les deux configurations.

### Axe 3 — Money Management dynamique (`src/risk/kelly_sizer.py`, `src/paper_broker.py`, `src/execution/mt5_execution.py` via `live_signal_high_pnl.py`)

C'est le correctif le plus impactant de cet audit, car il ne change pas seulement un chiffre affiché mais **répare une déconnexion fonctionnelle** :

- `KellyPositionSizer.get_dynamic_lots(prob)` (nouveau) calcule le Kelly plein `f* = p − (1−p)/b` (avec `b` = ratio Risque/Récompense réel, 2.0 par défaut) puis applique un facteur Half-Kelly (0.50) ou Quarter-Kelly (0.25, paramétrable), **uniquement si `prob >= 58%`** (paramètre `dynamic_min_probability`, conforme au cahier des charges 58-60%) ; en dessous, le comportement conservateur existant (`get_lots`, table fixe) est conservé pour ne pas sur-risquer un edge incertain.
- `PaperBroker.open_position()` accepte désormais un `exposure_eur` explicite calculé par le Kelly dynamique, au lieu de toujours utiliser `capital × leverage` **indépendamment du sizing annoncé** (le bug identifié en résumé exécutif).
- `live_signal_high_pnl.py` transmet ce même `exposure_eur` (divisé par le levier MT5, puisque `compute_lots()` réapplique le levier en interne) à `MT5Execution.execute_signal(desired_capital_eur=...)`, qui pilotait déjà réellement le volume des ordres MT5 mais recevait jusqu'ici une constante fixe (`CAPITAL_EUR`) au lieu d'une valeur dépendante de la confiance du modèle.
- `daily_signal_xtb.py` utilise désormais la même instance `KellyPositionSizer` que `live_signal_high_pnl.py` (au lieu de sa table dupliquée et incohérente) — un même signal produit maintenant le même sizing quel que soit le script.

### Axe 4 — Tableau de bord (`src/live_signal_high_pnl.py`, `src/daily_signal_xtb.py`)

Les deux tableaux de bord terminal affichent désormais une section dédiée **KELLY CRITERION DYNAMIQUE** : mode actif (dynamique vs table fixe), ratio R:R utilisé, fraction de Kelly plein calculée, fraction réellement appliquée (Half/Quarter-Kelly) et exposition EUR résultante — les mêmes chiffres qui pilotent désormais réellement `PaperBroker` et `MT5Execution` (Axe 3), pas une valeur décorative déconnectée de l'exécution.

### Fichiers livrés

| Fichier | Nature |
|---|---|
| `src/data/twelvedata_fetcher.py` | Bugfix scale-mismatch (fallback yfinance/CSV) |
| `src/features/feature_engineering.py` | +5 features V2, `FEATURES_V2_ALL` |
| `src/models/xgb_walkforward.py` | `XGB_PARAMS_V2`, `XGB_TUNING_GRID`, `tune_hyperparameters()` |
| `src/risk/kelly_sizer.py` | Kelly dynamique Half/Quarter-Kelly (`get_dynamic_lots`, `full_report_dynamic`, etc.) |
| `src/paper_broker.py` | `exposure_eur` explicite (compatible ascendant) |
| `src/live_signal_high_pnl.py` | Câblage Kelly dynamique → PaperBroker + MT5, dashboard enrichi |
| `src/daily_signal_xtb.py` | Unification sur `KellyPositionSizer`, dashboard enrichi |
| `notebooks/retrain_ndx_v2.py` | Script de ré-entraînement V2 (modèle séparé, **n'écrase pas la production**) |
| `notebooks/12_audit_2026_v2_experiment.py` + `.ipynb` | Notebook d'expérimentation reproductible, protocole anti-fuite |

---

## Recommandations pour la suite (non implémentées dans cet audit, par prudence)

1. **Activer le modèle V2 volontairement** : `retrain_ndx_v2.py` sauvegarde dans `data/processed/xgb_nasdaq_v2_latest.pkl`, séparé du modèle de production. Ce choix est délibéré — un système qui exécute de l'argent réel via XTB ne doit jamais voir son modèle remplacé silencieusement par un script d'audit. Comparez ses métriques sur plusieurs exécutions/périodes avant de le promouvoir en production.
2. **Coupe-circuit VIX/macro explicite** : ajouter une règle dure (indépendante du modèle) qui réduit ou coupe l'exposition quand `VIX_Proxy_Z` (ou un VIX réel importé) dépasse un seuil, plutôt que de compter uniquement sur le modèle pour apprendre ce comportement.
3. **Modéliser slippage et swap** dans `PerformanceAnalyzer` et `PaperBroker`, même de façon approximative (ex : coût fixe en points par trade), pour que les métriques OOS soient plus proches de la réalité XTB.
4. **Élargir la validation de l'Axe 2** à plusieurs fenêtres holdout historiques (pas seulement 2020-2026) avant de considérer les hyperparamètres tunés comme définitifs.
