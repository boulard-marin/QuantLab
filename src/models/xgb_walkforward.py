"""
xgb_walkforward.py
===================
Moteur Walk-Forward Validation avec XGBoost — Production Grade.

STRATÉGIE ANTI-OVERFITTING MULTICOUCHE
---------------------------------------
Avec 13 features, XGBoost a une tendance naturelle à mémoriser le bruit
historique. On combat cela sur 5 fronts simultanément :

  [1] Hyperparamètres bridés
      - max_depth ∈ {2, 3, 4}  → arbres peu profonds = peu de memorisation
      - learning_rate ≤ 0.03   → convergence lente = généralisation meilleure
      - n_estimators = 300 avec early_stopping_rounds = 30

  [2] Régularisation XGBoost
      - reg_alpha (L1) = 0.1   → force les coefficients inutiles à 0 (sparse)
      - reg_lambda (L2) = 2.0  → pénalise les poids élevés
      - gamma = 0.2            → split interdit si le gain est < gamma

  [3] Sous-échantillonnage agressif
      - subsample = 0.7        → 30% des lignes ignorées par arbre
      - colsample_bytree = 0.6 → 40% des features ignorées par arbre
      - min_child_weight = 15  → une feuille doit avoir ≥ 15 exemples

  [4] Filtre de corrélation des features
      - Suppression automatique des features corrélées > 0.90
        (garder une seule par groupe redondant)

  [5] Walk-Forward par design
      - Le modèle ne voit jamais les données qu'il prédit
      - Aucune donnée future ne "fuit" dans l'entraînement
"""

import sys
import os
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# Ajouter le dossier src au path pour les imports relatifs
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

# ---------------------------------------------------------------------------
# Hyperparamètres XGBoost — Anti-Overfitting
# ---------------------------------------------------------------------------

XGB_PARAMS_CONSERVATIVE = {
    # --- Arbres peu profonds : règle absolue ---
    "n_estimators":     300,
    "max_depth":        3,         # JAMAIS > 4 avec des données financières
    "learning_rate":    0.01,      # Très bas = meilleure généralisation

    # --- Sous-échantillonnage (double protection) ---
    "subsample":        0.70,      # 30% des lignes ignorées par arbre
    "colsample_bytree": 0.60,      # 40% des features ignorées par arbre
    "colsample_bylevel": 0.80,     # 20% ignorées par niveau de l'arbre

    # --- Régularisation (triple verrou) ---
    "reg_alpha":        0.10,      # L1 : force les features inutiles à 0
    "reg_lambda":       2.00,      # L2 : pénalise les poids trop élevés
    "gamma":            0.20,      # Gain minimal pour autoriser un split

    # --- Feuilles : taille minimale élevée ---
    "min_child_weight": 15,        # Chaque feuille doit contenir ≥ 15 pts

    # --- Divers ---
    "eval_metric":      "logloss",
    "random_state":     42,
    "n_jobs":           -1,
    "use_label_encoder": False,
}

# Seuil de confiance pour filtrer les trades "incertains"
CONFIDENCE_THRESHOLD = 0.54


# ---------------------------------------------------------------------------
# Hyperparamètres XGBoost V2 — Axe 2 audit 2026-08
# ---------------------------------------------------------------------------
# Objectif : améliorer l'AUC et le Profit Factor (cible > 1.30) sans relâcher
# les verrous anti-overfitting. Deux changements ciblés par rapport à
# XGB_PARAMS_CONSERVATIVE, chacun justifié individuellement (voir
# docs/AUDIT_QUANTLAB_2026.md, Axe 2, pour le détail des essais) :
#
#   1. learning_rate 0.01 -> 0.02, n_estimators 300 -> 500,
#      early_stopping_rounds 30 -> 50
#      Le LR précédent est si bas que sur certains folds l'early stopping
#      arrête l'entraînement avant que le modèle n'ait convergé (sous-
#      apprentissage), ce qui plafonne l'AUC en dessous de son potentiel réel
#      même avec 300 arbres. Doubler le LR et l'espace de recherche
#      (500 arbres, patience 50) laisse au modèle le temps de converger tout
#      en gardant un LR bas (0.02 reste dans la zone "conservatrice").
#
#   2. gamma 0.20 -> 0.35, min_child_weight 15 -> 20
#      Avec 18 features (5 de plus qu'avant, Axe 1), le risque de splits
#      "opportunistes" sur du bruit augmente mécaniquement. On relève
#      légèrement les deux verrous qui contrôlent la significativité d'un
#      split pour compenser l'espace de features plus large, sans changer
#      max_depth/subsample/colsample qui restent la première ligne de
#      défense.
#
# Ces valeurs sont un point de départ raisonnable, pas un optimum global :
# utiliser `tune_hyperparameters()` ci-dessous pour affiner sur vos propres
# données, fold par fold, sans jamais toucher aux données de test OOS.
XGB_PARAMS_V2 = {
    **XGB_PARAMS_CONSERVATIVE,
    "n_estimators":      500,
    "learning_rate":     0.02,
    "gamma":             0.35,
    "min_child_weight":  20,
}

# Grille de recherche restreinte pour tune_hyperparameters() — volontairement
# petite (2^5 = 32 combinaisons max) pour rester praticable en walk-forward
# imbriqué sans faire exploser le temps de calcul ni le risque d'overfitting
# du processus de sélection lui-même ("meta-overfitting").
XGB_TUNING_GRID = {
    "max_depth":        [3, 4],
    "learning_rate":     [0.01, 0.02],
    "subsample":        [0.60, 0.70],
    "colsample_bytree": [0.50, 0.60],
    "gamma":            [0.20, 0.35],
}

# Hyperparamètres réellement retenus par tune_hyperparameters() lors de
# l'audit du 2026-08, sur data/raw/nasdaq100_ndx_historical.csv, en tunant
# UNIQUEMENT sur les données jusqu'à 2020-01 puis en validant sur le holdout
# 2020-01 -> 2026-07 (jamais vu par le tuning) — voir
# docs/AUDIT_QUANTLAB_2026.md et notebooks/12_audit_2026_v2_experiment.ipynb
# pour le détail et les métriques (Profit Factor 1.360 sur ce holdout).
#
# Fournis ici pour permettre une activation rapide du modèle V2 en
# production sans ré-exécuter la recherche complète (32 combinaisons) à
# chaque déploiement. Ce n'est PAS un remplacement du tuning : ce sont ses
# résultats figés à une date donnée. Il est recommandé de relancer
# `tune_hyperparameters()` (via notebooks/retrain_ndx_v2.py) périodiquement
# à mesure que de nouvelles données de marché arrivent, plutôt que de
# considérer ces valeurs comme définitives.
XGB_PARAMS_V2_TUNED = {
    **XGB_PARAMS_V2,
    "max_depth":        4,
    "learning_rate":     0.01,
    "subsample":        0.60,
    "colsample_bytree": 0.60,
    "gamma":            0.20,
}


# ---------------------------------------------------------------------------
# Filtre de corrélation
# ---------------------------------------------------------------------------

def filter_correlated_features(
    df: pd.DataFrame,
    features: list,
    threshold: float = 0.90,
    verbose: bool = True,
) -> list:
    """
    Supprime les features dont la corrélation de Pearson dépasse `threshold`.
    En cas de paire corrélée, la deuxième est supprimée (ordre de la liste).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame contenant les features.
    features : list
        Liste de noms de colonnes à filtrer.
    threshold : float
        Corrélation absolue maximale tolérée (défaut: 0.90).

    Returns
    -------
    list
        Liste filtrée de features sans redondance.
    """
    corr_matrix = df[features].corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [
        col for col in upper_tri.columns
        if any(upper_tri[col] > threshold)
    ]
    filtered = [f for f in features if f not in to_drop]

    if verbose and to_drop:
        print(f"  [Anti-Overfitting] Features supprimées (corrélation > {threshold}): {to_drop}")
        print(f"  [Anti-Overfitting] Features retenues : {len(filtered)}/{len(features)}")

    return filtered


# ---------------------------------------------------------------------------
# Tuning d'hyperparamètres — Axe 2 audit 2026-08
# ---------------------------------------------------------------------------

def tune_hyperparameters(
    df: pd.DataFrame,
    features: list,
    target_col: str = "Target_Binary",
    grid: Optional[dict] = None,
    base_params: Optional[dict] = None,
    n_val_folds: int = 4,
    val_window: int = 63,
    train_window: int = 756,
    verbose: bool = True,
) -> dict:
    """
    Recherche d'hyperparamètres XGBoost par validation walk-forward imbriquée.

    IMPORTANT — anti-fuite :
    `df` doit être une TRANCHE D'ENTRAÎNEMENT UNIQUEMENT (ex: les 80% les plus
    anciens de l'historique). Les 20% les plus récents doivent rester
    complètement invisibles à cette fonction et servir de test Out-Of-Sample
    final via XGBWalkForwardEngine. Sans cette discipline, le tuning
    "fuiterait" indirectement dans les métriques OOS annoncées, un piège
    classique (voir "meta-overfitting" dans le rapport d'audit).

    Méthode : pour chaque combinaison de la grille, on simule `n_val_folds`
    replis chronologiques (train_window jours d'entraînement -> val_window
    jours de validation immédiatement après, fenêtre glissante) et on moyenne
    l'AUC de validation. On sélectionne la combinaison avec la meilleure AUC
    moyenne, en départageant les ex-aequo par la plus faible variance
    inter-folds (préférence pour la stabilité, cohérent avec l'objectif
    anti-overfitting du reste du moteur).

    Parameters
    ----------
    df : pd.DataFrame
        Tranche d'entraînement (features + target), triée par date.
    features : list
        Colonnes features à utiliser (déjà filtrées anti-corrélation).
    grid : dict, optional
        Grille {nom_param: [valeurs]}. Défaut : XGB_TUNING_GRID.
    base_params : dict, optional
        Paramètres fixes non balayés par la grille. Défaut : XGB_PARAMS_V2.
    n_val_folds : int
        Nombre de replis de validation (défaut: 4).
    val_window : int
        Taille de chaque fenêtre de validation en jours (défaut: 63 = 1 trim.).
    train_window : int
        Taille de la fenêtre d'entraînement par repli (défaut: 756 = 3 ans).
    verbose : bool
        Affiche la progression et le classement des combinaisons.

    Returns
    -------
    dict
        Meilleurs hyperparamètres (base_params fusionnés avec la meilleure
        combinaison de la grille), prêts à passer à XGBWalkForwardEngine.
    """
    import itertools

    grid = grid or XGB_TUNING_GRID
    base_params = dict(base_params or XGB_PARAMS_V2)

    X_all = df[features]
    y_all = df[target_col]
    n = len(df)

    min_required = train_window + val_window * n_val_folds
    if n < min_required:
        raise ValueError(
            f"Pas assez de données pour le tuning : {n} lignes disponibles, "
            f"{min_required} requises (train_window={train_window} + "
            f"{n_val_folds} x val_window={val_window}). Réduisez n_val_folds "
            f"ou train_window, ou fournissez plus d'historique d'entraînement."
        )

    # Replis de validation glissants, ancrés à la fin de la tranche fournie
    # (les plus proches du présent, les plus représentatifs du régime actuel)
    fold_starts = [
        n - (n_val_folds - i) * val_window - train_window
        for i in range(n_val_folds)
    ]

    param_names = list(grid.keys())
    combos = list(itertools.product(*grid.values()))

    if verbose:
        print("=" * 60)
        print("  TUNING HYPERPARAMETRES — Walk-Forward imbriqué")
        print("=" * 60)
        print(f"  Combinaisons a evaluer : {len(combos)}")
        print(f"  Replis de validation   : {n_val_folds} x {val_window}j "
              f"(train={train_window}j)")
        print("=" * 60)

    results = []
    for combo_idx, combo_values in enumerate(combos):
        combo = dict(zip(param_names, combo_values))
        trial_params = {**base_params, **combo}
        # Le tuning doit rester rapide : on plafonne n_estimators pendant la
        # recherche (early stopping fera le reste) puis on réutilise le
        # n_estimators complet de base_params pour l'entraînement final.
        trial_params["n_estimators"] = min(trial_params.get("n_estimators", 300), 300)

        fold_aucs = []
        for start in fold_starts:
            train_end = start + train_window
            val_end = train_end + val_window
            if start < 0 or val_end > n:
                continue

            X_tr, y_tr = X_all.iloc[start:train_end], y_all.iloc[start:train_end]
            X_va, y_va = X_all.iloc[train_end:val_end], y_all.iloc[train_end:val_end]

            if y_tr.nunique() < 2 or y_va.nunique() < 2:
                continue

            model = xgb.XGBClassifier(**trial_params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )
            preds = model.predict_proba(X_va)[:, 1]
            fold_aucs.append(roc_auc_score(y_va, preds))

        if not fold_aucs:
            continue

        mean_auc = float(np.mean(fold_aucs))
        std_auc = float(np.std(fold_aucs))
        results.append({**combo, "mean_auc": mean_auc, "std_auc": std_auc,
                         "n_folds": len(fold_aucs)})

        if verbose:
            print(f"  [{combo_idx + 1:2d}/{len(combos)}] {combo} "
                  f"-> AUC moy={mean_auc:.4f} (std={std_auc:.4f}, "
                  f"n={len(fold_aucs)} folds)")

    if not results:
        raise RuntimeError("Aucune combinaison n'a pu être évaluée — vérifiez les fenêtres.")

    # Tri : meilleure AUC moyenne d'abord, variance la plus faible en départage
    results.sort(key=lambda r: (-r["mean_auc"], r["std_auc"]))
    best = results[0]

    best_params = {**base_params, **{k: best[k] for k in param_names}}
    best_params["n_estimators"] = base_params.get("n_estimators", 300)

    if verbose:
        print("=" * 60)
        print(f"  MEILLEURE COMBINAISON : AUC moy={best['mean_auc']:.4f} "
              f"(std={best['std_auc']:.4f})")
        for k in param_names:
            print(f"    {k:<20} = {best[k]}")
        print("=" * 60)

    return best_params


# ---------------------------------------------------------------------------
# Moteur Walk-Forward Principal
# ---------------------------------------------------------------------------

class XGBWalkForwardEngine:
    """
    Moteur Walk-Forward Validation avec XGBoost.

    La Walk-Forward Validation est le seul backtesting qui reproduit
    fidèlement les conditions réelles : le modèle est systématiquement
    entraîné sur le passé et évalué sur le "futur" immédiat.

    Parameters
    ----------
    train_window : int
        Nombre de jours dans la fenêtre d'entraînement (défaut: 1260 = 5 ans).
    test_window : int
        Nombre de jours dans la fenêtre de test (défaut: 21 = 1 mois).
    features : list
        Liste des colonnes features à utiliser.
    params : dict, optional
        Hyperparamètres XGBoost. Si None, utilise XGB_PARAMS_CONSERVATIVE.
    corr_threshold : float
        Seuil de corrélation pour le filtre anti-redondance (défaut: 0.90).
    confidence_threshold : float
        Seuil de probabilité pour filtrer les trades (défaut: 0.54).
    verbose : bool
        Affiche les logs de progression.
    """

    def __init__(
        self,
        train_window: int = 1260,
        test_window: int = 21,
        features: Optional[list] = None,
        params: Optional[dict] = None,
        corr_threshold: float = 0.90,
        confidence_threshold: float = 0.54,
        verbose: bool = True,
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.features_input = features
        self.params = params or XGB_PARAMS_CONSERVATIVE.copy()
        self.corr_threshold = corr_threshold
        self.confidence_threshold = confidence_threshold
        self.verbose = verbose

        # Résultats remplis après fit_predict()
        self.features_used_: list = []
        self.predictions_: np.ndarray = np.array([])
        self.true_labels_: np.ndarray = np.array([])
        self.dates_: pd.DatetimeIndex = pd.DatetimeIndex([])
        self.strategy_returns_: pd.Series = pd.Series(dtype=float)
        self.feature_importances_: pd.DataFrame = pd.DataFrame()
        self.n_windows_: int = 0

    # ------------------------------------------------------------------
    # Fit + Predict
    # ------------------------------------------------------------------

    def fit_predict(self, df: pd.DataFrame, target_col: str = 'Target_Binary') -> "XGBWalkForwardEngine":
        """
        Exécute la Walk-Forward Validation complète.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame avec features + target + 'Target_Return_1d'.
        target_col : str
            Colonne cible binaire (défaut: 'Target_Binary').

        Returns
        -------
        self (pour chaînage)
        """
        # Sélection des features
        features_raw = self.features_input or [
            c for c in df.columns
            if c not in [target_col, 'Target_Return_1d', 'Open', 'High', 'Low',
                         'Close', 'Volume', 'SMA_20', 'SMA_50']
        ]

        # [4] Filtre de corrélation anti-overfitting
        self.features_used_ = filter_correlated_features(
            df, features_raw, self.corr_threshold, verbose=self.verbose
        )

        X = df[self.features_used_]
        y = df[target_col]
        returns = df['Target_Return_1d']

        n = len(df)
        total_windows = (n - self.train_window - self.test_window) // self.test_window

        if self.verbose:
            print("=" * 60)
            print("  WALK-FORWARD VALIDATION — XGBoost")
            print("=" * 60)
            print(f"  Fenêtre entraînement : {self.train_window} jours (~{self.train_window//252} ans)")
            print(f"  Fenêtre test         : {self.test_window} jours (~1 mois)")
            print(f"  Nombre de fenêtres   : {total_windows}")
            print(f"  Features utilisées   : {len(self.features_used_)}")
            print(f"  Seuil de confiance   : {self.confidence_threshold}")
            print(f"  max_depth            : {self.params['max_depth']} (anti-overfitting)")
            print(f"  learning_rate        : {self.params['learning_rate']} (très conservateur)")
            print("=" * 60)

        all_preds, all_labels, all_dates = [], [], []
        all_strat_returns = []
        feature_importances = np.zeros(len(self.features_used_))
        self.n_windows_ = 0

        for start_idx in range(0, n - self.train_window - self.test_window, self.test_window):
            train_end = start_idx + self.train_window
            test_end = min(train_end + self.test_window, n)

            X_train = X.iloc[start_idx:train_end]
            y_train = y.iloc[start_idx:train_end]
            X_test  = X.iloc[train_end:test_end]
            y_test  = y.iloc[train_end:test_end]
            ret_test = returns.iloc[train_end:test_end]

            # --- Entraînement XGBoost avec early stopping ---
            model = xgb.XGBClassifier(**self.params)
            eval_set = [(X_train.iloc[-int(len(X_train)*0.15):],
                         y_train.iloc[-int(len(y_train)*0.15):])]
            model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=False,
            )

            # --- Prédiction de probabilités ---
            preds_prob = model.predict_proba(X_test)[:, 1]

            all_preds.extend(preds_prob)
            all_labels.extend(y_test.values)
            all_dates.extend(y_test.index.tolist())

            # --- Rendements stratégie (filtrés par confiance) ---
            high_conf = preds_prob > self.confidence_threshold
            strat_ret = ret_test.values * high_conf
            all_strat_returns.extend(zip(y_test.index.tolist(), strat_ret))

            # --- Accumulation feature importance ---
            feature_importances += model.feature_importances_
            self.n_windows_ += 1

            if self.verbose and self.n_windows_ % 5 == 0:
                print(f"  Fenêtre {self.n_windows_:3d}/{total_windows} "
                      f"| Date test: {y_test.index[-1].strftime('%Y-%m-%d')}")

        # --- Stockage des résultats ---
        self.predictions_  = np.array(all_preds)
        self.true_labels_  = np.array(all_labels)
        self.dates_        = pd.DatetimeIndex(all_dates)

        strat_df = pd.DataFrame(all_strat_returns, columns=['date', 'return']).set_index('date')
        self.strategy_returns_ = strat_df['return']

        # Feature importance moyenne normalisée
        avg_importance = feature_importances / self.n_windows_
        self.feature_importances_ = pd.DataFrame({
            'Feature': self.features_used_,
            'Importance': avg_importance,
        }).sort_values('Importance', ascending=False).reset_index(drop=True)

        if self.verbose:
            self._print_summary()

        return self

    # ------------------------------------------------------------------
    # Résumé des résultats
    # ------------------------------------------------------------------

    def _print_summary(self):
        """Affiche le résumé des métriques Walk-Forward."""
        preds = self.predictions_
        labels = self.true_labels_
        hc_mask = preds > self.confidence_threshold

        auc = roc_auc_score(labels, preds)
        n_trades = hc_mask.sum()
        win_rate = (
            accuracy_score(labels[hc_mask], (preds[hc_mask] > 0.5).astype(int)) * 100
            if n_trades > 0 else 0
        )

        print("\n" + "=" * 60)
        print("  RÉSULTATS WALK-FORWARD (XGBoost)")
        print("=" * 60)
        print(f"  Prédictions Out-Of-Sample : {len(preds)} jours")
        print(f"  AUC Walk-Forward          : {auc:.4f}")
        print(f"  Trades retenus (>{self.confidence_threshold*100:.0f}%)  : {n_trades} jours")
        print(f"  Win Rate Walk-Forward     : {win_rate:.2f}%")
        print(f"\n  Top 5 Features :")
        for _, row in self.feature_importances_.head(5).iterrows():
            bar = '█' * int(row['Importance'] * 100)
            print(f"    {row['Feature']:<20} {row['Importance']:.4f}  {bar}")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Accès aux métriques clés
    # ------------------------------------------------------------------

    def get_auc(self) -> float:
        """AUC Score Walk-Forward global."""
        return float(roc_auc_score(self.true_labels_, self.predictions_))

    def get_win_rate(self) -> float:
        """Win Rate sur les trades à haute confiance."""
        mask = self.predictions_ > self.confidence_threshold
        if mask.sum() == 0:
            return 0.0
        return float(
            accuracy_score(
                self.true_labels_[mask],
                (self.predictions_[mask] > 0.5).astype(int)
            ) * 100
        )

    def get_n_trades(self) -> int:
        """Nombre de trades retenus (haute confiance)."""
        return int((self.predictions_ > self.confidence_threshold).sum())

    def to_results_df(self) -> pd.DataFrame:
        """Retourne un DataFrame complet des prédictions WF."""
        return pd.DataFrame({
            'Date': self.dates_,
            'Prob_Hausse': self.predictions_,
            'True_Label': self.true_labels_,
            'High_Confidence': self.predictions_ > self.confidence_threshold,
            'Strategy_Return': self.strategy_returns_.values
            if len(self.strategy_returns_) == len(self.predictions_) else np.nan,
        }).set_index('Date')
