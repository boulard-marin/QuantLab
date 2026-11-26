# -*- coding: utf-8 -*-
"""
daily_signal_xtb.py
====================
Signal quotidien NASDAQ 100 - Mode 100% Manuel XTB (xStation 5, ~22h15)
Version : 3.0 - Simplifie (audit 2026-08) - modele V2 - yfinance uniquement.

SIMPLIFICATION 2026-08 (à la demande de l'utilisateur)
--------------------------------------------------------
Ce script est le SEUL point d'entrée du projet en usage réel : tous les
ordres sont passés manuellement dans xStation 5, aucun broker n'est piloté
automatiquement. En conséquence :
  - Aucune dépendance à MetaTrader 5 ni à Twelve Data (ni ici, ni via un
    import transitif) : uniquement yfinance pour les données de marché.
  - Les modules live_signal_high_pnl.py, paper_broker.py,
    execution/mt5_execution.py, execution/alpaca_execution.py et
    data/twelvedata_fetcher.py ont été archivés dans archive_legacy_2026-08/
    (voir ce dossier pour les réactiver si un jour un flux automatique est
    souhaité — rien n'est supprimé, juste sorti du chemin actif).

Dépendances : yfinance, xgboost, pandas, numpy
Modèle      : models/saved_models/xgb_nasdaq_v2_latest.pkl (V2, priorité)
              ou data/processed/xgb_nasdaq_v2_latest.pkl
              Repli automatique sur le modèle V1 (xgb_nasdaq_latest.pkl) si
              le modèle V2 est absent, pour ne jamais bloquer le signal du
              soir en cas de problème de ré-entraînement.

Usage
-----
    python src/daily_signal_xtb.py

Pipeline :
  1. Télécharge l'historique frais du NASDAQ 100 via yfinance (^NDX),
     avec repli automatique si la bougie du jour n'est pas encore publiée
     (fréquent à 22h15, juste après la clôture US).
  2. Calcule les features techniques (build_feature_set, V2 = 18 features)
  3. Charge le modèle XGBoost V2 entraîné
  4. Calcule la probabilité de rebond → verdict BUY / CASH
  5. Calcule l'ATR(14) brut, les niveaux SL / TP exacts, et le sizing
     Kelly dynamique (Half/Quarter-Kelly)
  6. Affiche le rapport d'action pour xStation 5 (niveaux à copier-coller)
  7. Journalise le signal dans data/daily_signals_history.json
"""

import sys
import os
import json
import pickle
import warnings
from pathlib import Path
from datetime import datetime

# Force UTF-8 sur stdout/stderr pour eviter cp1252 sur Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chemins du projet
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH     = str(PROJECT_ROOT / "src")

# Recherche du modèle : V2 (audit 2026-08) en priorité, repli sur V1 si absent.
# Le repli V1 est volontaire : un problème de ré-entraînement du modèle V2 ne
# doit jamais empêcher le signal du soir de s'afficher.
MODEL_PATHS = [
    PROJECT_ROOT / "models" / "saved_models" / "xgb_nasdaq_v2_latest.pkl",
    PROJECT_ROOT / "data"   / "processed"    / "xgb_nasdaq_v2_latest.pkl",
    PROJECT_ROOT / "models" / "saved_models" / "xgb_nasdaq_latest.pkl",
    PROJECT_ROOT / "data"   / "processed"    / "xgb_nasdaq_latest.pkl",
]

HISTORY_FILE = PROJECT_ROOT / "data" / "daily_signals_history.json"

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from features.feature_engineering import build_feature_set, FEATURES_ENRICHED
from risk.kelly_sizer import KellyPositionSizer

# ---------------------------------------------------------------------------
# Paramètres Stratégie
# ---------------------------------------------------------------------------
CONFIDENCE_THRESH = 0.54     # Seuil BUY minimum
CAPITAL_EUR       = 1_000.0  # Capital de référence en EUR
SYMBOL_YF         = "^NDX"   # Indice NASDAQ 100 brut (~28 000 pts) - yfinance
SYMBOL_XTB        = "US100"  # Ticker dans xStation 5

# --- Sizing Kelly dynamique (Axe 3, audit 2026-08) ---
DYNAMIC_MIN_PROBABILITY = 0.58
DYNAMIC_KELLY_VARIANT   = "half"
RISK_REWARD_RATIO       = 2.0

# BUGFIX (audit 2026-08) : ce script avait sa PROPRE table de sizing en dur
# (0.01/0.02 lots, seuil 58%), différente de celle de risk/kelly_sizer.py
# (0.01/0.02/0.03 lots, seuils 54/57/60%) utilisée par live_signal_high_pnl.py.
# Résultat : selon le script lancé, le MÊME signal à la MÊME probabilité
# recevait un sizing différent, sans que ce soit documenté ni voulu. On
# utilise désormais l'unique source de vérité KellyPositionSizer (avec son
# sizing Kelly dynamique Half/Quarter-Kelly) pour les deux scripts.
_kelly_mgr = KellyPositionSizer(
    capital=CAPITAL_EUR,
    confidence_threshold=CONFIDENCE_THRESH,
    dynamic_min_probability=DYNAMIC_MIN_PROBABILITY,
    dynamic_kelly_variant=DYNAMIC_KELLY_VARIANT,
    risk_reward_ratio=RISK_REWARD_RATIO,
)


# ---------------------------------------------------------------------------
# Couleurs ANSI Terminal
# ---------------------------------------------------------------------------
class C:
    GREEN   = "\033[92m"
    RED     = "\033[91m"
    YELLOW  = "\033[93m"
    CYAN    = "\033[96m"
    MAGENTA = "\033[95m"
    WHITE   = "\033[97m"
    BOLD    = "\033[1m"
    RESET   = "\033[0m"
    DIM     = "\033[2m"


def clr(text: str, *codes) -> str:
    return "".join(codes) + str(text) + C.RESET


def sep(char="-", width=62) -> str:
    return clr(char * width, C.DIM)


def hdr(title: str, width=62) -> str:
    inner = f"  {title}  "
    pad   = (width - len(inner)) // 2
    line  = "-" * pad + inner + "-" * (width - pad - len(inner))
    return clr(line, C.CYAN, C.BOLD)


def row(label: str, value: str, val_color: str = C.WHITE) -> str:
    return f"  {clr(label + ' :', C.DIM):<34}{clr(value, val_color, C.BOLD)}"


# ---------------------------------------------------------------------------
# 1. Téléchargement des données (yfinance)
# ---------------------------------------------------------------------------

def fetch_market_data(
    symbol: str = SYMBOL_YF,
    lookback_years: int = 7,
    max_retries: int = 3,
    retry_wait_seconds: int = 45,
) -> pd.DataFrame:
    """
    Télécharge l'historique OHLCV via yfinance.
    Utilise yf.download(period=) pour éviter le bug NaN du dernier jour avec start/end.
    Fallback sur QQQ si ^NDX retourne des données trop anciennes (> 5 jours calendaires).

    FIABILITE BOUGIE DU JOUR (audit 2026-08) — Ce script est lancé à 22h15,
    peu après la clôture US (~22h00 heure française, été comme hiver). Yahoo
    Finance publie parfois la bougie journalière avec quelques minutes de
    retard après la clôture. Si la dernière bougie récupérée n'est PAS celle
    d'aujourd'hui alors qu'on est un jour de semaine, on retente
    automatiquement `max_retries` fois (toutes les `retry_wait_seconds`
    secondes) avant d'abandonner et de continuer avec un avertissement bien
    visible plutôt que de présenter silencieusement une bougie de la veille
    comme si elle était celle du soir.

    Retourne un DataFrame [Open, High, Low, Close, Volume].
    """
    import time

    period_str = f"{lookback_years}y"

    def _download(sym: str) -> pd.DataFrame:
        raw = yf.download(sym, period=period_str, interval="1d",
                          auto_adjust=True, progress=False)
        if raw.empty:
            return pd.DataFrame()
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
        raw = raw[cols].copy()
        raw.dropna(subset=["Close"], inplace=True)
        return raw

    today = datetime.today().date()
    is_weekday = today.weekday() < 5  # 0=Lundi ... 4=Vendredi

    df = pd.DataFrame()
    for attempt in range(1, max_retries + 2):  # 1 tentative initiale + retries
        label = "Téléchargement" if attempt == 1 else f"Nouvelle tentative ({attempt - 1}/{max_retries})"
        print(clr(f"  [yfinance] {label} {symbol} ({lookback_years} ans)...", C.DIM))
        df = _download(symbol)

        if df.empty:
            raise ValueError(f"yfinance : aucune donnée valide pour {symbol}.")

        last_date = df.index[-1].date()
        if last_date >= today or not is_weekday or attempt > max_retries:
            break

        print(clr(
            f"  [!] Derniere bougie = {last_date} (pas encore celle d'aujourd'hui "
            f"{today}). Yahoo Finance publie parfois avec quelques minutes de "
            f"retard apres la cloture -> nouvelle tentative dans {retry_wait_seconds}s...",
            C.YELLOW,
        ))
        time.sleep(retry_wait_seconds)

    last_date  = df.index[-1].date()
    delta_days = (today - last_date).days

    # --- Fallback QQQ si données trop anciennes (> 5 jours calendaires) ---
    if delta_days > 5:
        print(clr(
            f"  [!] {symbol} : dernière bougie trop ancienne ({last_date}, "
            f"{delta_days}j). Fallback QQQ en cours...",
            C.YELLOW,
        ))
        df_qqq = _download("QQQ")
        if not df_qqq.empty and (today - df_qqq.index[-1].date()).days < delta_days:
            common = df.index.intersection(df_qqq.index)
            if len(common) > 0:
                ratio    = df.loc[common[-1], "Close"] / df_qqq.loc[common[-1], "Close"]
                new_rows = df_qqq.loc[df_qqq.index > df.index[-1]].copy()
                for col in ["Open", "High", "Low", "Close"]:
                    if col in new_rows.columns:
                        new_rows[col] = new_rows[col] * ratio
                df = pd.concat([df, new_rows])
                last_date  = df.index[-1].date()
                delta_days = (today - last_date).days
                print(clr(
                    f"  [OK] Fallback QQQ → {len(new_rows)} bougie(s) ajoutée(s) "
                    f"(ratio ×{ratio:.2f})",
                    C.GREEN,
                ))

    # ^NDX n'a pas de volume reel -> on remplace les zeros par NaN
    if "Volume" in df.columns and df["Volume"].sum() == 0:
        df["Volume"] = float("nan")

    freshness_color = C.GREEN if delta_days <= 0 else (C.YELLOW if delta_days <= 3 else C.RED)
    print(clr(
        f"  [OK] {len(df)} barres chargées "
        f"({df.index[0].date()} → {last_date})",
        freshness_color,
    ))

    if is_weekday and last_date < today:
        print(clr(
            f"\n  {'!' * 58}\n"
            f"  [ATTENTION] La derniere bougie disponible date du {last_date},\n"
            f"  PAS d'aujourd'hui ({today}), malgre {max_retries} tentative(s).\n"
            f"  Yahoo Finance n'a probablement pas encore publie la cloture du\n"
            f"  soir. Le signal ci-dessous est calcule sur des donnees d'HIER.\n"
            f"  Recommande : relancez ce script dans quelques minutes.\n"
            f"  {'!' * 58}\n",
            C.RED, C.BOLD,
        ))
    elif delta_days > 3:
        print(clr(
            f"  ⚠️  Données vieilles de {delta_days} jours — marché fermé (week-end/férié).",
            C.YELLOW,
        ))

    return df


# ---------------------------------------------------------------------------
# 2. ATR brut (en points absolus de prix)
# ---------------------------------------------------------------------------

def compute_atr_raw(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR Wilder en valeur absolue de prix (EWM span=period)."""
    hl  = df["High"] - df["Low"]
    hpc = (df["High"] - df["Close"].shift(1)).abs()
    lpc = (df["Low"]  - df["Close"].shift(1)).abs()
    tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    atr.name = f"ATR_{period}"
    return atr


# ---------------------------------------------------------------------------
# 3. Chargement du modèle XGBoost
# ---------------------------------------------------------------------------

def load_model() -> tuple:
    """
    Charge le modèle XGBoost sauvegardé (V2 en priorité, voir MODEL_PATHS).
    Retourne (model, features_list, trained_on_str, version_str).
    """
    model_path = None
    for path in MODEL_PATHS:
        if path.exists():
            model_path = path
            break

    if model_path is None:
        raise FileNotFoundError(
            "Modele introuvable. Chemins recherches :\n"
            + "\n".join(f"  - {p}" for p in MODEL_PATHS)
            + "\n\nEntraine d'abord le modele V2 avec :\n"
            + "  python notebooks/retrain_ndx_v2.py"
        )

    print(clr(f"  [Modele] {model_path.relative_to(PROJECT_ROOT)}", C.DIM))
    with open(model_path, "rb") as f:
        saved = pickle.load(f)

    model      = saved["model"]
    features   = saved.get("features", FEATURES_ENRICHED)
    trained_on = saved.get("trained_on", "N/A")
    version    = saved.get("version", "v1 (pre-audit)")
    is_v2      = "v2" in str(model_path.name).lower()
    print(clr(
        f"  [OK] Modele charge (entraine le : {trained_on}, version : {version})",
        C.GREEN if is_v2 else C.YELLOW,
    ))
    if not is_v2:
        print(clr(
            "  [!] Modele V2 introuvable -> repli sur le modele V1. "
            "Lancez notebooks/retrain_ndx_v2.py pour reactiver la V2.",
            C.YELLOW,
        ))
    return model, features, trained_on, version


# ---------------------------------------------------------------------------
# 4. Sizing XTB — délégué à KellyPositionSizer (voir _kelly_mgr ci-dessus)
# ---------------------------------------------------------------------------

def get_lots(prob: float) -> float:
    """Retourne le nombre de micro-lots selon la probabilité (Kelly dynamique)."""
    return _kelly_mgr.get_dynamic_lots(prob)


def get_verdict(prob: float) -> str:
    return _kelly_mgr.get_verdict(prob)


def get_kelly_report(prob: float) -> dict:
    """Rapport complet du sizing Kelly dynamique (Axe 3, audit 2026-08)."""
    return _kelly_mgr.full_report_dynamic(prob)


# ---------------------------------------------------------------------------
# 5. Journalisation JSON
# ---------------------------------------------------------------------------

def log_signal(record: dict) -> None:
    """Ajoute le signal du jour dans data/daily_signals_history.json."""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    history: list = []
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except (json.JSONDecodeError, ValueError):
            history = []

    # Evite doublon meme jour
    today   = record["date"]
    history = [h for h in history if h.get("date") != today]
    history.append(record)
    history.sort(key=lambda x: x["date"])

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(clr(
        f"  [OK] Signal journalise -> {HISTORY_FILE.relative_to(PROJECT_ROOT)}",
        C.DIM,
    ))


# ---------------------------------------------------------------------------
# 6. Rapport d'action XTB (terminal)
# ---------------------------------------------------------------------------

def print_xtb_report(
    date_str:   str,
    close:      float,
    high:       float,
    low:        float,
    atr_raw:    float,
    prob:       float,
    verdict:    str,
    sl:         float,
    tp:         float,
    lots:       float,
    trained_on: str = "N/A",
    kelly_report: dict = None,
    model_version: str = "N/A",
) -> None:
    """Affiche le rapport complet d'action XTB dans le terminal."""

    W   = 62
    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    sig_color  = C.GREEN if verdict == "BUY" else C.RED
    prob_color = (
        C.GREEN  if prob >= 0.58 else
        C.YELLOW if prob >= CONFIDENCE_THRESH else
        C.RED
    )

    sl_pct  = (close - sl) / close * 100
    tp_pct  = (tp - close) / close * 100
    # BUGFIX (audit 2026-08) : l'exposition affichée utilisait toujours un
    # levier fixe x2 indépendamment du sizing Kelly réel. Si le rapport Kelly
    # dynamique est disponible, on affiche l'exposition EUR qu'il calcule
    # réellement (Half/Quarter-Kelly) ; sinon on retombe sur l'ancienne
    # formule pour compatibilité.
    exp_eur = kelly_report["exposure_eur"] if kelly_report else lots * CAPITAL_EUR * 2

    lines = [
        "",
        clr("=" * W, C.CYAN),
        clr("  QuantLab  |  Signal XTB Semi-Automatique  |  NASDAQ 100", C.BOLD, C.WHITE),
        clr(f"  {now}  |  Source : yfinance ({SYMBOL_YF} -> US100)", C.DIM),
        clr("=" * W, C.CYAN),
        "",

        # --- Section Marche ---
        hdr("MARCHE DU JOUR -- ^NDX / US100 (~28 000 pts)", W),
        row("Actif  yfinance / XTB",  f"{SYMBOL_YF}  /  {SYMBOL_XTB}"),
        row("Date bougie analysee",   date_str),
        row("Cloture ^NDX (pts)",     f"{close:,.2f} pts"),
        row("Haut / Bas du jour",     f"{high:,.2f}  /  {low:,.2f} pts"),
        row("ATR(14) brut",           f"{atr_raw:,.2f} pts  ({atr_raw/close*100:.2f}% du close)"),
        "",

        # --- Signal XGBoost ---
        hdr("SIGNAL XGBOOST", W),
        row("Modele",                  model_version,
            C.GREEN if "v2" in model_version.lower() else C.YELLOW),
        row("Entraine le",             trained_on),
        row("Probabilite de rebond",   f"{prob*100:.1f}%", prob_color),
        row("Seuil activation BUY",    f"{CONFIDENCE_THRESH*100:.0f}%", C.DIM),
        row("Verdict",
            "[BUY]  LONG US100" if verdict == "BUY" else "[CASH] Aucune position",
            sig_color),
        "",
    ]

    # --- Bloc BUY ---
    if verdict == "BUY":
        lines += [
            hdr("ACTION MANUELLE  --  COPIER DANS xSTATION 5", W),
            sep("-", W),
            row("  Actif a chercher",         f"{SYMBOL_XTB}", C.YELLOW),
            row("  Action",                   "ACHETER  (LONG)", C.GREEN),
            row("  Volume",                   f"{lots:.2f} micro-lots", C.GREEN),
            row("  Prix indicatif ^NDX",       f"{close:,.2f} pts"),
            sep("-", W),
            row("  STOP-LOSS  (SL) -- saisir",
                f"{sl:,.2f} pts   (-{sl_pct:.2f}%  = -{atr_raw:,.0f} pts)",
                C.RED),
            row("  TAKE-PROFIT (TP) -- saisir",
                f"{tp:,.2f} pts   (+{tp_pct:.2f}%  = +{atr_raw*2:,.0f} pts)",
                C.GREEN),
            sep("-", W),
            row("  Exposition totale",         f"~{exp_eur:,.0f} EUR", C.YELLOW),
            row("  Ratio Risque / Recompense", "1 : 2   (SL = 1xATR  /  TP = 2xATR)"),
            "",
        ]

        # --- Bloc Kelly Dynamique (Axe 3, audit 2026-08) ---
        if kelly_report:
            active = kelly_report.get("dynamic_sizing_active", False)
            variant_label = {
                "half": "Half-Kelly (f x 0.50)",
                "quarter": "Quarter-Kelly (f x 0.25)",
                "table-fixe": "Table fixe (proba < seuil dynamique)",
            }.get(kelly_report.get("kelly_variant"), "N/A")
            lines += [
                hdr("KELLY CRITERION DYNAMIQUE", W),
                sep("-", W),
                row("Mode actif",
                    "KELLY DYNAMIQUE" if active else "Table fixe (proba < seuil)",
                    C.MAGENTA if active else C.DIM),
                row("Kelly plein (f*)", f"{kelly_report['kelly_full_fraction']*100:.1f}% du capital"),
                row("Fraction appliquee", variant_label),
                row("Fraction reelle", f"{kelly_report['kelly_applied_fraction']*100:.2f}% du capital",
                    C.MAGENTA if active else C.DIM),
                "",
            ]
            if active:
                lines += [
                    clr(
                        f"  [!] SIGNAL FORT (proba >= {kelly_report['dynamic_min_probability']*100:.0f}%) "
                        f"--> Sizing Kelly dynamique actif",
                        C.MAGENTA, C.BOLD,
                    ),
                    "",
                ]

    # --- Bloc CASH ---
    else:
        lines += [
            hdr("ACTION MANUELLE  --  DECISION DU JOUR", W),
            sep("─", W),
            clr("  CASH  --  NE RIEN OUVRIR AUJOURD'HUI", C.RED, C.BOLD),
            "",
            clr(f"  Probabilite ({prob*100:.1f}%) inferieure au seuil ({CONFIDENCE_THRESH*100:.0f}%).", C.DIM),
            clr("  Edge insuffisant -- rester liquide.", C.DIM),
            clr("  Si une position est encore ouverte depuis hier,", C.DIM),
            clr("  fermer manuellement dans xStation 5.", C.DIM),
            "",
        ]

    # --- Memo calculs ---
    # BUGFIX (audit 2026-08) : le risque/gain EUR utilisait CAPITAL_EUR fixe
    # (1000 EUR), indépendamment de l'exposition réellement recommandée par
    # le sizing Kelly (exp_eur, qui varie avec la confiance du modèle). On
    # utilise désormais exp_eur pour que les montants EUR affichés
    # correspondent réellement à la position suggérée ci-dessus.
    risk_eur   = exp_eur * sl_pct / 100
    reward_eur = exp_eur * tp_pct / 100
    lines += [
        hdr("MEMO CALCULS SL / TP", W),
        row("SL = ^NDX Close - 1xATR",
            f"{close:,.2f} - {atr_raw:,.2f} = {sl:,.2f} pts", C.RED),
        row("TP = ^NDX Close + 2xATR",
            f"{close:,.2f} + {2*atr_raw:,.2f} = {tp:,.2f} pts", C.GREEN),
        row("Risque max (1R)",
            f"~{risk_eur:.0f} EUR  ({sl_pct:.2f}% de {exp_eur:,.0f} EUR exposes)", C.RED),
        row("Gain potentiel (2R)",
            f"~{reward_eur:.0f} EUR  ({tp_pct:.2f}% de {exp_eur:,.0f} EUR exposes)", C.GREEN),
        row("Journal signals",
            str(HISTORY_FILE.relative_to(PROJECT_ROOT))),
        "",
        clr("=" * W, C.CYAN),
        "",
    ]

    # Encode-safe print (Windows cp1252 fallback)
    output = "\n".join(str(ln) for ln in lines)
    print(output)


# ---------------------------------------------------------------------------
# 7. Pipeline Principal
# ---------------------------------------------------------------------------

def run() -> dict:
    """Execute le pipeline complet et genere le rapport XTB."""

    print(f"\n{clr('=' * 62, C.CYAN)}")
    print(clr("  QuantLab  --  daily_signal_xtb.py  --  v3.0 (simplifie)", C.BOLD))
    print(clr("  Mode : 100% Manuel XTB | yfinance uniquement | Modele V2", C.DIM))
    print(f"{clr('=' * 62, C.CYAN)}\n")

    # === [1] Données marché ===
    print(clr("[1/4] Telechargement donnees marche (yfinance)...", C.WHITE))
    df_raw = fetch_market_data(SYMBOL_YF, lookback_years=7)

    # === [2] Feature Engineering ===
    print(clr("[2/4] Calcul des features techniques (V2, 18 indicateurs)...", C.WHITE))
    df = build_feature_set(df_raw, is_training=False)

    # === [3] Modele + Inférence ===
    print(clr("[3/4] Chargement modele XGBoost + inference...", C.WHITE))
    model, features_used, trained_on, model_version = load_model()

    features_available = [f for f in features_used if f in df.columns]
    last_row = df[features_available].iloc[[-1]]
    prob     = float(model.predict_proba(last_row)[0, 1])

    # === [4] ATR + SL / TP ===
    print(clr("[4/4] Calcul ATR(14) et niveaux SL / TP...", C.WHITE))
    atr_series  = compute_atr_raw(df_raw, period=14)
    atr_raw_val = float(atr_series.iloc[-1])

    close = float(df["Close"].iloc[-1])
    high  = float(df["High"].iloc[-1])
    low   = float(df["Low"].iloc[-1])

    sl = round(close - 1.0 * atr_raw_val, 2)
    tp = round(close + 2.0 * atr_raw_val, 2)

    verdict      = get_verdict(prob)
    kelly_report = get_kelly_report(prob)
    lots         = kelly_report["lots"]
    date_str     = df.index[-1].strftime("%Y-%m-%d")

    # === Rapport terminal ===
    print_xtb_report(
        date_str=date_str,
        close=close,
        high=high,
        low=low,
        atr_raw=atr_raw_val,
        prob=prob,
        verdict=verdict,
        sl=sl,
        tp=tp,
        lots=lots,
        trained_on=trained_on,
        kelly_report=kelly_report,
        model_version=model_version,
    )

    # === Journalisation JSON ===
    record = {
        "date":          date_str,
        "generated":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "symbol":        SYMBOL_YF,
        "model_version": model_version,
        "close":         round(close, 2),
        "atr_14":        round(atr_raw_val, 2),
        "probability":   round(prob * 100, 2),
        "verdict":       verdict,
        "lots":          lots,
        "exposure_eur":  kelly_report["exposure_eur"],
        "sl":            sl,
        "tp":            tp,
    }
    log_signal(record)

    return record


# ---------------------------------------------------------------------------
# Entrée principale
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    result = run()
    sys.exit(0)
