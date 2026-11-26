"""
live_signal_high_pnl.py
========================
Moteur d'inférence quotidien NASDAQ 100 / QQQ + Paper Trading — Prod 21:55.

Fournisseur de données principal : Twelve Data API (Temps réel, 0 retard).
Broker Paper Trading             : PaperBroker local (data/paper_portfolio.json)
                                  + Alpaca Paper Trading (optionnel via .env).

Usage
-----
    python src/live_signal_high_pnl.py

Pipeline complet :
  1. Télécharge la dernière bougie temps réel via Twelve Data (QQQ)
  2. Calcule les 13 indicateurs techniques + inférence XGBoost
  3. Transmet le signal (BUY/CASH) au PaperBroker local (JSON)
  4. Met à jour data/paper_portfolio.json (Valorisation + PnL €)
  5. [Optionnel] Transmet l'ordre bracket sur Alpaca Paper Trading
  6. Affiche le tableau de bord terminal complet
"""

import sys
import os
import pickle
import warnings
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chemins du projet
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH     = str(PROJECT_ROOT / "src")
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
MODEL_PATH   = DATA_PROC / "xgb_nasdaq_latest.pkl"

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from data.twelvedata_fetcher import TwelveDataFetcher
from features.feature_engineering import build_feature_set, FEATURES_ENRICHED
from models.xgb_walkforward import XGB_PARAMS_CONSERVATIVE, filter_correlated_features
from risk.atr_risk_manager import ATRRiskManager
from risk.kelly_sizer import KellyPositionSizer
from paper_broker import PaperBroker

# Import MT5 Execution
try:
    from execution.mt5_execution import MT5Execution
    _MT5_MODULE_OK = True
except ImportError:
    _MT5_MODULE_OK = False

# Import Alpaca (optionnel)
try:
    from execution.alpaca_execution import AlpacaExecution
    _ALPACA_MODULE_OK = True
except ImportError:
    _ALPACA_MODULE_OK = False

import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("twelvedata_fetcher").setLevel(logging.WARNING)
logging.getLogger("mt5_execution").setLevel(logging.INFO)
logging.getLogger("alpaca_execution").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Paramètres Stratégie
# ---------------------------------------------------------------------------
DEFAULT_SYMBOL    = "QQQ"     # ETF Invesco QQQ Trust (NASDAQ 100)
CONFIDENCE_THRESH = 0.54      # Seuil d'activation du signal BUY
CAPITAL_EUR       = 1_000.0   # Capital initial Paper Trading
LEVERAGE          = 2.0       # Levier 1:2 (Exposition = Capital x 2)

# --- Sizing Kelly dynamique (Axe 3, audit 2026-08) ---
DYNAMIC_MIN_PROBABILITY = 0.58   # Seuil d'activation du Kelly dynamique (58-60%)
DYNAMIC_KELLY_VARIANT   = "half"  # "half" (0.50) ou "quarter" (0.25)
RISK_REWARD_RATIO       = 2.0     # b = TP_multiplier / SL_multiplier (ATR 1x/2x)


# ---------------------------------------------------------------------------
# Couleurs ANSI Terminal
# ---------------------------------------------------------------------------
class C:
    GREEN    = "\033[92m"
    RED      = "\033[91m"
    YELLOW   = "\033[93m"
    CYAN     = "\033[96m"
    MAGENTA  = "\033[95m"
    WHITE    = "\033[97m"
    BOLD     = "\033[1m"
    RESET    = "\033[0m"
    DIM      = "\033[2m"


def clr(text: str, *codes) -> str:
    return "".join(codes) + str(text) + C.RESET


# ---------------------------------------------------------------------------
# 1. Chargement des Données de Marché (Twelve Data + Fallback)
# ---------------------------------------------------------------------------

def fetch_fresh_data(lookback_years: int = 7) -> Tuple[pd.DataFrame, str, Optional[dict]]:
    """
    Télécharge les données les plus récentes via Twelve Data API.
    
    Returns
    -------
    (df_market, data_source_name, live_quote_dict)
    """
    fetcher = TwelveDataFetcher(symbol=DEFAULT_SYMBOL)
    quote   = None

    if fetcher.is_configured:
        print(clr(f"  [Twelve Data] Requete API temps reel pour {DEFAULT_SYMBOL}...", C.DIM))
        quote = fetcher.get_quote(DEFAULT_SYMBOL)
        if quote and quote.get("close"):
            print(clr(
                f"  [OK] Quote Live recu : {quote['close']} $ "
                f"({quote.get('percent_change', 0):+.2f}%) | "
                f"Date: {quote.get('datetime')}",
                C.GREEN
            ))

    df, source_name = fetcher.fetch_market_data(
        symbol=DEFAULT_SYMBOL,
        lookback_years=lookback_years,
        fallback_yfinance=True,
    )

    print(clr(
        f"  [OK] {len(df)} barres chargees via {source_name} "
        f"({df.index[0].date()} --> {df.index[-1].date()})",
        C.DIM
    ))
    return df, source_name, quote


# ---------------------------------------------------------------------------
# 2. Gestion du Modèle XGBoost
# ---------------------------------------------------------------------------

def load_or_train_model(df_features: pd.DataFrame, features_used: list):
    """Charge le modèle pré-entraîné ou entraîne sur 5 ans glissants."""
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        print(clr(f"  Modele : {MODEL_PATH.name}", C.DIM))
        with open(MODEL_PATH, "rb") as f:
            saved = pickle.load(f)
        model    = saved["model"]
        features = saved.get("features", features_used)
        trained  = saved.get("trained_on", "inconnu")
        print(clr(f"  [OK] Modele charge (entraine le {trained})", C.DIM))
        return model, features

    print(clr("  Entrainement modele XGBoost sur 5 ans...", C.YELLOW))
    n_train = min(5 * 252, len(df_features) - 21)
    X_train = df_features[features_used].iloc[:n_train]
    y_train = df_features["Target_Binary"].iloc[:n_train]
    model   = xgb.XGBClassifier(**XGB_PARAMS_CONSERVATIVE)
    val_sz  = max(1, int(len(X_train) * 0.15))
    model.fit(
        X_train, y_train,
        eval_set=[(X_train.iloc[-val_sz:], y_train.iloc[-val_sz:])],
        verbose=False,
    )
    payload = {
        "model": model,
        "features": features_used,
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(clr(f"  [OK] Modele sauvegarde --> {MODEL_PATH}", C.DIM))
    return model, features_used


# ---------------------------------------------------------------------------
# 3. Tableau de Bord Console (Dashboard Terminal)
# ---------------------------------------------------------------------------

def print_dashboard(
    date_str:      str,
    close:         float,
    high:          float,
    low:           float,
    prob:          float,
    signal:        str,
    sl:            float,
    tp:            float,
    atr_raw:       float,
    lots:          float,
    leverage_str:  str,
    summary:       dict,
    events:        list,
    data_source:   str,
    symbol:        str = "QQQ",
    mt5_result:    dict = None,
    mt5_acc:       dict = None,
    alpaca_result: dict = None,
    kelly_report:  Optional[dict] = None,
) -> None:
    """Affiche le tableau de bord visuel complet dans le terminal."""

    W = 60  # Largeur
    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    sig_color  = C.GREEN if signal == "BUY" else C.RED
    sig_icon   = "[BUY / LONG]" if signal == "BUY" else "[CASH / NEUTRE]"
    prob_color = C.GREEN if prob >= 0.57 else (C.YELLOW if prob >= CONFIDENCE_THRESH else C.RED)

    pos         = summary["position"]
    is_invested = pos is not None
    lat_eur     = summary["latent_pnl_eur"]
    lat_pct     = summary["latent_pnl_pct"]
    lat_color   = C.GREEN if lat_eur >= 0 else C.RED
    cap         = summary["capital"]
    init_cap    = summary["initial_capital"]
    total_pnl_e = summary["total_pnl_eur"]
    total_pnl_p = summary["total_pnl_pct"]
    pnl_color   = C.GREEN if total_pnl_e >= 0 else C.RED
    win_rate    = summary["win_rate"]
    n_trades    = summary["total_trades"]

    def row(label: str, value: str, val_color: str = C.WHITE) -> str:
        return f"  {clr(label, C.DIM):<28}{clr(value, val_color, C.BOLD)}"

    def sep(char="─") -> str:
        return clr(char * W, C.DIM)

    def header(title: str) -> str:
        return clr(f"  {title}", C.CYAN, C.BOLD)

    lines = []
    lines += [
        "",
        clr("═" * W, C.CYAN),
        clr(f"  QuantLab — Live Trading & Paper Broker Dashboard", C.BOLD, C.WHITE),
        clr(f"  {now}  |  Fournisseur: {data_source}", C.DIM),
        clr("═" * W, C.CYAN),
        "",

        # --- Section 1 : Marché Live ---
        header(f"MARCHE EN DIRECT — {symbol} (NASDAQ 100)"),
        sep(),
        row("Date bougie",     date_str),
        row("Dernier Prix",    f"{close:,.2f} $", C.WHITE),
        row("Haut / Bas Jour", f"{high:,.2f} $  /  {low:,.2f} $"),
        row("ATR 14 (brut)",   f"{atr_raw:,.2f} $ ({atr_raw/close*100:.2f}%)"),
        "",

        # --- Section 2 : Signal & Risk Management ---
        header("SIGNAL XGBOOST & MONEY MANAGEMENT"),
        sep(),
        row("Probabilite",     f"{prob*100:.1f}%", prob_color),
        row("Verdict Signal",  f"{sig_icon}", sig_color),
        row("Sizing XTB",      f"{lots:.2f} micro-lots  (Levier {leverage_str})"),
        row("Stop-Loss (-1x)", f"{sl:,.2f} $ (-{atr_raw/close*100:.2f}%)", C.RED),
        row("Take-Profit (+2x)", f"{tp:,.2f} $ (+{2*atr_raw/close*100:.2f}%)", C.GREEN),
        "",
    ]

    # --- Section 2bis : Sizing Kelly Dynamique (Axe 3, audit 2026-08) ---
    if kelly_report is not None:
        active = kelly_report.get("dynamic_sizing_active", False)
        variant_label = {
            "half": "Half-Kelly (f x 0.50)",
            "quarter": "Quarter-Kelly (f x 0.25)",
            "table-fixe": "Table fixe (< seuil dynamique)",
        }.get(kelly_report.get("kelly_variant"), kelly_report.get("kelly_variant", "N/A"))
        kelly_color = C.MAGENTA if active else C.DIM

        lines += [
            header("KELLY CRITERION DYNAMIQUE (Sizing adaptatif)"),
            sep(),
            row("Mode actif",
                "KELLY DYNAMIQUE" if active else "Table fixe (proba < seuil)",
                kelly_color),
            row("Ratio Risque/Recompense (b)", f"1 : {kelly_report['risk_reward_ratio']:.1f}"),
            row("Kelly plein (f*)",  f"{kelly_report['kelly_full_fraction']*100:.1f}% du capital"),
            row("Fraction appliquee", f"{variant_label}"),
            row("  -> Fraction reelle", f"{kelly_report['kelly_applied_fraction']*100:.2f}% du capital",
                kelly_color),
            row("Exposition resultante", f"{kelly_report['exposure_eur']:,.2f} EUR", kelly_color),
            "",
        ]

    lines += [
        # --- Section 3 : Portefeuille Fictif ---
        header("ETAT DU PORTEFEUILLE FICTIF (Paper Broker Local)"),
        sep(),
        row("Capital Actuel",   f"{cap:,.2f} EUR", pnl_color),
        row("PnL Total Cumule", f"{total_pnl_e:+,.2f} EUR  ({total_pnl_p:+.2f}%)", pnl_color),
        row("Trades Joues",     f"{n_trades}"),
        row("Win Rate Reel",    f"{win_rate:.1f}%" if n_trades > 0 else "N/A (Premier cycle)",
            C.GREEN if win_rate >= 50 else (C.RED if n_trades > 0 else C.DIM)),
    ]

    # --- Section 4 : Position Actuelle ---
    lines += ["", header("POSITION ACTUELLE"), sep()]
    if is_invested:
        entry_p = pos["entry_price"]
        entry_d = pos["entry_date"]
        exp_e   = pos["exposure_eur"]
        lines += [
            row("Statut",        "EN COURS  [LONG]", C.GREEN),
            row("Actif",         pos.get("symbol", symbol)),
            row("Date Entree",   entry_d),
            row("Prix Entree",   f"{entry_p:,.2f} $"),
            row("Exposition",    f"{exp_e:,.0f} EUR  (Levier {LEVERAGE:.0f}:1)"),
            row("PnL Latent",    f"{lat_eur:+,.2f} EUR  ({lat_pct:+.2f}%)", lat_color),
            row("SL / TP",       f"{pos['sl']:,.2f} $  /  {pos['tp']:,.2f} $"),
        ]
    else:
        lines += [row("Statut", "EN CASH  [AUCUNE POSITION OUVERTE]", C.YELLOW)]

    # --- Section 5 : Événements ---
    if events:
        lines += ["", header("EVENEMENTS DU CYCLE"), sep()]
        for ev in events:
            action = ev.get("action", "?")
            if action == "OPEN":
                p_ent = ev['position']['entry_price']
                lines.append(f"  {clr('[OUVERTURE]', C.GREEN, C.BOLD)} "
                             f"LONG {symbol} @ {p_ent:,.2f} $ (Exposition: {ev['position']['exposure_eur']:.0f} EUR)")
            elif action == "CLOSE":
                trade   = ev.get("trade", {})
                res_clr = C.GREEN if trade.get("pnl_eur", 0) >= 0 else C.RED
                reason  = trade.get("close_reason", "?").replace("_", " ")
                pnl_val = trade.get("pnl_eur", 0)
                exit_px = trade.get("exit_price", 0)
                lines.append(f"  {clr('[CLOTURE]', res_clr, C.BOLD)} "
                             f"@ {exit_px:,.2f} $  "
                             f"{clr(f'{pnl_val:+.2f} EUR', res_clr)}  "
                             f"({reason})")
            elif action == "HOLD":
                lines.append(f"  {clr('[MAINTIEN]', C.YELLOW)} Position en cours maintenue")

    # --- Section 6 : MetaTrader 5 (MT5) ---
    lines += ["", header("PLATEFORME METATRADER 5 (MT5 ALGORITHMIC TRADING)"), sep()]
    if mt5_result is not None and mt5_acc is not None and mt5_acc.get("connected"):
        broker_srv = f"{mt5_acc.get('server', '?')} ({mt5_acc.get('company', '')})"
        login_acc  = mt5_acc.get("login", "?")
        bal_acc    = mt5_acc.get("balance", 0.0)
        curr_acc   = mt5_acc.get("currency", "EUR")
        algo_ok    = mt5_acc.get("trade_allowed", False)
        status_mt5 = mt5_result.get("status", "?")

        lines += [
            row("Connexion MT5",   f"CONNECTE ({broker_srv})", C.GREEN),
            row("Compte / Solde",  f"#{login_acc}  |  {bal_acc:,.2f} {curr_acc}"),
            row("Trading Algo",    "AUTORISE" if algo_ok else "BLOQUE (Activer Trading Algo)", C.GREEN if algo_ok else C.RED),
            row("Symbole MT5",     f"{mt5_result.get('symbol', symbol)}"),
        ]

        if status_mt5 == "EXECUTED":
            ticket = mt5_result.get("order_id", "?")
            deal   = mt5_result.get("deal_id", "?")
            vol    = mt5_result.get("volume", "?")
            px_exec= mt5_result.get("price", "?")
            sl_mt5 = mt5_result.get("sl", "?")
            tp_mt5 = mt5_result.get("tp", "?")
            lines += [
                row("Statut Ordre",  "[ORDRE BRACKET EXECUTE]", C.GREEN),
                row("Ticket / Deal", f"Order #{ticket}  (Deal #{deal})"),
                row("Volume Lots",   f"{vol} lot(s)"),
                row("Prix Exec.",    f"{px_exec:,.2f} $"),
                row("SL / TP MT5",   f"{sl_mt5:,.2f} $  /  {tp_mt5:,.2f} $"),
            ]
        elif status_mt5 == "HOLD":
            ticket = mt5_result.get("ticket", "?")
            vol    = mt5_result.get("volume", "?")
            px_ent = mt5_result.get("price_open", "?")
            pnl_m  = mt5_result.get("profit", 0.0)
            lines += [
                row("Statut Ordre",  "[POSITION ACTIVE — MAINTIEN]", C.YELLOW),
                row("Ticket Position", f"#{ticket}  ({vol} lots @ {px_ent:,.2f} $)"),
                row("PnL Flottant",  f"{pnl_m:+,.2f} {curr_acc}", C.GREEN if pnl_m >= 0 else C.RED),
            ]
        elif status_mt5 == "CLOSED":
            ticket = mt5_result.get("ticket", "?")
            px_ext = mt5_result.get("exit_price", "?")
            pnl_m  = mt5_result.get("profit", 0.0)
            lines += [
                row("Statut Ordre",  "[POSITION CLOTUREE (CASH)]", C.CYAN),
                row("Ticket Position", f"#{ticket}  (Sortie @ {px_ext:,.2f} $)"),
                row("PnL Realise",   f"{pnl_m:+,.2f} {curr_acc}", C.GREEN if pnl_m >= 0 else C.RED),
            ]
        elif status_mt5 == "MARKET_CLOSED":
            vol    = mt5_result.get("volume", "?")
            sl_mt5 = mt5_result.get("sl", "?")
            tp_mt5 = mt5_result.get("tp", "?")
            lines += [
                row("Statut Ordre",  "[SIMULATION VALIDEE / MARCHE FERME]", C.YELLOW),
                row("Volume Prevu",  f"{vol} lot(s)  (Sizing Levier 1:2)"),
                row("SL / TP Prevus",f"{sl_mt5:,.2f} $  /  {tp_mt5:,.2f} $"),
                row("Remarque",      "Ordre prêt à être injecté à l'ouverture du marché", C.DIM),
            ]
        else:
            lines += [
                row("Statut Ordre",  f"[{status_mt5}] {mt5_result.get('comment', '')}", C.DIM),
            ]
    else:
        lines += [
            row("Statut MT5",      "NON CONNECTE (Lancer MetaTrader 5)", C.RED),
        ]

    # --- Section 7 : Alpaca ---
    if alpaca_result is not None:
        status_alpaca = alpaca_result.get("status", "?")
        lines += ["", header("BROKER ALPACA (PAPER TRADING EN LIGNE)"), sep()]
        if status_alpaca == "SUBMITTED":
            qty      = alpaca_result.get("qty", 0)
            qqq_px   = alpaca_result.get("qqq_price_ref", 0)
            qqq_sl_a = alpaca_result.get("qqq_sl", 0)
            qqq_tp_a = alpaca_result.get("qqq_tp", 0)
            exp_usd  = alpaca_result.get("exposure_usd", 0)
            oid      = alpaca_result.get("order_id", "")[:12]
            lines += [
                row("Statut",      "ORDRE BRACKET SOUMIS", C.GREEN),
                row("Ordre ID",    f"{oid}..."),
                row("Symbole",     f"{qty}x {symbol} @ ~{qqq_px:.2f} USD"),
                row("Exposition",  f"{exp_usd:,.0f} USD"),
                row("SL / TP QQQ", f"{qqq_sl_a:.2f} $  /  {qqq_tp_a:.2f} $"),
            ]
        elif status_alpaca == "SKIPPED":
            lines += [row("Statut", "POSITION DEJA OUVERTE — Maintien", C.YELLOW)]
        elif status_alpaca in ("NOT_CONNECTED", "ERROR"):
            reason = alpaca_result.get("reason", "")
            lines += [row("Statut", f"NON CONNECTE ({reason[:30]})", C.RED)]
        else:
            lines += [row("Statut", str(status_alpaca), C.DIM)]
    else:
        lines += [
            "", header("BROKER ALPACA (PAPER TRADING EN LIGNE)"), sep(),
            row("Statut", "NON CONFIGURE (Optionnel)", C.DIM),
        ]

    lines += ["", clr("═" * W, C.CYAN), ""]
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# 4. Pipeline Principal
# ---------------------------------------------------------------------------

def run():
    """Exécute le cycle complet d'inférence, de gestion des risques et d'exécution MT5."""

    print(f"\n{clr('=' * 60, C.CYAN)}")
    print(clr("  QuantLab Live Signal Engine v2.3 (Twelve Data + MT5)", C.BOLD))
    print(f"{clr('=' * 60, C.CYAN)}\n")

    # === [1] Données de Marché ===
    print(clr("[1/5] Recuperation des donnees temps reel Twelve Data...", C.WHITE))
    df_raw, data_source, live_quote = fetch_fresh_data(lookback_years=7)

    # === [2] Feature Engineering ===
    print(clr("[2/5] Feature Engineering (13 indicateurs techniques)...", C.WHITE))
    df = build_feature_set(df_raw, is_training=False)
    features_filtered = filter_correlated_features(
        df, FEATURES_ENRICHED, threshold=0.90, verbose=False
    )

    # === [3] Inférence Modèle ===
    print(clr("[3/5] Ingestion Modele XGBoost...", C.WHITE))
    model, features_used = load_or_train_model(df, features_filtered)
    features_available   = [f for f in features_used if f in df.columns]

    print(clr("[4/5] Inference probabiliste sur la derniere bougie...", C.WHITE))
    last_row = df[features_available].iloc[[-1]]
    prob     = float(model.predict_proba(last_row)[0, 1])

    # === [4] Niveaux de Risque & Sizing ===
    atr_mgr   = ATRRiskManager(sl_multiplier=1.0, tp_multiplier=2.0, period=14)
    kelly_mgr = KellyPositionSizer(
        capital=CAPITAL_EUR,
        confidence_threshold=CONFIDENCE_THRESH,
        dynamic_min_probability=DYNAMIC_MIN_PROBABILITY,
        dynamic_kelly_variant=DYNAMIC_KELLY_VARIANT,
        risk_reward_ratio=RISK_REWARD_RATIO,
    )

    atr_series  = atr_mgr.compute_atr(df_raw)
    atr_raw     = float(atr_series.iloc[-1])
    close_price = float(df["Close"].iloc[-1])
    high_price  = float(df["High"].iloc[-1])
    low_price   = float(df["Low"].iloc[-1])
    sl, tp      = atr_mgr.get_levels(close_price, atr_raw)

    signal = kelly_mgr.get_verdict(prob)
    date_str = df.index[-1].strftime("%Y-%m-%d")

    # --- Sizing Kelly dynamique (Axe 3, audit 2026-08) ---
    # Remplace l'ancien sizing figé (get_lots/get_leverage) par un rapport
    # complet incluant la fraction de Kelly plein, la fraction fractionnée
    # (Half/Quarter-Kelly) réellement appliquée, et l'exposition EUR qui en
    # résulte. Ce rapport est désormais transmis EN AVAL au PaperBroker ET à
    # MT5Execution (voir BUGFIX ci-dessous) : avant cet audit, `lots` n'était
    # affiché qu'à titre indicatif et n'affectait jamais le sizing réel des
    # ordres, ni en paper trading, ni en exécution MT5 réelle.
    kelly_report = kelly_mgr.full_report_dynamic(prob)
    lots         = kelly_report["lots"]
    leverage     = kelly_mgr.get_dynamic_leverage_str(prob) if kelly_report["dynamic_sizing_active"] else kelly_mgr.get_leverage(prob)
    exposure_eur = kelly_report["exposure_eur"]

    # === [5] Mise à jour du Portefeuille Fictif Local (JSON) ===
    print(clr("[5/5] Execution Broker (MT5 + Paper Local)...", C.WHITE))
    broker = PaperBroker(
        initial_capital=CAPITAL_EUR,
        leverage=LEVERAGE,
    )

    broker_result = broker.update(
        date=date_str,
        close=close_price,
        high=high_price,
        low=low_price,
        signal=signal,
        sl=sl,
        tp=tp,
        prob=prob,
        lots=lots,
        symbol=DEFAULT_SYMBOL,
        # BUGFIX (audit 2026-08) : avant cette version, l'exposition simulée
        # était TOUJOURS capital x leverage, quelle que soit la probabilité
        # du modèle -> le Kelly affiché dans le dashboard n'avait aucun
        # impact sur le PnL du paper trading. On transmet maintenant
        # l'exposition Kelly dynamique calculée ci-dessus.
        exposure_eur=exposure_eur,
    )

    summary = broker.get_summary(current_price=close_price)

    # === [6] Exécution Réelle MetaTrader 5 (MT5) ===
    mt5_result = None
    mt5_acc    = None
    if _MT5_MODULE_OK:
        try:
            mt5_exec = MT5Execution(leverage=LEVERAGE)
            if mt5_exec.is_connected:
                mt5_acc    = mt5_exec.get_account_summary()
                # BUGFIX (audit 2026-08) : `desired_capital_eur` pilote
                # directement compute_lots() -> le volume réellement envoyé
                # au broker MT5. Avant cet audit, ce paramètre valait
                # toujours CAPITAL_EUR (constante fixe) : le Kelly affiché
                # dans le tableau de bord n'avait donc AUCUN effet sur la
                # taille des ordres réels envoyés à MT5. On transmet
                # désormais l'exposition Kelly dynamique (divisée par le
                # levier MT5, puisque compute_lots() ré-applique
                # `self.leverage` en interne : target_exposure =
                # desired_capital_eur x leverage).
                desired_capital_mt5 = (
                    exposure_eur / LEVERAGE if LEVERAGE > 0 else exposure_eur
                )
                mt5_result = mt5_exec.execute_signal(
                    signal=signal,
                    prob=prob,
                    close_price=close_price,
                    sl=sl,
                    tp=tp,
                    atr_raw=atr_raw,
                    desired_capital_eur=desired_capital_mt5,
                )
        except Exception as e:
            mt5_result = {"status": "ERROR", "comment": str(e)}

    # === [7] Alpaca Execution (Optionnel) ===
    alpaca_result = None
    env_file = PROJECT_ROOT / ".env"
    if _ALPACA_MODULE_OK and env_file.exists():
        try:
            alpaca = AlpacaExecution()
            if alpaca.is_connected:
                alpaca_result = alpaca.execute_signal(
                    signal=signal,
                    ndx_close=close_price,
                    ndx_sl=sl,
                    ndx_tp=tp,
                    prob=prob,
                )
        except Exception:
            alpaca_result = None

    # === Tableau de bord Console ===
    print_dashboard(
        date_str=date_str,
        close=close_price,
        high=high_price,
        low=low_price,
        prob=prob,
        signal=signal,
        sl=sl,
        tp=tp,
        atr_raw=atr_raw,
        lots=lots,
        leverage_str=leverage,
        kelly_report=kelly_report,
        summary=summary,
        events=broker_result["events"],
        data_source=data_source,
        symbol=DEFAULT_SYMBOL,
        mt5_result=mt5_result,
        mt5_acc=mt5_acc,
        alpaca_result=alpaca_result,
    )

    return {
        "date":          date_str,
        "symbol":        DEFAULT_SYMBOL,
        "close":         close_price,
        "prob":          round(prob, 4),
        "signal":        signal,
        "lots":          lots,
        "exposure_eur":  exposure_eur,
        "kelly_report":  kelly_report,
        "sl":            sl,
        "tp":            tp,
        "capital":       summary["capital"],
        "mt5_result":    mt5_result,
        "data_source":   data_source,
        "events":        broker_result["events"],
    }


if __name__ == "__main__":
    run()
