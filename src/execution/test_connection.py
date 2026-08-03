"""
test_connection.py
==================
Validation de la connexion API Alpaca Paper Trading.

Usage
-----
    python src/execution/test_connection.py

Ce script vérifie :
  1. Que les credentials .env sont bien chargés
  2. Que la connexion à l'API Alpaca Paper est fonctionnelle
  3. Le solde et la buying power du compte Paper
  4. Le dernier prix de QQQ
  5. Les positions et ordres ouverts éventuels
  6. Un exemple de calcul de sizing (sans passer d'ordre réel)
"""

import sys
import os
from pathlib import Path

# Setup du path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_PATH     = str(PROJECT_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)


# ---------------------------------------------------------------------------
# Couleurs ANSI (Windows compatible avec PYTHONUTF8=1)
# ---------------------------------------------------------------------------
class C:
    GREEN  = "\033[92m"
    RED    = "\033[91m"
    YELLOW = "\033[93m"
    CYAN   = "\033[96m"
    WHITE  = "\033[97m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
    DIM    = "\033[2m"

def ok(msg):  return f"  {C.GREEN}[OK]{C.RESET}  {msg}"
def err(msg): return f"  {C.RED}[ERR]{C.RESET} {msg}"
def inf(msg): return f"  {C.CYAN}[--]{C.RESET}  {msg}"
def wrn(msg): return f"  {C.YELLOW}[!!]{C.RESET}  {msg}"


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def run_connection_test():
    W = 58
    print(f"\n{C.BOLD}{C.CYAN}{'=' * W}")
    print(f"  QuantLab — Test Connexion Alpaca Paper Trading")
    print(f"{'=' * W}{C.RESET}\n")

    # --- Test 1 : SDK disponible ---
    print(f"{C.WHITE}[1/6] Verification du SDK alpaca-py...{C.RESET}")
    try:
        import alpaca
        from alpaca.trading.client import TradingClient
        print(ok(f"alpaca-py installe (version {alpaca.__version__})"))
    except ImportError:
        print(err("alpaca-py NON installe !"))
        print(wrn("Executer : pip install alpaca-py python-dotenv"))
        return False

    # --- Test 2 : python-dotenv ---
    print(f"\n{C.WHITE}[2/6] Chargement du fichier .env...{C.RESET}")
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
            print(ok(f"Fichier .env charge : {env_file}"))
        except ImportError:
            print(wrn("python-dotenv absent — variables lues depuis l'environnement systeme"))
    else:
        print(wrn(f"Fichier .env introuvable : {env_file}"))
        print(inf("Copier .env.example vers .env et renseigner les cles API"))

    api_key    = os.getenv("ALPACA_API_KEY", "")
    secret_key = os.getenv("ALPACA_SECRET_KEY", "")
    base_url   = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    if not api_key or api_key == "VOTRE_API_KEY_ID_ICI":
        print(err("ALPACA_API_KEY non configuree dans .env"))
        return False
    if not secret_key or secret_key == "VOTRE_SECRET_KEY_ICI":
        print(err("ALPACA_SECRET_KEY non configuree dans .env"))
        return False

    print(ok(f"ALPACA_API_KEY = {api_key[:6]}...{api_key[-4:]}"))
    print(ok(f"ALPACA_BASE_URL = {base_url}"))

    # --- Test 3 : Connexion ---
    print(f"\n{C.WHITE}[3/6] Connexion a l'API Alpaca Paper...{C.RESET}")
    try:
        client = TradingClient(api_key=api_key, secret_key=secret_key, paper=True)
        account = client.get_account()
        print(ok("Connexion etablie avec succes !"))
    except Exception as e:
        print(err(f"Echec de connexion : {e}"))
        print(inf("Verifier les cles dans .env et la connexion internet"))
        return False

    # --- Test 4 : Infos compte ---
    print(f"\n{C.WHITE}[4/6] Informations du compte Paper...{C.RESET}")
    portfolio_val  = float(account.portfolio_value)
    cash           = float(account.cash)
    buying_power   = float(account.buying_power)
    equity         = float(account.equity)
    print(ok(f"Portfolio Value  : {portfolio_val:>12,.2f} USD"))
    print(ok(f"Cash disponible  : {cash:>12,.2f} USD"))
    print(ok(f"Buying Power     : {buying_power:>12,.2f} USD"))
    print(ok(f"Equity           : {equity:>12,.2f} USD"))

    # --- Test 5 : Prix QQQ + positions ---
    symbol = os.getenv("ALPACA_SYMBOL", "QQQ")
    print(f"\n{C.WHITE}[5/6] Cours et positions sur {symbol}...{C.RESET}")
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestTradeRequest
        data_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
        req         = StockLatestTradeRequest(symbol_or_symbols=symbol)
        latest      = data_client.get_stock_latest_trade(req)
        qqq_price   = float(latest[symbol].price)
        print(ok(f"Dernier prix {symbol}  : {qqq_price:,.2f} USD"))
    except Exception as e:
        print(wrn(f"Impossible de recuperer le prix {symbol} : {e}"))
        qqq_price = None

    # Positions ouvertes
    try:
        positions = client.get_all_positions()
        if positions:
            print(ok(f"Positions ouvertes : {len(positions)}"))
            for p in positions:
                pnl_color = C.GREEN if float(p.unrealized_pl) >= 0 else C.RED
                print(f"    {p.symbol} : {p.qty} shares @ {float(p.avg_entry_price):.2f} | "
                      f"PnL: {pnl_color}{float(p.unrealized_pl):+.2f} USD{C.RESET}")
        else:
            print(inf("Aucune position ouverte"))
    except Exception as e:
        print(wrn(f"Positions : {e}"))

    # --- Test 6 : Simulation de sizing ---
    print(f"\n{C.WHITE}[6/6] Simulation de sizing (sans passer d'ordre)...{C.RESET}")
    if qqq_price:
        import math
        capital_usd = float(os.getenv("ALPACA_CAPITAL_USD", "1100.0"))
        leverage    = float(os.getenv("ALPACA_LEVERAGE", "2.0"))
        exposure    = capital_usd * leverage
        n_shares    = max(1, math.floor(exposure / qqq_price))
        # Exemple avec NDX = 28106, ATR = 647 (valeurs réelles du dernier run)
        ndx_close   = 28_106.0
        sl_pct      = 647.0 / ndx_close   # 2.30%
        tp_pct      = 2 * 647.0 / ndx_close  # 4.61%
        qqq_sl      = round(qqq_price * (1 - sl_pct), 2)
        qqq_tp      = round(qqq_price * (1 + tp_pct), 2)
        print(ok(f"Capital simule   : {capital_usd:,.0f} USD × {leverage:.0f}x = {exposure:,.0f} USD"))
        print(ok(f"Shares QQQ       : {n_shares} shares (@ {qqq_price:.2f} USD)"))
        print(ok(f"Exposition totale: {n_shares * qqq_price:,.2f} USD"))
        print(ok(f"SL ({sl_pct*100:.2f}%)  : {qqq_sl:.2f} USD"))
        print(ok(f"TP ({tp_pct*100:.2f}%)  : {qqq_tp:.2f} USD"))
    else:
        print(wrn("Simulation impossible — prix QQQ indisponible"))

    # --- Résumé ---
    print(f"\n{C.BOLD}{C.CYAN}{'=' * W}{C.RESET}")
    print(f"  {C.GREEN}{C.BOLD}CONNEXION ALPACA PAPER TRADING VALIDEE{C.RESET}")
    print(f"  {C.WHITE}Votre pipeline est pret pour l'execution automatique.{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'=' * W}{C.RESET}\n")
    return True


if __name__ == "__main__":
    success = run_connection_test()
    sys.exit(0 if success else 1)
