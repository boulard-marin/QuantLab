"""
Script de téléchargement des données historiques du S&P 500 via yfinance.
Les données sont sauvegardées au format CSV dans data/raw/
"""
import yfinance as yf
import pandas as pd
from pathlib import Path

def download_sp500_data():
    ticker = "^GSPC" # S&P 500
    start_date = "2000-01-01"
    
    # Création du chemin absolu pour la sauvegarde
    base_dir = Path(__file__).resolve().parent.parent.parent
    output_dir = base_dir / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / "sp500_historical.csv"
    
    print(f"Téléchargement des données pour {ticker} depuis {start_date}...")
    df = yf.download(ticker, start=start_date)
    
    if df.empty:
        print("Erreur : Aucune donnée téléchargée.")
        return
        
    print(f"Téléchargement réussi. {len(df)} lignes récupérées.")
    
    # Nettoyage rapide (multi-index éventuel avec yfinance récent)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        
    # Sauvegarde
    df.to_csv(output_file)
    print(f"Données sauvegardées dans : {output_file}")

if __name__ == "__main__":
    download_sp500_data()
