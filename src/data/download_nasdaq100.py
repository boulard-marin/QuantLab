"""
download_nasdaq100.py
=====================
Téléchargement des données historiques du NASDAQ 100 (^NDX) via yfinance.
Sauvegarde le CSV brut dans data/raw/nasdaq100_ndx_historical.csv,
le fichier lu par research/lab/data.py (instantané d'audit).

Note
----
Le NASDAQ 100 (^NDX) est un indice de prix — yfinance ne retourne pas de
volume natif pour cet indice. La colonne Volume sera présente mais à 0.
Le pipeline build_feature_set gère ce cas (Volume_Ratio → 1.0).
"""
import yfinance as yf
import pandas as pd
from pathlib import Path


# Borne exclusive : la dernière séance gardée est celle du 2026-07-31.
END_DATE = "2026-08-01"


def download_nasdaq100_data(start_date: str = "2000-01-01",
                            end_date: str | None = END_DATE) -> pd.DataFrame:
    """
    Télécharge l'historique complet du NASDAQ 100 (^NDX).

    Parameters
    ----------
    start_date : str
        Date de début au format 'YYYY-MM-DD' (défaut: 2000-01-01).
    end_date : str | None
        Date de fin exclue ; None pour aller jusqu'à aujourd'hui.

    Returns
    -------
    pd.DataFrame
        DataFrame OHLCV indexé par Date, sauvegardé en CSV.
    """
    ticker = "^NDX"  # NASDAQ 100 Index

    # Chemin absolu robuste (indépendant du CWD)
    base_dir = Path(__file__).resolve().parent.parent.parent
    output_dir = base_dir / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "nasdaq100_ndx_historical.csv"

    print(f"Téléchargement des données pour {ticker} depuis {start_date}...")
    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=True)

    if df.empty:
        raise ValueError(
            f"Erreur : Aucune donnée téléchargée pour {ticker}. "
            "Vérifiez votre connexion internet ou le symbole."
        )

    print(f"[OK] Telechargement reussi : {len(df)} jours de donnees.")
    print(f"  Periode : {df.index[0].date()} --> {df.index[-1].date()}")

    # Nettoyage du MultiIndex yfinance ≥ 0.2.x
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    # S'assurer que les colonnes OHLCV sont présentes
    expected_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans les données : {missing}")

    # Conserver uniquement les colonnes OHLCV
    df = df[expected_cols].copy()

    # Le Volume du ^NDX est souvent 0 ou NaN — on le remplace par NaN
    # pour que build_feature_set retourne Volume_Ratio = 1.0 (neutre)
    if df["Volume"].sum() == 0:
        df["Volume"] = float("nan")
        print("  [WARN] Volume natif absent pour ^NDX (indice de prix) --> NaN.")

    # Suppression des jours fériés (NaN sur Close)
    df.dropna(subset=["Close"], inplace=True)

    # Index nommé 'Date' pour compatibilité avec le pipeline
    df.index.name = "Date"

    # Sauvegarde CSV
    df.to_csv(output_file)
    print(f"[OK] Donnees sauvegardees : {output_file}")
    print(f"  Taille du fichier    : {output_file.stat().st_size / 1024:.1f} Ko")

    return df


if __name__ == "__main__":
    df = download_nasdaq100_data()
    print("\n--- Aperçu ---")
    print(df.tail(5).to_string())
