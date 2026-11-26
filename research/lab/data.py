"""Données : instantanés figés, empreintes SHA-256, rafraîchissement explicite.

Deux instantanés de ^NDX (Yahoo Finance via ``yfinance``) :

* **audit** — ``data/raw/nasdaq100_ndx_historical.csv``, 2000-01-03 → 2026-07-31,
  celui sur lequel le modèle V2 a été conçu et figé (2026-08-05) ;
* **frais** — téléchargé ensuite jusqu'à ``FRESH_END`` ; seule sa partie
  postérieure au gel sert de hors-échantillon *véritable*.

Les CSV ne sont pas versionnés (conditions d'utilisation de Yahoo) : on
versionne leur empreinte. ``python -m research.run_all`` vérifie l'empreinte,
signale toute divergence et la consigne dans ``results.json``.
"""

from __future__ import annotations

import hashlib
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

AUDIT_CSV = RAW / "nasdaq100_ndx_historical.csv"
AUDIT_SHA256 = "004688bb50e3c442709fad5302729cc2f7ad4b47f598b8848f37993aa9408393"
FREEZE_DATE = "2026-07-31"        # dernière bougie vue par le modèle V2 figé
FRESH_END = "2026-11-26"          # borne exclusive du téléchargement frais
FRESH_CSV = RAW / "ndx_fresh_2026-11-25.csv"
IRX_CSV = RAW / "irx_fresh_2026-11-25.csv"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_ohlcv(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date").sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def _download(ticker: str, path: pathlib.Path) -> None:
    import yfinance as yf

    d = yf.download(ticker, start="2000-01-01", end=FRESH_END,
                    auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.index.name = "Date"
    d[["Open", "High", "Low", "Close", "Volume"]].to_csv(path)


def load_audit() -> tuple[pd.DataFrame, dict]:
    if not AUDIT_CSV.exists():
        raise FileNotFoundError(
            f"{AUDIT_CSV} absent : lancer `python src/data/download_nasdaq100.py` "
            "(les valeurs peuvent alors différer légèrement de l'instantané d'audit)."
        )
    digest = sha256(AUDIT_CSV)
    df = _read_ohlcv(AUDIT_CSV)
    return df, {"file": AUDIT_CSV.name, "sha256": digest,
                "sha256_matches_reference": digest == AUDIT_SHA256,
                "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
                "n_rows": int(len(df))}


def load_fresh() -> tuple[pd.DataFrame, pd.Series, dict]:
    """^NDX frais + taux sans risque (^IRX, T-bill 13 semaines, % annuel)."""
    if not FRESH_CSV.exists():
        _download("^NDX", FRESH_CSV)
    if not IRX_CSV.exists():
        _download("^IRX", IRX_CSV)
    ndx = _read_ohlcv(FRESH_CSV)
    irx = pd.read_csv(IRX_CSV, parse_dates=["Date"], index_col="Date")["Close"].sort_index()
    info = {"file": FRESH_CSV.name, "sha256": sha256(FRESH_CSV),
            "first": str(ndx.index[0].date()), "last": str(ndx.index[-1].date()),
            "n_rows": int(len(ndx)),
            "irx_file": IRX_CSV.name, "irx_sha256": sha256(IRX_CSV)}
    return ndx, irx, info


def daily_rf(irx: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Rendement quotidien du cash : taux ^IRX annuel (%) / 100 / 252, aligné et prolongé."""
    rf = (irx / 100.0 / 252.0).reindex(index.union(irx.index)).ffill().reindex(index)
    return rf.fillna(0.0)
