"""Construit reports/index.html : la vitrine de démonstration, une page autonome.

Usage (depuis la racine du dépôt) :

    python -m research.build_dashboard

La page ne lit que les fichiers CSV publics de ``reports/`` et les résultats publiés
(``research/results/results.json``, ``research/crypto/chiffres.json``). Elle n'appelle aucun
serveur et ne charge rien d'ailleurs. Sa politique de sécurité (CSP) n'autorise que
le script et le style ci-contre, désignés par leur empreinte SHA-256.

Rien n'entre dans la page sans figurer dans une liste blanche : colonnes attendues,
noms de code connus, statuts connus. Toute autre donnée arrête la construction.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "index.html"
SOURCES = Path(__file__).parent
START = 100_000.0
CODES = {"Alba", "Brume", "Cobalt", "Dune"}
SIMULATED = {"Vigie", "Faucon", "Sentinelle", "Garder l'indice"}
PHASES = {"Backtest", "Modèle figé"}
STATUS = {"annoncé", "en cours", "clos"}
COLUMNS = {
    "carnet_papier.csv": ["trade", "strategie", "annonce_utc", "empreinte", "statut",
                          "resultat_net", "montant"],
    "compte_demo.csv": ["date_utc", "valeur", "devise", "resultat_latent", "positions_ouvertes"],
    "trades_simules.csv": ["strategie", "phase", "marche", "sens", "entree", "sortie", "jours",
                           "resultat_net", "gain_eur"],
    "courbes_simulees.csv": ["phase", "strategie", "semaine", "capital"],
    "nasdaq_mensuel.csv": ["mois", "indice", "baisse"],
    "nasdaq_memoire.csv": ["retard", "sens", "ampleur"],
    "cryptos_indices.csv": ["paire", "date", "indice"],
    "bilan_simule.csv": ["phase", "strategie", "debut", "fin", "capital_final", "pire_baisse",
                         "sharpe"],
}


def read(name: str) -> list[dict[str, str]]:
    with (REPORTS / name).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS[name]:
            raise SystemExit(f"{name} : colonnes inattendues {reader.fieldnames}")
        return list(reader)


def allowed(value: str, known: set[str]) -> str:
    if value not in known:
        raise SystemExit(f"Valeur hors liste blanche : {value!r}")
    return value


def shaped(value: str, pattern: str) -> str:
    if not re.fullmatch(pattern, value):
        raise SystemExit(f"Format inattendu : {value!r}")
    return value


def published(path: str) -> dict:
    return json.loads((SOURCES / path).read_text(encoding="utf-8"))


def markets() -> tuple[dict[str, object], dict[str, object]]:
    """Séries des onglets « Nasdaq-100 » et « 30 cryptos »."""
    lab, coins = published("results/results.json"), published("crypto/chiffres.json")
    month, lags = read("nasdaq_mensuel.csv"), read("nasdaq_memoire.csv")
    models = lab["c7"]["table"]
    nasdaq = {
        "mois": [shaped(r["mois"], r"\d{4}-\d{2}") for r in month],
        "indice": [round(float(r["indice"]), 1) for r in month],
        "baisse": [round(float(r["baisse"]), 3) for r in month],
        "memoire": {k: [round(float(r[k]), 3) for r in lags] for k in ("sens", "ampleur")},
        "hausse": [round(lab["c4"][k], 4) for k in ("p_up_given_up", "p_up_given_down", "p_up")],
        "regimes": [[round(p, 3) for p in row] for row in lab["c4"]["regimes"]["P"]],
        "versions": {"min": round(lab["c7"]["garden"]["sharpe_min"], 4),
                     "max": round(lab["c7"]["garden"]["sharpe_max"], 4),
                     "choisie": round(models["XGBoost V2 (18 indicateurs, tuné)"]["sharpe"], 4),
                     "indice": round(models["Buy & Hold ^NDX"]["sharpe"], 4)},
    }
    known, prices = set(coins["panneau"]["paires"]), {}
    for r in read("cryptos_indices.csv"):
        pair = prices.setdefault(allowed(r["paire"], known).removesuffix("USDT"), {"d": [], "v": []})
        pair["d"].append(shaped(r["date"], r"202[0-3]-\d{2}-\d{2}"))
        pair["v"].append(float(r["indice"]))
    momentum = coins["momentum_transversal"]
    crypto = {
        "cours": prices, "largeur": coins["panneau"]["largeur_commune"],
        "momentum": {"dates": momentum["dates"], "cumul": momentum["ic_cumule"]},
        "frais": sorted(([k, v["frais_annuels"]] for k, v in coins["carte"].items()),
                        key=lambda x: x[1]),
        "portage": list(coins["portage"]["exces_par_an"].items()),
    }
    return nasdaq, crypto


def figures() -> dict[str, str]:
    """Chiffres cités dans le texte des onglets, écrits à la française."""
    lab, coins = published("results/results.json"), published("crypto/chiffres.json")
    momentum, panel = coins["momentum_transversal"], coins["panneau"]

    def fr(x: float, digits: int, plus: str = "") -> str:
        return f"{x:{plus}.{digits}f}".replace("-", "−").replace(".", ",")

    return {
        "ANNEES": str(int(lab["data"]["audit"]["last"][:4]) - int(lab["data"]["audit"]["first"][:4])),
        "GEL_MODELE": fr(-100 * lab["c9"]["v2"]["total_return"], 1) + " %",
        "GEL_INDICE": fr(-100 * lab["c9"]["bh"]["total_return"], 1) + " %",
        "AUC_AVANT": fr(lab["c7"]["audit_view"]["v2"]["auc"], 2), "AUC_APRES": fr(lab["c9"]["auc"], 2),
        "LARGEUR": fr(panel["largeur_commune"], 1), "CORRELATION": fr(panel["correlation_moyenne"], 2),
        "BRUT": fr(momentum["brut_pb"], 2, "+"), "FRAIS": fr(momentum["frais_pb"], 2),
        "NET": fr(momentum["net_pb"], 2),
    }


def payload() -> dict[str, object]:
    day = r"\d{4}-\d{2}-\d{2}"
    curves: dict[str, dict[str, list[float]]] = {}
    weeks: dict[str, list[str]] = {}
    for r in read("courbes_simulees.csv"):
        phase, name = allowed(r["phase"], PHASES), allowed(r["strategie"], SIMULATED)
        curves.setdefault(phase, {}).setdefault(name, []).append(round(float(r["capital"])))
        if name == "Garder l'indice":
            weeks.setdefault(phase, []).append(shaped(r["semaine"], day))
    if any(len(c) != len(weeks[p]) for p, group in curves.items() for c in group.values()):
        raise SystemExit("Courbes de longueurs différentes")
    demo = read("compte_demo.csv")
    if {r["devise"] for r in demo} != {"EUR"}:
        raise SystemExit("Devise inattendue")
    nasdaq, crypto = markets()
    return {
        "nasdaq": nasdaq,
        "crypto": crypto,
        "depart": START,
        "demo": [{"date": shaped(r["date_utc"], day), "valeur": float(r["valeur"]),
                  "positions": int(r["positions_ouvertes"])} for r in demo],
        "carnet": [{"trade": shaped(r["trade"], r"C-\d{3}"), "code": allowed(r["strategie"], CODES),
                    "annonce": shaped(r["annonce_utc"][:10], day),
                    "empreinte": shaped(r["empreinte"], r"[0-9a-f]{64}"),
                    "statut": allowed(r["statut"], STATUS),
                    "net": float(r["resultat_net"]) if r["resultat_net"] else None,
                    "montant": float(r["montant"])} for r in read("carnet_papier.csv")],
        "semaines": weeks,
        "courbes": curves,
        "bilan": [{"phase": allowed(r["phase"], PHASES), "nom": allowed(r["strategie"], SIMULATED),
                   "capital": round(float(r["capital_final"])), "baisse": float(r["pire_baisse"]),
                   "sharpe": float(r["sharpe"])} for r in read("bilan_simule.csv")],
        "trades": [[allowed(r["strategie"], SIMULATED), allowed(r["phase"], PHASES),
                    shaped(r["entree"], day), shaped(r["sortie"], day), int(r["jours"]),
                    float(r["resultat_net"]), round(float(r["gain_eur"]))]
                   for r in reversed(read("trades_simules.csv"))],
    }


def fingerprint(text: str) -> str:
    return "sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode()


def render() -> str:
    data = json.dumps(payload(), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    script = "".join((SOURCES / name).read_text(encoding="utf-8")
                     for name in ("dashboard.js", "dashboard_onglets.js")).replace("@@DATA@@", data)
    css = (SOURCES / "dashboard.css").read_text(encoding="utf-8")
    page = (SOURCES / "dashboard.template.html").read_text(encoding="utf-8")
    for key, value in (("SCRIPT_HASH", fingerprint(script)), ("STYLE_HASH", fingerprint(css)),
                       ("STYLE", css), ("SCRIPT", script), *figures().items()):
        page = page.replace(f"@@{key}@@", value)
    return page


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"{OUT} : {OUT.stat().st_size / 1024:.0f} Ko")


if __name__ == "__main__":
    main()
