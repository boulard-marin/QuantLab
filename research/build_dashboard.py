"""Construit reports/index.html : la vitrine de démonstration, une page autonome.

Usage (depuis la racine du dépôt) :

    python -m research.build_dashboard

La page ne lit que les fichiers CSV publics de ``reports/``. Elle n'appelle aucun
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
    return {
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
    script = (SOURCES / "dashboard.js").read_text(encoding="utf-8").replace("@@DATA@@", data)
    css = (SOURCES / "dashboard.css").read_text(encoding="utf-8")
    page = (SOURCES / "dashboard.template.html").read_text(encoding="utf-8")
    for key, value in (("SCRIPT_HASH", fingerprint(script)), ("STYLE_HASH", fingerprint(css)),
                       ("STYLE", css), ("SCRIPT", script)):
        page = page.replace(f"@@{key}@@", value)
    return page


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"{OUT} : {OUT.stat().st_size / 1024:.0f} Ko")


if __name__ == "__main__":
    main()
