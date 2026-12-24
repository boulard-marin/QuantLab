"""Génère README.md à partir de research/README.template.md et de results.json.

Syntaxe des emplacements : ``{{c2/sigma|.1%}}`` — chemin dans results.json
(séparateur ``/``) puis format Python optionnel. Le format ``fr`` remplace le
point décimal par une virgule ; ex. ``{{c4/p_up|.3f fr}}``. Un emplacement
introuvable fait échouer la génération : aucun chiffre ne peut être inventé.
"""

from __future__ import annotations

import json
import re
import sys

from research.lab import data

TEMPLATE = data.ROOT / "research" / "README.template.md"
OUT = data.ROOT / "README.md"
RESULTS = data.ROOT / "research" / "results" / "results.json"
CRYPTO = data.ROOT / "research" / "crypto" / "chiffres.json"      # second programme : {{crypto/...}}
PATTERN = re.compile(r"\{\{([^}|]+)(?:\|([^}]*))?\}\}")


def lookup(results: dict, path: str):
    node = results
    for part in path.strip().split("/"):
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def render(template: str, results: dict) -> str:
    def repl(m: re.Match) -> str:
        value = lookup(results, m.group(1))
        spec = (m.group(2) or "").strip()
        if spec == "len":
            return str(len(value))
        if isinstance(value, list) and not spec:
            return ", ".join(f"`{v}`" for v in value) if value else "aucun"
        if isinstance(value, bool):
            return "oui" if value else "non"
        spec = spec[:-3].strip() if spec.endswith(" fr") else ("" if spec == "fr" else spec)
        text = format(value, spec) if spec else str(value)
        # typographie française pour tout nombre formaté : 1 234,5 et 7,6 %
        if spec and isinstance(value, (int, float)):
            text = text.replace(",", " ").replace(".", ",").replace("%", " %")
        return text.replace("-", "−") if isinstance(value, (int, float)) and text.startswith("-") else text

    return PATTERN.sub(repl, template)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    results["crypto"] = json.loads(CRYPTO.read_text(encoding="utf-8"))
    out = render(TEMPLATE.read_text(encoding="utf-8"), results)
    OUT.write_text(out, encoding="utf-8")
    print(f"README généré : {OUT} ({len(out.splitlines())} lignes)")


if __name__ == "__main__":
    main()
