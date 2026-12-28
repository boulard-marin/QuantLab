"""Exécute tout le laboratoire : figures → docs/figures/, chiffres → research/results/results.json.

Usage (depuis la racine du dépôt) :

    python -m research.run_all              # tous les chapitres
    python -m research.run_all c1 c4        # seulement certains chapitres
    python -m research.build_readme         # réinjecte les chiffres dans README.md

Graine unique : SEED. Aucun chiffre du README n'est écrit à la main.
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
import time

import numpy as np

from research.lab import data, style

SEED = 20260805            # date du gel du modèle V2 : rien de « choisi » après coup
CHAPTERS = ["c1_observer", "c2_brownien", "c3_memoire", "c4_markov", "c5_kelly",
            "c6_indicateurs", "c7_walkforward", "c8_inference", "c9_hors_echantillon"]
RESULTS = data.ROOT / "research" / "results" / "results.json"
FIG_DIR = data.ROOT / "docs" / "figures"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def build_context() -> dict:
    audit, audit_info = data.load_audit()
    fresh, irx, fresh_info = data.load_fresh()
    common = audit.index.intersection(fresh.index)
    rel = (fresh.loc[common, "Close"] / audit.loc[common, "Close"] - 1).abs()
    fresh_info["max_rel_diff_vs_audit_on_overlap"] = float(rel.max())
    fresh_info["n_overlap"] = int(len(common))
    return {"audit": audit, "fresh": fresh, "irx": irx,
            "rf_audit": data.daily_rf(irx, audit.index),
            "rf_fresh": data.daily_rf(irx, fresh.index),
            "seed": SEED, "fig_dir": FIG_DIR, "cache": data.ROOT / "research" / "results" / "cache",
            "info": {"audit": audit_info, "fresh": fresh_info, "freeze_date": data.FREEZE_DATE}}


def main(argv: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    style.apply()
    wanted = [c for c in CHAPTERS if not argv or any(c.startswith(a) for a in argv)]
    ctx = build_context()
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    results["data"] = ctx["info"]
    import matplotlib
    import pandas
    import scipy
    import xgboost
    results["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pandas.__version__, "scipy": scipy.__version__,
                              "matplotlib": matplotlib.__version__, "xgboost": xgboost.__version__,
                              "seed": SEED}
    for name in wanted:
        t0 = time.time()
        mod = importlib.import_module(f"research.chapitres.{name}")
        sortie = mod.run(ctx)
        if "skipped" in sortie and "skipped" not in results.get(name.split("_")[0], {"skipped": ""}):
            # le modèle figé n'est pas versionné : on garde les chiffres publiés, sans les recalculer
            print(f"[--] {name} non rejoué ({sortie['skipped']}) : chiffres publiés conservés")
            sortie = results[name.split("_")[0]]
        results[name.split("_")[0]] = sortie
        ctx[name.split("_")[0]] = results[name.split("_")[0]]
        print(f"[ok] {name} ({time.time() - t0:.1f} s)")
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(_jsonable(results), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats : {RESULTS}")


if __name__ == "__main__":
    main(sys.argv[1:])
