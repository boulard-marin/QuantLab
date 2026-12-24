"""Sceller un protocole avant de voir le résultat, et tenir un journal d'essais infalsifiable
en silence."""

from __future__ import annotations

import hashlib
import json


def empreinte(objet: dict) -> str:
    """SHA-256 d'une forme JSON canonique : même contenu, même empreinte."""
    texte = json.dumps(objet, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def decider(regles: list[dict], mesures: dict[str, float]) -> str:
    """Applique des règles écrites d'avance ; REJET l'emporte sur INCONCLUSIF.

    Une règle : {"mesure": "ic_borne_basse", "min": 0.0, "si_echec": "REJET"}.
    """
    echecs = {r["si_echec"] for r in regles if not mesures[r["mesure"]] > r["min"]}
    return "REJET" if "REJET" in echecs else "INCONCLUSIF" if echecs else "ACCEPTATION"


class Journal:
    """Journal en ajout seul : chaque ligne contient l'empreinte de la précédente."""

    def __init__(self) -> None:
        self.lignes: list[dict] = []

    def ajouter(self, essai: dict) -> str:
        precedent = self.lignes[-1]["chaine"] if self.lignes else "0" * 64
        chaine = empreinte({"precedent": precedent, "essai": essai})
        self.lignes.append({"essai": essai, "chaine": chaine})
        return chaine

    def intact(self) -> bool:
        """Détecte une retouche ; NE détecte PAS les dernières lignes supprimées."""
        precedent = "0" * 64
        for ligne in self.lignes:
            if ligne["chaine"] != empreinte({"precedent": precedent, "essai": ligne["essai"]}):
                return False
            precedent = ligne["chaine"]
        return True

    def nombre_d_essais(self) -> int:
        """Protocoles distincts : quatre seuils essayés comptent quatre fois."""
        return len({empreinte(ligne["essai"]) for ligne in self.lignes})
