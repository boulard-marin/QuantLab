"""La vitrine : page autonome, à jour, sans rien d'autre que les données de la liste blanche."""

from __future__ import annotations

import base64
import hashlib
import re

import pytest

from research import build_dashboard as vitrine

PAGE = vitrine.render()


def test_page_publiee_a_jour():
    assert vitrine.OUT.read_text(encoding="utf-8") == PAGE


@pytest.mark.parametrize(("balise", "regle"), [("script", "script-src"), ("style", "style-src")])
def test_empreinte_csp(balise, regle):
    blocs = re.findall(rf"<{balise}>(.*?)</{balise}>", PAGE, re.S)
    assert len(blocs) == 1
    digest = base64.b64encode(hashlib.sha256(blocs[0].encode("utf-8")).digest()).decode()
    assert f"{regle} 'sha256-{digest}'" in PAGE
    assert "unsafe-" not in PAGE


def test_aucun_appel_exterieur():
    for adresse in re.findall(r"https?://[^\s\"'<]+", PAGE):
        assert adresse == "http://www.w3.org/2000/svg" or re.fullmatch(
            r"https://github\.com/boulard-marin/QuantLab(#readme|/blob/main/docs/[\w/-]+\.md)?", adresse)
    for interdit in ("fetch(", "XMLHttpRequest", "WebSocket", "eval(", "innerHTML", "<form",
                     "<iframe", "<link", "src=", "localStorage", "document.cookie"):
        assert interdit not in PAGE


def test_liste_blanche():
    with pytest.raises(SystemExit):
        vitrine.allowed("inconnu", vitrine.CODES)
    with pytest.raises(SystemExit):
        vitrine.shaped("<script>", r"[0-9a-f]{64}")


def test_colonnes_inattendues_refusees(tmp_path, monkeypatch):
    monkeypatch.setattr(vitrine, "REPORTS", tmp_path)
    (tmp_path / "compte_demo.csv").write_text("date_utc,valeur,secret\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        vitrine.read("compte_demo.csv")


def test_onglets_relies_a_leur_page():
    onglets = re.findall(r'id="o-(\w+)" data-page="(\w+)" aria-controls="page-(\w+)"', PAGE)
    assert [o[0] for o in onglets] == ["bord", "nasdaq", "cryptos", "methode"]
    for a, b, c in onglets:
        assert a == b == c and f'id="page-{a}" aria-labelledby="o-{a}"' in PAGE
    assert "@@" not in PAGE


def test_liens_des_chapitres_existants():
    for page in re.findall(r"QuantLab/blob/main/(docs/[\w/-]+\.md)", PAGE):
        assert (vitrine.ROOT / page).exists(), page


def test_cryptos_sans_la_partie_scellee():
    _, crypto = vitrine.markets()
    assert len(crypto["cours"]) == 30
    assert max(c["d"][-1] for c in crypto["cours"].values()) == "2023-11-30"
