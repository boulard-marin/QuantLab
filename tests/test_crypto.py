"""Second programme : chaque formule des chapitres, et chaque extrait de code, vérifiés ici."""

import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from research.crypto import (causalite, couts, dependance, detection, hasard, largeur, long_court,
                             mondes, portage, sceau, univers)
from research.livre import decision

RACINE = pathlib.Path(__file__).resolve().parents[1]
C = json.loads((RACINE / "research/crypto/chiffres.json").read_text(encoding="utf-8"))
DOCS = sorted((RACINE / "docs/laboratoire").glob("*.md")) + sorted((RACINE / "docs/livre").glob("*.md"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ── Les documents ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("page", DOCS, ids=lambda p: p.name)
def test_extraits_identiques_au_code(page):
    for bloc in re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S):
        entete, _, corps = bloc.partition("\n")
        source = (RACINE / entete.removeprefix("# ").strip()).read_text(encoding="utf-8")
        assert corps.strip() in source, f"extrait périmé dans {page.name} : {entete}"


@pytest.mark.parametrize("page", [*DOCS, RACINE / "README.md"], ids=lambda p: p.name)
def test_liens_locaux_existants(page):
    for lien in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf-8")):
        if not lien.startswith("http"):
            assert (page.parent / lien).exists(), f"{page.name} → {lien}"


# ── Coûts et détection ───────────────────────────────────────────────────────

def test_seuil_un_actif_bitcoin():
    a = C["arbres_contre_droite"]
    assert couts.seuil_un_actif(a["cout"], a["q"], a["sigma"]) == pytest.approx(a["seuil"], abs=2e-4)


def test_seuil_annule_le_gain_simule(rng):
    n, sigma, c = 400_000, 0.036, 0.0015
    rho = couts.seuil_un_actif(c, 0.5, sigma)              # prévision sans mémoire : q = 1/2
    f = rng.standard_normal(n)
    r = sigma * (rho * f + np.sqrt(1 - rho ** 2) * rng.standard_normal(n))
    p = np.sign(f)
    net = p[1:] * r[1:] - c * np.abs(np.diff(p))
    assert abs(net.mean()) < 4 * net.std() / np.sqrt(n)


def test_frequence_inversion(rng):
    phi, n = 0.8, 200_000
    f, bruit = np.zeros(n), rng.standard_normal(n)
    for t in range(1, n):
        f[t] = phi * f[t - 1] + bruit[t]
    assert np.mean(np.sign(f[1:]) != np.sign(f[:-1])) == pytest.approx(couts.frequence_inversion(phi), abs=0.01)


def test_planchers_et_durees():
    assert detection.z_total() == pytest.approx(2.4865, abs=1e-4)
    assert detection.plancher(1456) == pytest.approx(0.0652, abs=5e-5)
    assert detection.plancher(1456, n_tests=5) == pytest.approx(0.0830, abs=5e-5)
    assert detection.annees_requises(0.5) == pytest.approx(24.7, abs=0.05)
    assert detection.risque_de_fausse_decouverte(20) == pytest.approx(0.64, abs=0.005)


def test_carte_seuil_plus_plancher():
    n = C["panneau"]["rendements"]
    for nom in ("Illiquidité", "Faible volatilité", "Volume anormal", "Momentum 21 jours"):
        v = C["carte"][nom]
        assert detection.requis(v["seuil"], n, v["largeur"]) == pytest.approx(v["requis"], abs=3e-4)


# ── Largeur et long-court ────────────────────────────────────────────────────

def test_largeurs_limites():
    assert largeur.largeur_equicorrelee(20, 0.3) == pytest.approx(2.99, abs=0.01)
    assert largeur.largeur_commune(np.eye(10)) == 10
    assert largeur.largeur_commune(np.ones((10, 10))) == 1
    assert largeur.largeur_specifique(np.eye(10)) == 10


def test_largeur_portefeuille_inverse_de_la_variance_de_l_ic(rng):
    n = 12
    e = rng.standard_normal((40_000, n))
    e -= e.mean(axis=1, keepdims=True)
    w = np.stack([long_court.poids_de_rang(rng.standard_normal(n)) for _ in range(len(e))])
    ic = (w * e).sum(1) / (np.linalg.norm(w, axis=1) * np.linalg.norm(e, axis=1))
    assert largeur.largeur_portefeuille(w, np.cov(e.T)) == pytest.approx(1 / ic.var(), rel=0.03)


def test_identite_long_court(rng):
    w, r = long_court.poids_de_rang(rng.standard_normal(28)), rng.normal(0.01, 0.04, 28)
    gain, ic, m = long_court.decomposer(w, r)
    assert gain == pytest.approx(ic * m, abs=1e-15)
    assert w.sum() == pytest.approx(0, abs=1e-12)
    assert np.abs(w).sum() == pytest.approx(2)


def test_chevauchement_reduit_la_rotation(rng):
    w = np.stack([long_court.poids_de_rang(rng.standard_normal(28)) for _ in range(300)])
    v = long_court.portefeuille_chevauchant(w, 7)
    rot = lambda x: np.mean([long_court.rotation(a, b) for a, b in zip(x[10:], x[11:])])
    assert rot(v) < rot(w) / 5


def test_comptabilite_du_momentum():
    m = C["momentum_transversal"]
    assert m["brut_pb"] - m["frais_pb"] == pytest.approx(m["net_pb"], abs=0.011)
    assert m["ic95"][1] < m["seuil"]


# ── Dépendance, causalité, hasard ────────────────────────────────────────────

def test_hac_retrouve_la_variance_de_long_terme(rng):
    phi, n = 0.6, 200_000
    x, bruit = np.zeros(n), rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + bruit[t]
    gonflement = (dependance.erreur_type_hac(x, 60) / dependance.erreur_type_hac(x, 0)) ** 2
    assert gonflement == pytest.approx(dependance.variance_long_terme_ar1(phi), rel=0.06)


def test_bootstrap_par_blocs_garde_la_memoire(rng):
    x = np.repeat(rng.standard_normal(400), 10)            # dix jours identiques à la suite
    seul = dependance.bootstrap_par_blocs(x, 1, 1000, rng).std()
    blocs = dependance.bootstrap_par_blocs(x, 50, 1000, rng).std()
    assert blocs > 2.5 * seul


def test_erreur_hac_du_momentum_annuel():
    m = C["momentum_12_1"]
    assert m["erreur_hac"] / m["erreur_naive"] == pytest.approx(3.59, abs=0.01)


PRIX = pd.DataFrame({"cloture": np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 400)))})


def test_causalite_accepte_le_passe():
    causalite.verifier_causalite(lambda d: d["cloture"].rolling(20).mean(), PRIX)


@pytest.mark.parametrize("fuite", [
    lambda d: d["cloture"].shift(-1),
    lambda d: d["cloture"].rolling(21, center=True).mean(),
    lambda d: (d["cloture"] - d["cloture"].mean()) / d["cloture"].std(),
    lambda d: d["cloture"].rank(pct=True),
], ids=["décalage", "fenêtre centrée", "normalisation globale", "rang global"])
def test_causalite_refuse_le_futur(fuite):
    with pytest.raises(causalite.FuiteTemporelle):
        causalite.verifier_causalite(fuite, PRIX)


def test_hasard_apparie(rng):
    s = hasard.signal_aleatoire_apparie(200_000, 0.66, 0.34, rng)
    assert s.mean() == pytest.approx(0.66, abs=0.01)
    assert np.abs(np.diff(s)).mean() == pytest.approx(0.34, abs=0.01)
    with pytest.raises(ValueError):
        hasard.signal_aleatoire_apparie(100, 0.999, 0.5, rng)


# ── Sceau, univers, mondes, portage ──────────────────────────────────────────

def test_sceau_et_journal():
    assert sceau.empreinte({"a": 1, "b": 2}) == sceau.empreinte({"b": 2, "a": 1})
    j = sceau.Journal()
    for seuil in (0.50, 0.52, 0.54, 0.54):
        j.ajouter({"seuil": seuil})
    assert j.intact() and j.nombre_d_essais() == 3
    j.lignes.pop()
    assert j.intact()                                      # la limite connue : fin tronquée
    j.lignes[0]["essai"]["seuil"] = 0.99
    assert not j.intact()


def test_decision_ecrite_d_avance():
    regles = [{"mesure": "ic_borne_basse", "min": 0.0, "si_echec": "REJET"},
              {"mesure": "jours", "min": 499, "si_echec": "INCONCLUSIF"}]
    assert sceau.decider(regles, {"ic_borne_basse": -0.0347, "jours": 546}) == "REJET"
    assert sceau.decider(regles, {"ic_borne_basse": 0.01, "jours": 200}) == "INCONCLUSIF"
    assert sceau.decider(regles, {"ic_borne_basse": 0.01, "jours": 546}) == "ACCEPTATION"


def test_univers_garde_les_disparues_et_ignore_le_futur():
    jours = pd.date_range("2019-10-03", "2020-06-30")
    vol = pd.DataFrame({"MORTE": 9.0, "GRANDE": 5.0, "FUSEE": 1.0, "TARD": 99.0}, index=jours)
    vol.loc["2020-01-01":, "FUSEE"] = 1e9
    fiches = pd.DataFrame({"premiere": pd.to_datetime(["2019-01-01"] * 3 + ["2019-12-01"]),
                           "derniere": pd.to_datetime(["2020-03-01"] + ["2026-01-01"] * 3)}, index=vol.columns)
    assert univers.univers_au_depart(fiches, vol, "2019-10-03", "2020-01-01", 2) == ["MORTE", "GRANDE"]


def test_monde_vide_et_piege_du_beta():
    assert mondes.taux_de_fausses_alertes(0.0, 200, 7) < 0.09
    assert mondes.taux_de_fausses_alertes(1.0, 200, 7) > 0.30


def test_portage():
    assert portage.coupon_annuel() == pytest.approx(0.1095)
    assert portage.rendement_du_jour(0.05, 0.05, 0.0003) == pytest.approx(0.0003)
    p = C["portage"]
    assert dependance.observations_effectives(p["jours_disponibles"], p["facteur_variance"]) == pytest.approx(18.7, abs=0.1)


# ── Exercices du livre ───────────────────────────────────────────────────────

def test_valeur_point_fixe():
    P, R = np.array([[0.9, 0.1], [0.4, 0.6]]), np.array([1.0, -1.0])
    V = decision.valeur_exacte(P, R, 0.95)
    assert V == pytest.approx(R + 0.95 * P @ V)
    V2, _, _ = decision.iteration_de_valeur(P[None], R[:, None], 0.95)
    assert V2 == pytest.approx(V, abs=1e-8)


def test_execution_decoupee():
    plan, cout = decision.vendre_en_plusieurs_fois(100, 5, 0.01, 0.0)
    assert plan == [20] * 5 and cout == pytest.approx(5 * 0.01 * 20 ** 2)
    assert sum(decision.vendre_en_plusieurs_fois(100, 5, 0.01, 0.004)[0]) == 100


def test_equivalent_certain(rng):
    mu, s, a = 0.05, 0.2, 3.0
    x = rng.normal(mu, s, 2_000_000)
    assert -np.log(np.exp(-a * x).mean()) / a == pytest.approx(decision.equivalent_certain_cara(mu, s, a), abs=1e-3)
