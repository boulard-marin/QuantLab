
/* ==== onglets Nasdaq-100, 30 cryptos et Méthode ==== */
const MOIS = ["janv.", "févr.", "mars", "avril", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."];
const moisAn = s => MOIS[+s.slice(5, 7) - 1] + " " + s.slice(0, 4);
const pct = (x, d = 0) => signe(x * 100, d, "%");
const debout = (x, d = 0) => (x < 0 ? "−" : "") + nb(Math.abs(x), d);

/* ---- choix de l'onglet : l'adresse (#nasdaq…) garde la page ouverte et se partage ---- */
const ONGLETS = [...document.querySelectorAll("[role=tab]")];
function ouvrir(nom, bouger) {
  const actif = ONGLETS.find(o => o.dataset.page === nom) || ONGLETS[0];
  for (const o of ONGLETS) {
    o.setAttribute("aria-selected", o === actif);
    o.tabIndex = o === actif ? 0 : -1;
    $("page-" + o.dataset.page).hidden = o !== actif;
  }
  ZONES.forEach(verifier => verifier());
  if (bouger) window.scrollTo(0, 0);
}
ONGLETS.forEach((o, i) => {
  o.addEventListener("click", () => {
    history.replaceState(null, "", "#" + o.dataset.page);
    ouvrir(o.dataset.page, true);
  });
  o.addEventListener("keydown", ev => {
    const k = {ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: ONGLETS.length - 1}[ev.key];
    if (k === undefined) return;
    ev.preventDefault();
    const suivant = ONGLETS[(k + ONGLETS.length) % ONGLETS.length];
    suivant.focus(); suivant.click();
  });
});
window.addEventListener("hashchange", () => ouvrir(location.hash.slice(1), true));
ouvrir(location.hash.slice(1), false);

/* ---- Nasdaq-100 ---- */
let vueNdx = "Valeur";
function nasdaq() {
  const valeur = vueNdx === "Valeur", m = D.nasdaq.mois;
  $("vues-ndx").replaceChildren(...["Valeur", "Baisses"].map(v => bouton(v, v === vueNdx, () => { vueNdx = v; nasdaq(); })));
  courbe($("ndx"), {H: 320, n: m.length, log: valeur, reperes: valeur ? [25, 50, 100, 200, 400, 800] : [0, -.2, -.4, -.6, -.8],
    series: [{v: valeur ? D.nasdaq.indice : D.nasdaq.baisse, c: valeur ? V : R, lueur: true}], aire: true, base: valeur ? undefined : 0,
    axeY: v => valeur ? nb(v) + " €" : debout(v * 100) + " %", dates: m.map(q => q + "-01"),
    nom: valeur ? "Valeur de 100 euros placés en janvier 2000, mois par mois" : "Baisse depuis le plus haut, mois par mois",
    lire: i => { $("ndx-lu").textContent = `${moisAn(m[i])} : 100 € valent ${nb(D.nasdaq.indice[i])} €, au pire du mois ${nb(-D.nasdaq.baisse[i] * 100)} % sous le plus haut.`; }});
}
function memoire() {
  const M = D.nasdaq.memoire;
  courbe($("memoire"), {H: 210, n: M.ampleur.length, series: [{v: M.sens, c: G}, {v: M.ampleur, c: V, lueur: true}], reperes: [0, .1, .2, .3],
    axeY: v => nb(v, 1), axeX: i => (i + 1) % 10 === 0 ? `${i + 1} j` : "", nom: "Mémoire du sens et de l'ampleur des mouvements, selon le retard en jours",
    lire: i => { $("memoire-lu").replaceChildren(`À ${i + 1} jour${i ? "s" : ""} : `, el("span", {class: "v"}, `ampleur ${debout(M.ampleur[i], 2)}`), `, sens ${debout(M.sens[i], 2)}`); }});
}
/* barres fines horizontales : [nom, valeur, texte, couleur] */
function reglettes(zone, lignes, max) {
  zone.replaceChildren(...lignes.map(([nom, v, t, c]) => {
    const plein = el("b", {class: c});
    plein.style.width = Math.max(.6, 100 * Math.abs(v) / max) + "%";
    return el("div", {class: "reglette"}, el("span", {}, nom), el("strong", {class: c}, t), el("div", {class: "rail"}, plein));
  }));
}
function regimes() {
  const noms = ["Calme", "Normal", "Agité"];
  $("regimes").replaceChildren(el("tr", {}, el("th", {scope: "col"}, "Ce mois-ci"), ...noms.map(n => el("th", {scope: "col"}, "Puis " + n.toLowerCase()))),
    ...D.nasdaq.regimes.map((l, i) => el("tr", {}, el("th", {scope: "row"}, noms[i]), ...l.map((p, j) => {
      const c = el("td", {}, nb(p * 100) + " %");
      c.style.background = i === j ? `rgba(34,195,126,${(p * .75).toFixed(2)})` : `rgba(160,170,164,${(p * .4).toFixed(2)})`;
      return c;
    }))));
}
function versions() {
  const J = D.nasdaq.versions, L = $("versions").clientWidth, H = 118, a = .6, b = 1.5, X = v => 12 + (v - a) * (L - 24) / (b - a), y = 62;
  const s = el("svg", {viewBox: `0 0 ${L} ${H}`, role: "img", "aria-label": `Sharpe des 32 versions : de ${nb(J.min, 2)} à ${nb(J.max, 2)}. Indice gardé : ${nb(J.indice, 2)}.`});
  s.append(el("line", {x1: X(a), x2: X(b), y1: y, y2: y, stroke: L0, "stroke-width": 2}),
    el("line", {x1: X(J.min), x2: X(J.max), y1: y, y2: y, stroke: V, "stroke-width": 6, "stroke-linecap": "round", class: "lueur v"}));
  for (const [v, t, c, haut] of [[J.indice, "Indice gardé", G, true], [J.choisie, "La version choisie", N, true], [J.min, "la moins bonne", V, false], [J.max, "la meilleure", V, false]])
    s.append(el("circle", {cx: X(v), cy: y, r: haut ? 6 : 4, fill: c, stroke: "#121614", "stroke-width": 2}),
      texte(X(v), haut ? y - 32 : y + 26, t, {"text-anchor": "middle"}), texte(X(v), haut ? y - 15 : y + 43, nb(v, 2), {"text-anchor": "middle", "font-weight": 700, fill: c}));
  $("versions").replaceChildren(s);
}

/* ---- 30 cryptos ---- */
const COINS = Object.entries(D.crypto.cours).map(([nom, c], rang) => ({nom, rang, ...c, fin: c.v[c.v.length - 1], bilan: c.v[c.v.length - 1] / 100 - 1}));
const TRIS = {"Par volume en 2019": (a, b) => a.rang - b.rang, "Les meilleures": (a, b) => b.bilan - a.bilan, "Les pires": (a, b) => a.bilan - b.bilan};
const LONG = COINS.reduce((a, c) => c.d.length > a.d.length ? c : a), VIVANTES = c => c.d[c.d.length - 1] === LONG.d[LONG.d.length - 1];
let tri = "Par volume en 2019", coin = COINS[0];
const fois = b => b >= 1 ? `× ${nb(b + 1, b < 9 ? 1 : 0)}` : pct(b);
function trace(v, X, Y) { return v.map((q, i) => X(i).toFixed(1) + "," + Y(q).toFixed(1)).join(" "); }
function grandeCrypto() {
  const c = coin.bilan >= 0 ? V : R;
  courbe($("coin"), {H: 330, n: LONG.d.length, log: true, reperes: [10, 100, 1000, 10000], axeY: v => nb(v) + " €", dates: LONG.d,
    series: [...COINS.filter(q => q !== coin).map(q => ({v: q.v, c: "#3a433e", fin: true})), {v: coin.v, c, lueur: true}],
    nom: `100 euros placés sur ${coin.nom} le 1er janvier 2020, comparés aux 29 autres`,
    lire: i => {
      const k = Math.min(i, coin.v.length - 1);
      $("coin-lu").replaceChildren(el("strong", {}, coin.nom), `, ${jour(coin.d[k])} : 100 € valent `, el("strong", {class: teinte(coin.v[k] - 100)}, nb(coin.v[k]) + " €"),
        VIVANTES(coin) ? "." : `. Le symbole s'arrête le ${jour(coin.d[coin.d.length - 1])}.`);
    }});
}
function tuiles() {
  $("tris").replaceChildren(...Object.keys(TRIS).map(t => bouton(t, t === tri, () => {
    tri = t; tuiles(); [...$("tris").children].find(b => b.textContent === t).focus();
  })));
  $("tuiles").replaceChildren(...[...COINS].sort(TRIS[tri]).map(q => {
    const c = q.bilan >= 0 ? V : R, l = q.v.map(Math.log10), a = Math.min(...l), b = Math.max(...l), n = LONG.d.length - 1;
    const s = el("svg", {viewBox: "0 0 120 36", "aria-hidden": "true", preserveAspectRatio: "none"},
      el("polyline", {points: trace(l, i => 2 + i * 116 / n, v => 33 - (v - a) * 30 / (b - a || 1)), fill: "none", stroke: c, "stroke-width": 1.6, "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round"}));
    const t = el("button", {type: "button", "aria-pressed": q === coin, class: "tuile " + teinte(q.bilan)}, el("strong", {}, q.nom), el("span", {class: teinte(q.bilan)}, fois(q.bilan)), s);
    t.addEventListener("click", () => {
      coin = q; grandeCrypto();
      for (const x of $("tuiles").children) x.setAttribute("aria-pressed", x === t);
    });
    return t;
  }));
}
function paris() {
  const n = D.crypto.largeur, L = 300, s = el("svg", {viewBox: `0 0 ${L} 96`, role: "img", "aria-label": `Trente cryptos, mais ${nb(n, 1)} pari vraiment différent`});
  for (let i = 0; i < 30; i++) {
    const x = 15 + (i % 10) * 30, y = 16 + Math.floor(i / 10) * 32, part = Math.max(0, Math.min(1, n - i));
    s.append(el("circle", {cx: x, cy: y, r: 9, fill: "none", stroke: "#3a433e", "stroke-width": 1.5}));
    if (part) s.append(el("circle", {cx: x, cy: y, r: (9 * Math.sqrt(part)).toFixed(1), fill: V, class: "lueur v"}));
  }
  $("paris").replaceChildren(s);
}
function momentum() {
  const M = D.crypto.momentum;
  courbe($("momentum"), {H: 210, n: M.dates.length, dates: M.dates, series: [{v: M.cumul, c: R, lueur: true}], base: 0, aire: true, reperes: [2, 0, -2, -4, -6, -8], axeY: v => debout(v),
    nom: "Somme des corrélations quotidiennes entre la prévision et la réalité",
    lire: i => { $("momentum-lu").textContent = `Au ${jour(M.dates[i])}, score cumulé : ${debout(M.cumul[i], 1)}`; }});
}

/* ---- Méthode : combien d'années pour voir un effet ? ---- */
const annees = s => (2.4865 / s) ** 2;
function patience() {
  const s = +$("sharpe").value, a = annees(s), P = Array.from({length: 57}, (_, i) => .2 + i * .05);
  $("sharpe-lu").textContent = nb(s, 2);
  $("annees").textContent = a >= 10 ? `${nb(a)} ans` : a >= 1 ? `${nb(a, 1)} an${a >= 2 ? "s" : ""}` : `${nb(a * 12)} mois`;
  courbe($("patience"), {H: 210, n: P.length, log: true, reperes: [1, 3, 10, 30, 100], axeY: v => nb(v) + (v > 1 ? " ans" : " an"), axeX: i => [6, 16, 26, 36, 46, 56].includes(i) ? nb(P[i], 1) : "",
    series: [{v: P.map(annees), c: V, lueur: true}], marque: Math.round((s - .2) / .05), nom: "Années d'observation nécessaires selon le ratio de Sharpe"});
}
$("sharpe").addEventListener("input", patience);

auRedimensionnement($("ndx"), nasdaq);
auRedimensionnement($("memoire"), memoire);
auRedimensionnement($("versions"), versions);
reglettes($("pile"), [["Après une hausse", D.nasdaq.hausse[0], nb(D.nasdaq.hausse[0] * 100, 1) + " %", "v"], ["Après une baisse", D.nasdaq.hausse[1], nb(D.nasdaq.hausse[1] * 100, 1) + " %", "v"], ["Un jour quelconque", D.nasdaq.hausse[2], nb(D.nasdaq.hausse[2] * 100, 1) + " %", ""]], 1);
const CLAIR = {"Illiquidité": "Les peu échangées", "Faible volatilité": "Les calmes", "Volume anormal": "Les volumes inhabituels", "Momentum 21 jours": "Les gagnantes de 21 jours",
  "Retournement 7 jours": "Les perdantes de 7 jours", "Retournement 1 jour": "Les perdantes de la veille"};
regimes();
tuiles();
paris();
auRedimensionnement($("coin"), grandeCrypto);
auRedimensionnement($("momentum"), momentum);
reglettes($("frais"), D.crypto.frais.map(([n, f]) => [CLAIR[n] || n, f, nb(f * 100, f < .1 ? 1 : 0) + " %", "r"]), Math.max(...D.crypto.frais.map(f => f[1])));
reglettes($("portage"), D.crypto.portage.map(([a, x]) => [a, x, pct(x, 1), teinte(x)]), .3);
auRedimensionnement($("patience"), patience);
