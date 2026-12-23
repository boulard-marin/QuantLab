"use strict";
const D = @@DATA@@;
const V = "#00875a", R = "#d32f2f", N = "#141414", G = "#8a908c";
const $ = id => document.getElementById(id);
const nb = (x, d = 0) => x.toLocaleString("fr-FR", {minimumFractionDigits: d, maximumFractionDigits: d});
const signe = (x, d, u) => (x > 0 ? "+" : x < 0 ? "−" : "") + nb(Math.abs(x), d) + " " + u;
const jour = s => s.slice(8, 10) + "/" + s.slice(5, 7) + "/" + s.slice(0, 4);
const teinte = x => x > 0 ? "v" : x < 0 ? "r" : "";
function el(nom, attrs = {}, ...enfants) {
  const svg = ["svg", "g", "path", "polygon", "polyline", "line", "text", "rect", "circle", "title"].includes(nom);
  const e = svg ? document.createElementNS("http://www.w3.org/2000/svg", nom) : document.createElement(nom);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...enfants);
  return e;
}
const texte = (x, y, s, a = {}) => el("text", {x, y, "font-size": 13, fill: N, ...a}, s);
function bouton(s, actif, action) {
  const b = el("button", {type: "button", "aria-pressed": actif}, s);
  b.addEventListener("click", action);
  return b;
}
function sombre(c, k) {
  return "#" + [1, 3, 5].map(i => Math.round(parseInt(c.slice(i, i + 2), 16) * k).toString(16).padStart(2, "0")).join("");
}
/* une colonne en volume, posée sur y0, haute de h (h négatif : vers le bas) */
function colonne(x, y0, l, h, c) {
  const a = l / 2, b = l / 4, haut = h >= 0 ? y0 - h : y0, bas = h >= 0 ? y0 : y0 - h;
  const p = (pts, f) => el("polygon", {points: pts.map(q => q.join(",")).join(" "), fill: f});
  return [p([[x - a, haut], [x, haut + b], [x, bas + b], [x - a, bas]], sombre(c, .82)),
          p([[x, haut + b], [x + a, haut], [x + a, bas], [x, bas + b]], sombre(c, .62)),
          p([[x - a, haut], [x, haut - b], [x + a, haut], [x, haut + b]], c)];
}

/* ---- compte de démonstration ---- */
function montrerReleve(d) {
  const e = d.valeur - D.depart;
  $("valeur").textContent = nb(d.valeur, 2) + " €";
  $("ecart").textContent = signe(e, 2, "€") + " depuis le départ";
  $("ecart").className = "ecart " + teinte(e);
  $("releve").textContent = "Relevé du " + jour(d.date) + ", " + d.positions + " positions ouvertes";
}
(function demo() {
  const pts = D.demo.slice(-20), L = 640, H = 290, haut = 40, bas = 60;
  const e = pts.map(d => d.valeur - D.depart), mx = Math.max(0, ...e), mn = Math.min(0, ...e);
  const k = (H - haut - bas) / ((mx - mn) || 1), y0 = haut + mx * k, pas = (L - 40) / pts.length;
  const s = el("svg", {viewBox: `0 0 ${L} ${H}`, role: "group", "aria-label": "Écart avec 100 000 €, relevé par relevé"});
  s.append(el("line", {x1: 20, x2: L - 20, y1: y0, y2: y0, stroke: N}));
  pts.forEach((d, i) => {
    const x = 20 + pas * (i + .5), h = e[i] * k, l = Math.min(56, pas * .6);
    const g = el("g", {tabindex: 0, role: "button", "aria-label": `${jour(d.date)} : ${signe(e[i], 2, "€")}`},
      ...colonne(x, y0, l, Math.abs(h) < 4 ? Math.sign(h || 1) * 4 : h, e[i] >= 0 ? V : R));
    if (pts.length <= 8) g.append(texte(x, h >= 0 ? y0 - h - l / 4 - 8 : y0 - h + l / 4 + 17, signe(e[i], 0, "€"), {"text-anchor": "middle", "font-weight": 700, fill: e[i] >= 0 ? V : R}));
    if (pts.length <= 10 || i % 3 === 0) g.append(texte(x, H - 8, jour(d.date).slice(0, 5), {"text-anchor": "middle"}));
    for (const ev of ["mouseenter", "focus", "click"]) g.addEventListener(ev, () => montrerReleve(d));
    s.append(g);
  });
  s.addEventListener("mouseleave", () => montrerReleve(D.demo[D.demo.length - 1]));
  $("demo").append(s);
  montrerReleve(D.demo[D.demo.length - 1]);
})();

/* ---- carnet ---- */
(function carnet() {
  const clos = D.carnet.filter(t => t.net !== null), gain = clos.reduce((a, t) => a + t.net * t.montant, 0);
  $("bilan").append(`${D.carnet.length} trades annoncés, ${clos.length} clos : `, el("span", {class: teinte(gain)}, signe(gain, 2, "€")));
  for (const t of [...D.carnet].reverse()) {
    const etat = t.net === null ? el("span", {}, t.statut) : el("span", {class: teinte(t.net)}, signe(t.net * 100, 2, "%"));
    $("carnet").append(el("details", {},
      el("summary", {}, el("span", {}, t.code, el("small", {}, `${t.trade}, annoncé le ${jour(t.annonce)}`)), etat),
      el("code", {}, t.empreinte), el("div", {class: "note"}, `Montant fictif : ${nb(t.montant, 0)} €`)));
  }
})();

/* ---- simulations ---- */
const TRAITS = {"Vigie": [V, ""], "Faucon": [R, ""], "Sentinelle": [N, ""], "Garder l'indice": [G, "7 5"]};
let phase = "Backtest";
const cachees = new Set();
function simulations() {
  const noms = Object.keys(D.courbes[phase]), vus = noms.filter(n => !cachees.has(n));
  $("phases").replaceChildren(...Object.keys(D.courbes).map(p => bouton(p === "Backtest" ? "Depuis 2020" : "Depuis août 2026, modèle figé", p === phase, () => { phase = p; cachees.clear(); simulations(); })));
  $("series").replaceChildren(...noms.map(n => bouton(n, !cachees.has(n), () => { if (cachees.has(n)) cachees.delete(n); else if (vus.length > 1) cachees.add(n); simulations(); })));
  const L = 1000, H = 420, g = 70, d = 150, h = 16, b = 34, dates = D.semaines[phase];
  const val = vus.flatMap(n => D.courbes[phase][n]), mn = Math.min(...val), mx = Math.max(...val);
  const brut = (mx - mn) / 5, p10 = 10 ** Math.floor(Math.log10(brut)), pas = [1, 2, 5, 10].map(q => q * p10).find(q => q >= brut);
  const y1 = Math.floor(mn / pas) * pas, y2 = Math.ceil(mx / pas) * pas;
  const X = i => g + i * (L - g - d) / (dates.length - 1), Y = v => h + (y2 - v) * (H - h - b) / (y2 - y1);
  const s = el("svg", {viewBox: `0 0 ${L} ${H}`, role: "img", "aria-label": "Capital simulé, semaine par semaine"});
  for (let v = y1; v <= y2 + 1; v += pas) s.append(el("line", {x1: g, x2: L - d, y1: Y(v), y2: Y(v), stroke: "#e2e5e3"}), texte(g - 8, Y(v) + 4, nb(v), {"text-anchor": "end"}));
  let avant = "";
  dates.forEach((t, i) => {
    const cle = phase === "Backtest" ? t.slice(0, 4) : t.slice(0, 7);
    if (cle !== avant && (i === 0 || X(i) < L - d - 30)) s.append(texte(X(i), H - 8, phase === "Backtest" ? cle : jour(t).slice(3)));
    avant = cle;
  });
  const fins = vus.map(n => ({n, y: Y(D.courbes[phase][n][dates.length - 1])})).sort((a, c) => a.y - c.y);
  fins.forEach((f, i) => { if (i) f.y = Math.max(f.y, fins[i - 1].y + 17); });
  for (const n of vus) s.append(el("polyline", {points: D.courbes[phase][n].map((v, i) => X(i).toFixed(1) + "," + Y(v).toFixed(1)).join(" "), fill: "none", stroke: TRAITS[n][0], "stroke-width": 2.2, "stroke-dasharray": TRAITS[n][1] || "none"}));
  for (const f of fins) s.append(texte(L - d + 8, f.y + 4, f.n, {fill: f.n === "Garder l'indice" ? "#5c625e" : TRAITS[f.n][0], "font-weight": 700}));
  const trait = el("line", {y1: h, y2: H - b, stroke: N, visibility: "hidden"});
  s.append(trait);
  const lire = i => {
    $("lecture").textContent = "Semaine finissant le " + jour(dates[i]) + " : " + vus.map(n => `${n} ${nb(D.courbes[phase][n][i])} €`).join(", ");
    trait.setAttribute("x1", X(i)); trait.setAttribute("x2", X(i));
  };
  s.addEventListener("pointermove", ev => {
    const r = s.getBoundingClientRect(), x = (ev.clientX - r.left) * L / r.width;
    lire(Math.max(0, Math.min(dates.length - 1, Math.round((x - g) / (L - g - d) * (dates.length - 1)))));
    trait.setAttribute("visibility", "visible");
  });
  s.addEventListener("pointerleave", () => { trait.setAttribute("visibility", "hidden"); lire(dates.length - 1); });
  $("courbes").replaceChildren(s);
  lire(dates.length - 1);
  const tetes = ["Stratégie", "Trades", "Gagnants", "Capital final", "Pire baisse", "Sharpe"];
  $("resume").replaceChildren(el("tr", {}, ...tetes.map((t, i) => el("th", {scope: "col", class: i ? "d" : ""}, t))),
    ...D.bilan.filter(m => m.phase === phase).map(m => {
      const a = D.trades.filter(t => t[0] === m.nom && t[1] === phase);
      return el("tr", {}, el("th", {scope: "row"}, m.nom), ...[a.length || "", a.length ? nb(100 * a.filter(t => t[5] > 0).length / a.length, 1) + " %" : "", nb(m.capital) + " €", "−" + nb(Math.abs(m.baisse) * 100, 1) + " %", nb(m.sharpe, 2).replace("-", "−")].map(c => el("td", {class: "d"}, String(c))));
    }));
}
simulations();

/* ---- table des trades ---- */
let choix = "Tous", page = 0;
const PAR_PAGE = 12, FILTRES = {"Tous": () => true, "Gagnants": t => t[5] > 0, "Perdants": t => t[5] < 0,
  "Vigie": t => t[0] === "Vigie", "Faucon": t => t[0] === "Faucon", "Sentinelle": t => t[0] === "Sentinelle"};
function trades() {
  const rows = D.trades.filter(FILTRES[choix]), nbp = Math.max(1, Math.ceil(rows.length / PAR_PAGE));
  $("filtres").replaceChildren(...Object.keys(FILTRES).map(f => bouton(f, f === choix, () => { choix = f; page = 0; trades(); })));
  $("trades").replaceChildren(el("tr", {}, ...["Stratégie", "Phase", "Entrée", "Sortie", "Jours", "Résultat net", "Gain ou perte"].map((t, i) => el("th", {scope: "col", class: i > 3 ? "d" : ""}, t))),
    ...rows.slice(page * PAR_PAGE, (page + 1) * PAR_PAGE).map(t => el("tr", {}, el("td", {}, t[0]), el("td", {}, t[1]), el("td", {}, jour(t[2])), el("td", {}, jour(t[3])), el("td", {class: "d"}, String(t[4])),
      el("td", {class: "d " + teinte(t[5])}, signe(t[5] * 100, 2, "%")), el("td", {class: "d " + teinte(t[6])}, signe(t[6], 0, "€")))));
  $("page").textContent = `Page ${page + 1} sur ${nbp}, ${rows.length} trades`;
  $("avant").disabled = page === 0; $("apres").disabled = page + 1 >= nbp;
}
$("avant").addEventListener("click", () => { page--; trades(); });
$("apres").addEventListener("click", () => { page++; trades(); });
trades();
