"use strict";
const D = @@DATA@@;
const V = "#22c37e", R = "#ff5a55", N = "#f3f5f4", G = "#a0aaa4", L0 = "#29302c";
const $ = id => document.getElementById(id);
const nb = (x, d = 0) => x.toLocaleString("fr-FR", {minimumFractionDigits: d, maximumFractionDigits: d});
const signe = (x, d, u) => (x > 0 ? "+" : x < 0 ? "−" : "") + nb(Math.abs(x), d) + " " + u;
const jour = s => s.slice(8, 10) + "/" + s.slice(5, 7) + "/" + s.slice(0, 4);
const teinte = x => x > 0 ? "v" : x < 0 ? "r" : "";
const SVG = new Set(["svg", "g", "path", "polygon", "polyline", "line", "text"]);
function el(nom, attrs = {}, ...enfants) {
  const e = SVG.has(nom) ? document.createElementNS("http://www.w3.org/2000/svg", nom) : document.createElement(nom);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...enfants);
  return e;
}
const texte = (x, y, s, a = {}) => el("text", {x, y, "font-size": 13, fill: G, ...a}, s);
function bouton(s, actif, action) {
  const b = el("button", {type: "button", "aria-pressed": actif}, s);
  b.addEventListener("click", action);
  return b;
}
const sombre = (c, k) => "#" + [1, 3, 5].map(i => Math.round(parseInt(c.slice(i, i + 2), 16) * k).toString(16).padStart(2, "0")).join("");
const face = (pts, f) => el("polygon", {points: pts.map(q => q.map(z => z.toFixed(1)).join(",")).join(" "), fill: f});
/* un bloc en volume : coin arrière (x, y) au sol, côtés u et w, hauteur h */
function bloc(x, y, u, w, h, c) {
  const p = (a, b, z) => [x + a * u[0] + b * w[0], y + a * u[1] + b * w[1] - z];
  return [face([p(0, 1, h), p(1, 1, h), p(1, 1, 0), p(0, 1, 0)], sombre(c, .74)),
          face([p(1, 0, h), p(1, 1, h), p(1, 1, 0), p(1, 0, 0)], sombre(c, .48)),
          face([p(0, 0, h), p(1, 0, h), p(1, 1, h), p(0, 1, h)], c)];
}
function auRedimensionnement(zone, dessiner) {
  let vu = zone.clientWidth;
  dessiner();
  new ResizeObserver(() => { if (Math.abs(zone.clientWidth - vu) > 4) { vu = zone.clientWidth; dessiner(); } }).observe(zone);
}

/* ---- la ville des trades (hauteur : racine carrée du résultat) ---- */
const FILTRES = {"Tous": () => true, "Gagnants": t => t[5] > 0, "Perdants": t => t[5] < 0,
  "Vigie": t => t[0] === "Vigie", "Faucon": t => t[0] === "Faucon", "Sentinelle": t => t[0] === "Sentinelle"};
const TOURS = [...D.trades].sort((a, b) => a[2] < b[2] ? -1 : a[2] > b[2] ? 1 : 0);
let choix = "Tous", page = 0, groupes = [], pousser = true;
function resumer() {
  const t = D.trades.filter(FILTRES[choix]), g = t.filter(q => q[5] > 0).length;
  $("fiche").replaceChildren(`${nb(t.length)} trades, `, el("span", {class: "v"}, `${nb(g)} gagnants`), ", ", el("span", {class: "r"}, `${nb(t.length - g)} perdants`));
}
function montrer(t) {
  $("fiche").replaceChildren(`${t[0]}, du ${jour(t[2])} au ${jour(t[3])} : `, el("span", {class: teinte(t[5])}, `${signe(t[5] * 100, 2, "%")} (${signe(t[6], 0, "€")})`));
}
function ville() {
  const petit = $("ville").clientWidth < 700, rangs = petit ? 24 : 12, cols = Math.ceil(TOURS.length / rangs);
  const pu = [21, petit ? 6 : 3.2], pw = petit ? [-13, 13] : [-15, 13], u = pu.map(q => q * .72), w = pw.map(q => q * .72);
  const mx = Math.max(...TOURS.map(t => Math.abs(t[5]))), HM = 175, gauche = rangs * -pw[0] + 6, haut = HM + 4;
  const s = el("svg", {viewBox: `0 0 ${gauche + cols * pu[0] + 6} ${haut + cols * pu[1] + rangs * pw[1] + 14}`, role: "img", "aria-label": `${TOURS.length} trades simulés, dans l'ordre des dates. Le détail est dans le tableau en bas de page.`});
  groupes = TOURS.map((t, k) => {
    const i = Math.floor(k / rangs), j = k % rangs;
    const g = el("g", {}, ...bloc(gauche + i * pu[0] + j * pw[0], haut + i * pu[1] + j * pw[1], u, w, 3 + Math.sqrt(Math.abs(t[5]) / mx) * (HM - 6), t[5] > 0 ? V : R));
    if (pousser) g.style.animationDelay = i * 6 + "ms"; else g.style.animation = "none";
    const voir = () => { groupes.forEach(q => q.classList.remove("choisi")); g.classList.add("choisi"); montrer(t); };
    g.addEventListener("pointerenter", voir);
    g.addEventListener("click", voir);
    s.append(g);
    return g;
  });
  s.addEventListener("pointerleave", ev => { if (ev.pointerType === "mouse") { groupes.forEach(q => q.classList.remove("choisi")); resumer(); } });
  pousser = false;
  $("ville").replaceChildren(s);
  filtrer();
}
function filtrer() {
  groupes.forEach((g, k) => { g.classList.toggle("eteint", !FILTRES[choix](TOURS[k])); g.classList.remove("choisi"); });
  $("filtres").replaceChildren(...Object.keys(FILTRES).map(f => bouton(f, f === choix, () => {
    choix = f; page = 0; filtrer(); trades();
    [...$("filtres").children].find(b => b.textContent === f).focus();
  })));
  resumer();
}

/* ---- compte de démonstration ---- */
const DERNIER = D.demo[D.demo.length - 1];
function montrerReleve(d) {
  const e = d.valeur - D.depart;
  $("valeur").textContent = nb(d.valeur, 2) + " €";
  $("ecart").textContent = signe(e, 2, "€") + " depuis le départ";
  $("ecart").className = "ecart " + teinte(e);
  $("releve").textContent = `Relevé du ${jour(d.date)}, ${d.positions} positions ouvertes. Touche une colonne pour revoir un autre jour.`;
}
function demo() {
  const L = $("demo").clientWidth, max = Math.max(7, Math.floor(L / 62)), pts = D.demo.slice(-max), H = 250, haut = 44, bas = 52;
  const e = pts.map(d => d.valeur - D.depart), mx = Math.max(0, ...e), mn = Math.min(0, ...e);
  const k = (H - haut - bas) / ((mx - mn) || 1), y0 = haut + mx * k, pas = L / pts.length, l = Math.min(44, pas * .5), serre = pas < 58;
  const s = el("svg", {viewBox: `0 0 ${L} ${H}`, role: "group", "aria-label": "Écart avec 100 000 €, relevé par relevé"});
  s.append(el("line", {x1: 0, x2: L, y1: y0, y2: y0, stroke: "#5b655f"}));
  pts.forEach((d, i) => {
    const x = pas * (i + .5), t = Math.max(4, Math.abs(e[i]) * k), monte = e[i] >= 0, c = monte ? V : R;
    const g = el("g", {tabindex: 0, role: "button", "aria-label": `${jour(d.date)} : ${signe(e[i], 2, "€")}`},
      ...bloc(x - l / 2 + 5, (monte ? y0 : y0 + t) - 6, [l, 0], [-10, 9], t, c),
      texte(x, monte ? y0 - t - 14 : y0 + t + 20, signe(e[i], 0, serre ? "" : "€").trim(), {"text-anchor": "middle", "font-weight": 700, "font-size": serre ? 11 : 13, fill: c}),
      texte(x, H - 4, jour(d.date).slice(0, 5), {"text-anchor": "middle", "font-size": serre ? 11 : 13}));
    for (const ev of ["pointerenter", "focus", "click"]) g.addEventListener(ev, () => montrerReleve(d));
    s.append(g);
  });
  s.addEventListener("pointerleave", ev => { if (ev.pointerType === "mouse") montrerReleve(DERNIER); });
  $("demo").replaceChildren(s);
  montrerReleve(DERNIER);
}

/* ---- carnet ---- */
function carnet() {
  const clos = D.carnet.filter(t => t.net !== null), gain = clos.reduce((a, t) => a + t.net * t.montant, 0);
  $("bilan").append(`${D.carnet.length} trades annoncés, ${clos.length} clos : `, el("span", {class: teinte(gain)}, signe(gain, 2, "€")));
  for (const t of [...D.carnet].reverse()) {
    const etat = t.net === null ? el("span", {}, t.statut) : el("span", {class: teinte(t.net)}, signe(t.net * 100, 2, "%"));
    const marque = t.net !== null ? (t.net > 0 ? "gagne" : "perdu") : t.statut === "en cours" ? "cours" : "";
    $("carnet").append(el("details", {},
      el("summary", {}, el("i", {class: marque}), el("span", {}, t.code, el("small", {}, `${t.trade}, annoncé le ${jour(t.annonce)}, ${nb(t.montant)} € fictifs`)), etat),
      el("code", {}, t.empreinte)));
  }
}

/* ---- simulations ---- */
const TRAITS = {"Vigie": [V, "none"], "Faucon": [R, "none"], "Sentinelle": [N, "none"], "Garder l'indice": [G, "6 5"]};
const PHASES = {"Backtest": "Depuis 2020", "Modèle figé": "Depuis août 2026, modèle figé"};
let phase = "Backtest", vue = "Capital";
const cachees = new Set();
function chute(serie) {
  let m = -Infinity;
  return serie.map(v => { m = Math.max(m, v); return (v / m - 1) * 100; });
}
function simulations() {
  const noms = Object.keys(D.courbes[phase]), vus = noms.filter(n => !cachees.has(n)), dates = D.semaines[phase];
  const S = Object.fromEntries(noms.map(n => [n, vue === "Capital" ? D.courbes[phase][n] : chute(D.courbes[phase][n])]));
  const dit = v => vue === "Capital" ? nb(v) + " €" : (v < 0 ? "−" : "") + nb(Math.abs(v), 1) + " %";
  $("phases").replaceChildren(...Object.keys(D.courbes).map(p => bouton(PHASES[p], p === phase, () => { phase = p; cachees.clear(); simulations(); })));
  $("vues").replaceChildren(...["Capital", "Baisses"].map(v => bouton(v, v === vue, () => { vue = v; simulations(); })));
  $("series").replaceChildren(...noms.map(n => {
    const m = D.bilan.find(q => q.phase === phase && q.nom === n), a = D.trades.filter(t => t[0] === n && t[1] === phase);
    const b = bouton("", !cachees.has(n), () => { if (cachees.has(n)) cachees.delete(n); else if (vus.length > 1) cachees.add(n); simulations(); });
    b.append(el("svg", {viewBox: "0 0 18 10", "aria-hidden": "true"}, el("line", {x1: 0, x2: 18, y1: 5, y2: 5, stroke: TRAITS[n][0], "stroke-width": 4, "stroke-dasharray": n === "Garder l'indice" ? "5 4" : "none"})),
      el("strong", {}, n), el("strong", {}, nb(m.capital) + " €"),
      el("small", {}, (a.length ? `${a.length} trades, ${nb(100 * a.filter(t => t[5] > 0).length / a.length)} % gagnants. ` : "") + `Pire baisse −${nb(Math.abs(m.baisse) * 100, 1)} %, Sharpe ${nb(m.sharpe, 2).replace("-", "−")}`));
    return b;
  }));
  const L = $("courbes").clientWidth, H = L < 600 ? 300 : 430, g = 54, d = 10, h = 14, b = 30;
  const val = vus.flatMap(n => S[n]), mn = Math.min(...val), mx = Math.max(...val);
  const brut = (mx - mn) / 5 || 1, p10 = 10 ** Math.floor(Math.log10(brut)), pas = [1, 2, 5, 10].map(q => q * p10).find(q => q >= brut);
  const y1 = Math.floor(mn / pas) * pas, y2 = Math.ceil(mx / pas) * pas;
  const X = i => g + i * (L - g - d) / (dates.length - 1), Y = v => h + (y2 - v) * (H - h - b) / (y2 - y1);
  const s = el("svg", {viewBox: `0 0 ${L} ${H}`, role: "img", "aria-label": `${vue}, semaine par semaine`});
  for (let v = y1; v <= y2 + pas / 2; v += pas) s.append(el("line", {x1: g, x2: L - d, y1: Y(v), y2: Y(v), stroke: L0}), texte(g - 8, Y(v) + 4, nb(v).replace("-", "−") + (vue === "Capital" ? "" : " %"), {"text-anchor": "end", "font-size": 12}));
  let avant = "", dernierX = -99;
  dates.forEach((t, i) => {
    const cle = phase === "Backtest" ? t.slice(0, 4) : t.slice(0, 7);
    if (cle !== avant && X(i) - dernierX > 58 && X(i) < L - 50) { s.append(texte(X(i), H - 6, phase === "Backtest" ? cle : jour(t).slice(3), {"font-size": 12})); dernierX = X(i); }
    avant = cle;
  });
  if (vus.length === 1) s.append(el("path", {d: `M${X(0)} ${Y(vue === "Capital" ? y1 : 0)} ` + S[vus[0]].map((v, i) => `L${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join(" ") + ` L${X(dates.length - 1)} ${Y(vue === "Capital" ? y1 : 0)}Z`, fill: TRAITS[vus[0]][0], "fill-opacity": .14}));
  for (const n of [...vus].reverse()) s.append(el("polyline", {points: S[n].map((v, i) => X(i).toFixed(1) + "," + Y(v).toFixed(1)).join(" "), fill: "none", stroke: TRAITS[n][0], "stroke-width": n === "Vigie" ? 2.6 : 1.8, "stroke-linejoin": "round", "stroke-dasharray": TRAITS[n][1]}));
  const trait = el("line", {y1: h, y2: H - b, stroke: N, visibility: "hidden"});
  s.append(trait);
  const lire = i => {
    $("lecture").textContent = "Semaine finissant le " + jour(dates[i]) + " : " + vus.map(n => `${n} ${dit(S[n][i])}`).join(", ");
    trait.setAttribute("x1", X(i)); trait.setAttribute("x2", X(i));
  };
  const suivre = ev => {
    const r = s.getBoundingClientRect(), x = (ev.clientX - r.left) * L / r.width;
    lire(Math.max(0, Math.min(dates.length - 1, Math.round((x - g) / (L - g - d) * (dates.length - 1)))));
    trait.setAttribute("visibility", "visible");
  };
  s.addEventListener("pointermove", suivre);
  s.addEventListener("pointerdown", suivre);
  s.addEventListener("pointerleave", ev => { if (ev.pointerType === "mouse") { trait.setAttribute("visibility", "hidden"); lire(dates.length - 1); } });
  $("courbes").replaceChildren(s);
  lire(dates.length - 1);
}

/* ---- tableau des trades ---- */
const PAR_PAGE = 12;
function trades() {
  const rows = D.trades.filter(FILTRES[choix]), nbp = Math.max(1, Math.ceil(rows.length / PAR_PAGE));
  $("trades").replaceChildren(el("tr", {}, ...["Stratégie", "Phase", "Entrée", "Sortie", "Jours", "Résultat net", "Gain ou perte"].map((t, i) => el("th", {scope: "col", class: i > 3 ? "d" : ""}, t))),
    ...rows.slice(page * PAR_PAGE, (page + 1) * PAR_PAGE).map(t => el("tr", {}, el("td", {}, t[0]), el("td", {}, t[1]), el("td", {}, jour(t[2])), el("td", {}, jour(t[3])), el("td", {class: "d"}, String(t[4])),
      el("td", {class: "d " + teinte(t[5])}, signe(t[5] * 100, 2, "%")), el("td", {class: "d " + teinte(t[6])}, signe(t[6], 0, "€")))));
  $("page").textContent = `Page ${page + 1} sur ${nbp}`;
  $("avant").disabled = page === 0; $("apres").disabled = page + 1 >= nbp;
}
$("avant").addEventListener("click", () => { page--; trades(); });
$("apres").addEventListener("click", () => { page++; trades(); });
auRedimensionnement($("ville"), ville);
auRedimensionnement($("demo"), demo);
carnet();
auRedimensionnement($("courbes"), simulations);
trades();
