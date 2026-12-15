"""Construit reports/QuantLab_trades.xlsx : trades simulés et tableau de bord, en lecture seule.

Usage (depuis la racine du dépôt) :

    python -m research.build_excel

Le classeur ne se modifie pas à la main : il est recalculé depuis les backtests des
chapitres 7 et 9. Les stratégies y portent un nom de code (voir ``STRATEGIES``).
L'onglet « Carnet papier » reprend ``reports/carnet_papier.csv`` : des trades fictifs
d'un projet privé, dont seule l'empreinte est publiée avant l'entrée.
"""

from __future__ import annotations

import base64
import hashlib
import pickle
import re
import secrets
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties
from openpyxl.drawing.text import CharacterProperties
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from research import run_all
from research.chapitres import c7_walkforward, c9_hors_echantillon
from research.lab import backtest, data, style

OUT = data.ROOT / "reports" / "QuantLab_trades.xlsx"
LEDGER = data.ROOT / "reports" / "carnet_papier.csv"
DEMO = data.ROOT / "reports" / "compte_demo.csv"
CAPITAL = 10_000.0
LEDGER_CAPITAL = 40_000.0
COST_BP = c7_walkforward.COST_BP
SPIN = 100_000
HOLD = "Garder l'indice"
#: Nom de code → stratégie du chapitre 7.
STRATEGIES = {"Vigie": "XGBoost V2 (18 indicateurs, tuné)",
              "Faucon": "XGBoost baseline (13 indicateurs)",
              "Sentinelle": "Tendance SMA200"}
NAVY, INK, MUTED, LINE, PAGE, WHITE = "0E2A4A", "191919", "666666", "E7E7E7", "F4F7FB", "FFFFFF"
COLORS = {"Vigie": "257DE0", "Faucon": "F47230", "Sentinelle": "00B894", HOLD: "666666"}
BACKTEST, FROZEN = "Backtest", "Modèle figé"


def simulations() -> dict[str, dict[str, tuple[pd.Series, pd.Series]]]:
    """Par phase et par nom de code : (position 0/1, rendement log net du jour)."""
    ctx = run_all.build_context()
    style.apply()
    with tempfile.TemporaryDirectory() as folder:
        ctx["fig_dir"] = Path(folder)
        c7_walkforward.run(ctx)
    s = ctx["c7_series"]
    out = {BACKTEST: {name: (s["positions"][key], s["strat"][key])
                      for name, key in STRATEGIES.items()}}
    out[BACKTEST][HOLD] = (s["positions"]["Buy & Hold ^NDX"], s["strat"]["Buy & Hold ^NDX"])

    bundle = pickle.loads(c9_hors_echantillon.MODEL.read_bytes())
    frame = c9_hors_echantillon.build_feature_set(ctx["fresh"], is_training=True)
    post = frame.loc[frame.index > pd.Timestamp(data.FREEZE_DATE)]
    prob = bundle["model"].predict_proba(post[bundle["features"]])[:, 1]
    rf = ctx["rf_fresh"].loc[post.index]
    out[FROZEN] = {}
    for name, pos in (("Vigie", pd.Series(prob > c9_hors_echantillon.THRESH, index=post.index)),
                      (HOLD, pd.Series(1.0, index=post.index))):
        pos = pos.astype(float)
        out[FROZEN][name] = (pos, backtest.strategy_log_returns(
            pos, post["Target_Return_1d"], rf, COST_BP))
    out["next_day"] = {"dates": (pd.Series(ctx["fresh"].index[1:], index=ctx["fresh"].index[:-1]),
                                 pd.Series(dtype=float))}
    return out


def trades(name: str, phase: str, pos: pd.Series, log_ret: pd.Series,
           following: pd.Series) -> list[list]:
    """Regroupe les jours investis. La position de t court jusqu'à la clôture suivante."""
    rows, capital, start = [], CAPITAL, None
    held = pos.to_numpy() > 0
    growth = np.exp(log_ret.to_numpy())
    for i, day in enumerate(pos.index):
        if held[i] and start is None:
            start, before = i, capital
        capital *= growth[i]
        last = i + 1 == len(held)
        if start is not None and held[i] and (last or not held[i + 1]):
            # le coût de sortie tombe sur la première journée hors marché
            after = capital * (1 if last else 1 - COST_BP / 1e4)
            rows.append([name, phase, "Nasdaq-100", "Achat", pos.index[start].date(),
                         following[day].date(), i - start + 1, after / before - 1, after - before])
            start = None
    return rows


def put(ws, ref, value, *, size=10, bold=False, color=INK, fill=None, align="left", fmt=None,
        wrap=False, indent=None):
    cell = ws[ref] if isinstance(ref, str) else ws.cell(*ref)
    cell.value = value
    cell.font = Font(name="Arial", size=size, bold=bold, color=color)
    pad = (1 if align == "left" else 0) if indent is None else indent
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=wrap, indent=pad)
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)
    if fmt:
        cell.number_format = fmt
    return cell


def banner(ws, title, subtitle, columns):
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 2
    for row, height in ((1, 34), (2, 22)):
        ws.row_dimensions[row].height = height
        for c in range(1, columns + 1):
            ws.cell(row, c).fill = PatternFill("solid", fgColor=NAVY)
    put(ws, "B1", title, size=18, bold=True, color=WHITE, fill=NAVY, indent=0)
    put(ws, "B2", subtitle, color="CCE3FD", fill=NAVY, indent=0)
    ws.sheet_properties.tabColor = NAVY
    ws.page_setup.orientation, ws.page_setup.paperSize = "landscape", 9
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def outline(color, points):
    return LineProperties(noFill=True) if color is None else LineProperties(
        solidFill=color, w=int(points * 12700))


def finish(chart, title, fmt):
    chart.title, chart.width, chart.height, chart.roundedCorners = title, 14.6, 7.6, False
    chart.title.overlay = False
    chart.title.tx.rich.p[0].r[0].rPr = CharacterProperties(sz=1200, b=True, solidFill=INK)
    chart.graphical_properties = GraphicalProperties()
    chart.graphical_properties.ln = outline(LINE, 0.75)
    if chart.legend is not None:
        chart.legend.position, chart.legend.overlay = "b", False
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.x_axis.tickLblPos = "low"
    chart.y_axis.number_format = fmt
    chart.y_axis.majorGridlines.spPr = GraphicalProperties()
    chart.y_axis.majorGridlines.spPr.ln = outline(LINE, 0.75)
    for axis, color in ((chart.x_axis, "BBBBBB"), (chart.y_axis, None)):
        axis.spPr = GraphicalProperties()
        axis.spPr.ln = outline(color, 0.75)


def build() -> dict[str, object]:
    sims = simulations()
    following = sims.pop("next_day")["dates"][0]
    rows = [r for phase, group in sims.items() for name, (pos, lr) in group.items()
            if name != HOLD for r in trades(name, phase, pos, lr, following)]
    rows.sort(key=lambda r: (r[4], r[0]), reverse=True)

    wb = Workbook()
    ws, dash = wb.active, wb.create_sheet("Dashboard")
    ws.title = "Trades"
    last = 4 + len(rows)

    # --- Trades
    banner(ws, "QuantLab — Trades simulés", "Simulation sur données passées, frais compris. Aucun "
           "ordre réel, aucun argent engagé. Capital de départ : 10 000 €.", 11)
    heads = ["N°", "Stratégie", "Phase", "Marché", "Sens", "Entrée", "Sortie", "Jours",
             "Résultat net", "Gain ou perte (€)"]
    ws.row_dimensions[4].height = 28
    for j, (head, width) in enumerate(zip(heads, (8, 14, 15, 14, 10, 13, 13, 9, 14, 18)), start=2):
        put(ws, (4, j), head, bold=True, color=WHITE, fill=NAVY, align="right" if j > 8 else "left")
        ws.column_dimensions[get_column_letter(j)].width = width
    edge = Border(bottom=Side(style="thin", color=LINE))
    formats = {7: "yyyy-mm-dd", 8: "yyyy-mm-dd", 10: "+0.00%;-0.00%;0.00%", 11: "+#,##0;-#,##0;0"}
    for i, row in enumerate(rows, start=5):
        for j, value in enumerate([len(rows) - i + 5, *row], start=2):
            ink = INK if j < 10 else ("0B5C14" if row[7] > 0 else "9B1C1D")
            put(ws, (i, j), value, color=ink, align="right" if j > 8 else "left",
                fmt=formats.get(j)).border = edge
    ws.freeze_panes, ws.auto_filter.ref = "C5", f"B4:K{last}"
    ws.print_title_rows = "4:4"

    # --- Dashboard
    cached: dict[str, object] = {}
    banner(dash, "QuantLab — Dashboard", "Trois stratégies simulées sur le Nasdaq-100, comparées à "
           "un achat conservé sans rien faire.", 14)
    dash.column_dimensions["N"].width = 2
    for c in range(2, 14):
        dash.column_dimensions[get_column_letter(c)].width = 12.5
    dash.row_dimensions[3].height, dash.row_dimensions[4].height = 8, 32
    dash.merge_cells("B4:M4")
    put(dash, "B4", "Tout est simulé : aucun trade réel. Aucune stratégie n'a prouvé qu'elle bat "
        "l'indice.", size=12, bold=True, color="7A5200", fill="FDF0CF", align="center")
    dash.row_dimensions[5].height = 8
    table = [("Stratégie", 2), ("Phase", 2), ("Trades", 1), ("Gagnants", 1), ("Résultat moyen", 2),
             ("Capital final (€)", 2), ("Pire baisse", 1), ("Sharpe", 1)]
    lines = [(BACKTEST, n) for n in (*STRATEGIES, HOLD)] + [(FROZEN, n) for n in ("Vigie", HOLD)]
    ctx_rf = run_all.build_context()
    for r, line in enumerate([None, *lines], start=6):
        dash.row_dimensions[r].height = 24 if r == 6 else 20
        if line:
            phase, name = line
            pos, lr = sims[phase][name]
            rf = ctx_rf["rf_audit" if phase == BACKTEST else "rf_fresh"].loc[pos.index]
            m = backtest.metrics(lr, rf, pos)
            mine = [x[7] for x in rows if x[0] == name and x[1] == phase]
            span = f"'Trades'!$C$5:$C${last},B{r},'Trades'!$D$5:$D${last},D{r}"
            result = f"'Trades'!$J$5:$J${last}"
            if name == HOLD:
                values = [name, phase, "—", "—", "—"]
            else:
                values = [name, phase, f"=COUNTIFS({span})",
                          f'=COUNTIFS({span},{result},">0")/F{r}', f"=AVERAGEIFS({result},{span})"]
                cached |= {f"F{r}": len(mine), f"G{r}": sum(x > 0 for x in mine) / len(mine),
                           f"H{r}": sum(mine) / len(mine)}
            values += [CAPITAL * (1 + m["total_return"]), m["max_dd"], m["sharpe"]]
        fmts = [None, None, "#,##0", "0.0%", "+0.00%;-0.00%", "#,##0", "0.0%", "0.00"]
        col = 2
        for j, (head, width) in enumerate(table):
            if width > 1:
                dash.merge_cells(start_row=r, start_column=col, end_row=r, end_column=col + width - 1)
            right = "right" if j > 1 else "left"
            if line is None:
                put(dash, (r, col), head, bold=True, color=WHITE, fill=NAVY, align=right)
                for c in range(col, col + width):
                    dash.cell(r, c).fill = PatternFill("solid", fgColor=NAVY)
            else:
                put(dash, (r, col), values[j], bold=j == 0, align=right, fmt=fmts[j],
                    color=MUTED if name == HOLD else INK)
                for c in range(col, col + width):
                    dash.cell(r, c).border = edge
            col += width
    spans = {p: [sims[p][HOLD][0].index[0], following[sims[p][HOLD][0].index[-1]]] for p in sims}
    dash.merge_cells("B13:M13")
    put(dash, "B13", " · ".join(f"{p} : du {a:%d/%m/%Y} au {b:%d/%m/%Y}" for p, (a, b) in spans.items())
        + " (données jamais vues par le modèle).", size=9, color=MUTED)

    # données des graphiques, à droite de la zone imprimée
    def column(c, head, items, fmt=None):
        put(dash, (4, c), head, bold=True, color=MUTED, wrap=True)
        dash.column_dimensions[get_column_letter(c)].width = 15
        for k, item in enumerate(items, start=5):
            put(dash, (k, c), item, color=MUTED, fmt=fmt)

    put(dash, "P3", "Données des graphiques", bold=True, color=MUTED)

    def curves(phase, rule, first, stamp):
        names = list(sims[phase])
        wealth = pd.DataFrame({n: CAPITAL * np.exp(sims[phase][n][1].cumsum()) for n in names})
        wealth.index = [following[d] for d in wealth.index]
        wealth = wealth.resample(rule).last().dropna()
        column(first, "Date", [d.strftime(stamp) for d in wealth.index])
        for k, n in enumerate(names, start=1):
            column(first + k, n, [float(v) for v in wealth[n]], "#,##0")
        chart = LineChart()
        end = 4 + len(wealth)
        chart.add_data(Reference(dash, min_col=first + 1, max_col=first + len(names), min_row=4,
                                 max_row=end), titles_from_data=True)
        chart.set_categories(Reference(dash, min_col=first, min_row=5, max_row=end))
        for series, n in zip(chart.series, names):
            series.graphicalProperties.line.solidFill = COLORS[n]
            series.graphicalProperties.line.width = 25400
            series.smooth = False
        return chart

    long = curves(BACKTEST, "ME", 16, "%Y")
    finish(long, "10 000 € simulés depuis 2020", "#,##0")
    long.x_axis.tickLblSkip = long.x_axis.tickMarkSkip = 12
    dash.add_chart(long, "B15")
    short = curves(FROZEN, "W-FRI", 22, "%d/%m")
    finish(short, "10 000 € simulés depuis août 2026, modèle figé", "#,##0")
    short.y_axis.scaling.min = 7000
    short.x_axis.tickLblSkip = short.x_axis.tickMarkSkip = 3
    dash.add_chart(short, "H15")

    falls = [(n, -backtest.metrics(lr, ctx_rf["rf_audit"].loc[p.index])["max_dd"])
             for n, (p, lr) in sims[BACKTEST].items()]
    column(26, "Stratégie", [f[0] for f in falls])
    column(27, "Pire baisse", [f[1] for f in falls], "0%")
    bins = [(-9, -.04, "< −4 %"), (-.04, -.02, "−4 à −2 %"), (-.02, 0, "−2 à 0 %"),
            (0, .02, "0 à 2 %"), (.02, .04, "2 à 4 %"), (.04, 9, "> 4 %")]
    column(29, "Résultat d'un trade", [b[2] for b in bins])
    column(30, "Nombre", [sum(lo < x[7] <= hi for x in rows) for lo, hi, _ in bins], "0")
    for c, n, anchor, title, fmt in ((26, 4, "B31", "La pire baisse depuis 2020", "0%"),
                                     (29, 6, "H31", "Les trades, par résultat", "#,##0")):
        bar = BarChart()
        bar.type, bar.legend, bar.gapWidth = "col", None, 60
        bar.add_data(Reference(dash, min_col=c + 1, min_row=4, max_row=4 + n), titles_from_data=True)
        bar.set_categories(Reference(dash, min_col=c, min_row=5, max_row=4 + n))
        bar.series[0].graphicalProperties.solidFill = COLORS["Vigie"]
        bar.dataLabels = DataLabelList(showVal=True, showSerName=False, showCatName=False,
                                       showLegendKey=False)
        bar.dataLabels.numFmt = fmt
        finish(bar, title, fmt)
        dash.add_chart(bar, anchor)
    dash.merge_cells("B47:M47")
    put(dash, "B47", "Fichier en lecture seule, généré par research/build_excel.py. Noms de code "
        "fictifs, résultats calculés. Ceci n'est pas un conseil en investissement.", size=9,
        color=MUTED, align="center")
    dash.print_area, dash.page_setup.fitToHeight = "A1:N47", 1

    paper_ledger(wb.create_sheet("Carnet papier"))
    lock(wb)
    wb.properties.creator = wb.properties.lastModifiedBy = "QuantLab"
    wb.properties.title = "QuantLab — Trades simulés"
    wb.save(OUT)
    return cached


def paper_ledger(ws) -> None:
    """Trades fictifs annoncés à l'avance : empreinte avant l'entrée, résultat à la clôture."""
    ledger = pd.read_csv(LEDGER)
    closed = ledger["resultat_net"].notna()
    gain = float((ledger["montant"] * ledger["resultat_net"])[closed].sum())
    banner(ws, "QuantLab — Carnet papier", "Trades fictifs d'un projet privé, annoncés avant leur "
           "entrée. Aucun ordre réel, aucun argent engagé.", 8)
    for j, width in enumerate((11, 14, 24, 70, 13, 15, 16), start=2):
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.row_dimensions[3].height = 8
    tiles = [("B", "C", f"{len(ledger)}", "Trades annoncés"),
             ("D", "D", f"{int(closed.sum())}", "Trades clos"),
             ("E", "E", f"{LEDGER_CAPITAL + gain:,.0f} €".replace(",", " "),
              "Capital fictif (40 000 € au départ, trades clos seulement)"),
             ("F", "H", f"{gain:+,.0f} €".replace(",", " ") if closed.any() else "—",
              "Gain ou perte")]
    ws.row_dimensions[4].height, ws.row_dimensions[5].height = 40, 22
    for first, end, value, label in tiles:
        for row, text, size, ink in ((4, value, 22, NAVY), (5, label, 10, MUTED)):
            if first != end:
                ws.merge_cells(f"{first}{row}:{end}{row}")
            put(ws, f"{first}{row}", text, size=size, bold=row == 4, color=ink, fill=PAGE,
                align="center")
    heads = ["N°", "Stratégie", "Annoncé le (UTC)", "Empreinte SHA-256 de l'annonce", "Statut",
             "Résultat net", "Montant (€)"]
    ws.row_dimensions[6].height, ws.row_dimensions[7].height = 8, 26
    for j, head in enumerate(heads, start=2):
        put(ws, (7, j), head, bold=True, color=WHITE, fill=NAVY, align="right" if j > 6 else "left")
    edge = Border(bottom=Side(style="thin", color=LINE))
    for i, row in enumerate(ledger.itertuples(), start=8):
        done = pd.notna(row.resultat_net)
        values = [row.trade, row.strategie, row.annonce_utc[:19].replace("T", " "), row.empreinte,
                  row.statut, float(row.resultat_net) if done else "—", float(row.montant)]
        for j, value in enumerate(values, start=2):
            ink = INK if j != 7 or not done else ("0B5C14" if value > 0 else "9B1C1D")
            put(ws, (i, j), value, color=ink, align="right" if j > 6 else "left",
                fmt={7: "+0.00%;-0.00%;0.00%", 8: "#,##0"}.get(j)).border = edge
    notes = ["Pourquoi une empreinte : elle fixe le trade (marché, sens, dates, règle) sans le "
             "révéler. Changer un seul mot de l'annonce changerait l'empreinte.",
             "Ce qui fait foi : la date à laquelle l'empreinte est apparue dans l'historique public "
             "de ce dépôt, pas la date écrite ici.",
             "Dune est le témoin : un indice acheté et gardé. Les autres doivent faire mieux que "
             "lui. Aucune n'est validée à ce jour.",
             "Les résultats sont publiés à la clôture, gagnants comme perdants, frais compris."]
    for i, note in enumerate(notes, start=9 + len(ledger)):
        ws.merge_cells(start_row=i, start_column=2, end_row=i, end_column=8)
        put(ws, (i, 2), note, color=MUTED)
    if DEMO.exists():
        demo_account(ws, 10 + len(ledger) + len(notes))
    ws.page_setup.fitToHeight = 1


def demo_account(ws, top: int) -> None:
    """Le même carnet suivi sur un compte de démonstration : valeur relevée chaque jour."""
    demo = pd.read_csv(DEMO)
    ws.merge_cells(start_row=top, start_column=2, end_row=top, end_column=8)
    put(ws, (top, 2), "Compte de démonstration (argent fictif, ordres saisis à la main)", size=12,
        bold=True, color=NAVY)
    ws.merge_cells(start_row=top + 1, start_column=2, end_row=top + 1, end_column=8)
    put(ws, (top + 1, 2), "Le carnet ci-dessus fait foi. Le compte de démonstration mesure en plus "
        "ce que coûte l'exécution réelle : heure de saisie, écart achat-vente, actions entières.",
        color=MUTED)
    heads = ["Date (UTC)", "Valeur", "Devise", "Latent", "Positions"]
    for j, head in enumerate(heads, start=2):
        put(ws, (top + 2, j), head, bold=True, color=WHITE, fill=NAVY,
            align="left" if j < 4 else "right")
    edge = Border(bottom=Side(style="thin", color=LINE))
    for i, row in enumerate(demo.itertuples(), start=top + 3):
        values = [row.date_utc, float(row.valeur), row.devise, float(row.resultat_latent),
                  int(row.positions_ouvertes)]
        for j, value in enumerate(values, start=2):
            put(ws, (i, j), value, align="left" if j < 4 else "right",
                fmt={3: "#,##0.00", 5: "+#,##0.00;-#,##0.00;0.00"}.get(j)).border = edge


def lock(wb) -> None:
    """Verrouille feuilles et structure avec un mot de passe tiré au hasard, jamais conservé."""
    salt = secrets.token_bytes(16)
    digest = hashlib.sha512(salt + secrets.token_hex(24).encode("utf-16-le")).digest()
    for i in range(SPIN):
        digest = hashlib.sha512(digest + i.to_bytes(4, "little")).digest()
    hashed, salted = base64.b64encode(digest).decode(), base64.b64encode(salt).decode()
    for ws in wb.worksheets:
        guard = ws.protection
        guard.sheet = guard.objects = guard.scenarios = True
        guard.algorithmName, guard.hashValue = "SHA-512", hashed
        guard.saltValue, guard.spinCount = salted, SPIN
        guard.autoFilter = False  # False = autorisé : filtrer reste possible
    wb.security.lockStructure = True
    wb.security.workbookAlgorithmName, wb.security.workbookHashValue = "SHA-512", hashed
    wb.security.workbookSaltValue, wb.security.workbookSpinCount = salted, SPIN


def cache_values(values: dict[str, object]) -> None:
    """Inscrit la valeur des formules du Dashboard, pour les lecteurs qui ne calculent pas."""
    with zipfile.ZipFile(OUT) as source:
        parts = {n: source.read(n) for n in source.namelist()}
    name = "xl/worksheets/sheet2.xml"
    text = parts[name].decode("utf-8")
    for ref, value in values.items():
        text, n = re.subn(rf'(<c r="{ref}"[^>]*><f>[^<]*</f>)<v\s*(?:/>|></v>)',
                          lambda m, v=value: f"{m.group(1)}<v>{v}</v>", text)
        if n != 1:
            raise SystemExit(f"Valeur non inscrite : {ref}")
    parts[name] = text.encode("utf-8")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as target:
        for n, content in parts.items():
            target.writestr(n, content)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cache_values(build())
    digest = data.sha256(OUT)
    (OUT.parent / f"{OUT.name}.sha256").write_text(f"{digest}  {OUT.name}\n", encoding="utf-8",
                                                   newline="\n")
    print(f"{OUT} : sha256 {digest}")


if __name__ == "__main__":
    main()
