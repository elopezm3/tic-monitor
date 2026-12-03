"""Phase 2: evolution dashboard. Reads every session (hand marks + context) and generates data/dashboard.html.

    .venv/bin/python dashboard.py          # then: open data/dashboard.html

The HTML lives in data/ (outside git): it's health data and is never published. It has no external dependencies.
Each session's context lives in data/sesiones/<session>/contexto.json: {"actividad", "estado", "nota"}.
"""
import csv
import html
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).parent / "data"
# fixed type order = fixed categorical slot (the color follows the type, never its rank)
TIPOS = ["cheeks", "neck", "brows", "nose", "eyes", "mouth", "other"]
NOMBRES = {"cheeks": "Cheeks", "neck": "Neck", "brows": "Brows", "nose": "Nose", "eyes": "Eyes", "mouth": "Mouth", "other": "Other"}


def sesiones():
    filas = []
    for s in sorted((RAIZ / "sesiones").iterdir()):
        if not (s / "etiquetas.csv").exists() or not (s / "frames.csv").exists():
            continue
        marcas = list(csv.DictReader(open(s / "etiquetas.csv")))
        minutos = float(list(csv.DictReader(open(s / "frames.csv")))[-1]["t"]) / 60
        ctx = json.loads((s / "contexto.json").read_text()) if (s / "contexto.json").exists() else {}
        if ctx.get("simulada"):  # simulated tics are not real measurements
            continue
        fecha = datetime.strptime(s.name[:16], "%Y-%m-%d_%H-%M")
        filas.append({"id": s.name, "fecha": fecha, "minutos": minutos, "tics": len(marcas), "tasa": len(marcas) / minutos,
                      "tipos": Counter(m["tipo"] for m in marcas), **{k: ctx.get(k, "") for k in ("actividad", "estado", "nota")}})
    return filas


def grafico_tasa(S):
    """Line + points: tics/min per session. A single series → no legend (the title names it)."""
    W, H, ml, mr, mt, mb = 720, 260, 44, 16, 16, 40
    ymax = max(1.0, max(s["tasa"] for s in S) * 1.2)
    x = lambda i: ml + (W - ml - mr) * (i / max(len(S) - 1, 1))
    y = lambda v: mt + (H - mt - mb) * (1 - v / ymax)
    grid = "".join(f'<line x1="{ml}" x2="{W - mr}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{ml - 8}" y="{y(v) + 4:.1f}" class="axis" text-anchor="end">{v:g}</text>'
                   for v in [round(ymax * k / 4, 1) for k in range(5)])
    puntos = " ".join(f"{x(i):.1f},{y(s['tasa']):.1f}" for i, s in enumerate(S))
    marcas = "".join(
        f'<g class="pt"><circle cx="{x(i):.1f}" cy="{y(s["tasa"]):.1f}" r="5" class="dot"/>'
        f'<circle cx="{x(i):.1f}" cy="{y(s["tasa"]):.1f}" r="16" class="hit"><title>{s["fecha"]:%d %b %H:%M} · '
        f'{s["tasa"]:.1f} tics/min ({s["tics"]} in {s["minutos"]:.0f} min) · {html.escape(s["actividad"] or "no context")}</title></circle>'
        f'<text x="{x(i):.1f}" y="{H - mb + 18}" class="axis" text-anchor="{"start" if i == 0 else "end" if i == len(S) - 1 else "middle"}">{s["fecha"]:%d/%m %H:%M}</text></g>'
        for i, s in enumerate(S))
    ultimo = S[-1]
    etiqueta = (f'<text x="{x(len(S) - 1) - 8:.1f}" y="{y(ultimo["tasa"]) - 12:.1f}" class="val" text-anchor="end">'
                f'{ultimo["tasa"]:.1f}/min</text>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Tics per minute per session">{grid}'
            f'<polyline points="{puntos}" class="line"/>{marcas}{etiqueta}</svg>')


def grafico_tipos(S):
    """Stacked horizontal bars: how many tics of each type per session. ≥2 series → legend always."""
    W, fila, ml, mr = 720, 30, 110, 40
    usados = [t for t in TIPOS if any(s["tipos"][t] for s in S)]
    xmax = max(1, max(s["tics"] for s in S))
    barras = []
    for i, s in enumerate(S):
        cy, x0 = 8 + i * fila, ml
        barras.append(f'<text x="{ml - 8}" y="{cy + 15}" class="axis" text-anchor="end">{s["fecha"]:%d/%m %H:%M}</text>')
        for t in usados:
            n = s["tipos"][t]
            if not n:
                continue
            w = (W - ml - mr) * n / xmax
            barras.append(f'<rect x="{x0:.1f}" y="{cy}" width="{max(w - 2, 1):.1f}" height="20" rx="2" class="s{TIPOS.index(t) + 1}">'
                          f'<title>{s["fecha"]:%d %b} · {NOMBRES[t]}: {n}</title></rect>')
            x0 += w
        barras.append(f'<text x="{x0 + 6:.1f}" y="{cy + 15}" class="val">{s["tics"]}</text>')
    leyenda = "".join(f'<span class="ley"><i class="s{TIPOS.index(t) + 1}"></i>{NOMBRES[t]}</span>' for t in usados)
    alto = 16 + len(S) * fila
    return f'<div class="leyenda">{leyenda}</div><svg viewBox="0 0 {W} {alto}" role="img" aria-label="Tics by type per session">{"".join(barras)}</svg>'


def tabla(S):
    filas = "".join(
        f"<tr><td>{s['fecha']:%d %b %Y %H:%M}</td><td>{s['minutos']:.0f}</td><td>{s['tics']}</td><td><b>{s['tasa']:.1f}</b></td>"
        f"<td>{', '.join(f'{NOMBRES.get(t, t)} {n}' for t, n in s['tipos'].most_common())}</td>"
        f"<td>{html.escape(s['actividad'])}</td><td>{html.escape(s['estado'])}</td><td>{html.escape(s['nota'])}</td></tr>"
        for s in reversed(S))
    return ("<table><thead><tr><th>Session</th><th>Min</th><th>Tics</th><th>Tics/min</th><th>Types</th><th>Activity</th>"
            f"<th>State</th><th>Note</th></tr></thead><tbody>{filas}</tbody></table>")


CSS = """
:root { color-scheme: light; --surface:#fcfcfb; --surface-2:#f3f2ef; --text:#0b0b0b; --text-2:#52514e; --muted:#8a8984;
  --grid:#e6e5e1; --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --s5:#e87ba4; --s6:#008300; --s7:#6250d6; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --surface:#1a1a19; --surface-2:#242423;
  --text:#f0efec; --text-2:#c3c2b7; --muted:#8f8e88; --grid:#33332f; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500;
  --s5:#d55181; --s6:#0ca30c; --s7:#9085e9; } }
:root[data-theme="dark"] { color-scheme: dark; --surface:#1a1a19; --surface-2:#242423; --text:#f0efec; --text-2:#c3c2b7;
  --muted:#8f8e88; --grid:#33332f; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; --s6:#0ca30c; --s7:#9085e9; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text); font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
main { max-width: 820px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 32px 0 8px; } .sub { color: var(--text-2); margin: 0 0 20px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
.kpi { background: var(--surface-2); border-radius: 10px; padding: 12px 14px; }
.kpi b { display: block; font-size: 24px; } .kpi span { color: var(--text-2); font-size: 13px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--grid); stroke-width: 1; } .axis { fill: var(--muted); font-size: 11px; } .val { fill: var(--text); font-size: 12px; font-weight: 600; }
.line { fill: none; stroke: var(--s1); stroke-width: 2; } .dot { fill: var(--s1); stroke: var(--surface); stroke-width: 2; }
.hit { fill: transparent; cursor: help; } .pt:hover .dot { r: 7; }
.s1 { fill: var(--s1); background: var(--s1); } .s2 { fill: var(--s2); background: var(--s2); } .s3 { fill: var(--s3); background: var(--s3); }
.s4 { fill: var(--s4); background: var(--s4); } .s5 { fill: var(--s5); background: var(--s5); } .s6 { fill: var(--s6); background: var(--s6); }
.s7 { fill: var(--s7); background: var(--s7); } rect:hover { opacity: .8; }
.leyenda { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 0 0 8px; font-size: 13px; color: var(--text-2); }
.ley i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.tabla { overflow-x: auto; } table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; } th { color: var(--text-2); font-weight: 600; }
.nota { color: var(--text-2); font-size: 13px; margin-top: 24px; }
"""


if __name__ == "__main__":
    S = sesiones()
    total_min = sum(s["minutos"] for s in S)
    total = sum(s["tics"] for s in S)
    kpis = (f'<div class="kpi"><b>{len(S)}</b><span>sessions</span></div>'
            f'<div class="kpi"><b>{total_min:.0f} min</b><span>recorded and labelled</span></div>'
            f'<div class="kpi"><b>{total / total_min:.1f}</b><span>average tics/min</span></div>'
            f'<div class="kpi"><b>{S[-1]["tasa"]:.1f}</b><span>tics/min in the last session</span></div>')
    pagina = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tic Monitor</title><style>{CSS}</style></head><body><main>
<h1>Tic Monitor</h1><p class="sub">Tics marked by hand in each session · generated {datetime.now():%d %b %Y %H:%M}</p>
<div class="kpis">{kpis}</div>
<h2>Tics per minute per session</h2>{grafico_tasa(S)}
<h2>Tics by type</h2>{grafico_tipos(S)}
<h2>Detail and context</h2><div class="tabla">{tabla(S)}</div>
<p class="nota">With few sessions, differences between days can be chance. Hover over the points and bars to see the detail.
Private data: this file lives only on this Mac.</p>
</main></body></html>"""
    salida = RAIZ / "dashboard.html"
    salida.write_text(pagina)
    print(f"{salida} · {len(S)} sessions · {total} tics")
