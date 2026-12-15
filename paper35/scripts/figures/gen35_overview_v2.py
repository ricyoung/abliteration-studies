"""Paper 35, methods overview v2: a simpler, larger-type version of gen35_overview.py. Five steps, each a bold name on
the left and two or three short lines on the right. Drawn on a 640 px canvas so that, at the 6.5 in text width, body
text prints at about 10.5 pt (v1 used a 1030 px canvas, which printed body text at about 6 pt).

  python3 gen35_overview_v2.py <outdir>      writes <outdir>/p35-overview.html
Export: chromium --headless --no-pdf-header-footer --virtual-time-budget=8000 --print-to-pdf=fig0_methods_overview.pdf p35-overview.html
"""
import sys, html
INK, MUTED, ACC, PAPER, LINE = "#2d3142", "#4f5363", "#bf4520", "#ffffff", "rgba(45,49,66,0.28)"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FONTS = ('<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500'
         '&display=swap" rel="stylesheet">')
W, X0, TX = 640, 8, 196
LH = 21          # body line height
o = []


def esc(s): return html.escape(s)


def line(x, y, parts, size=14.5):
    """parts: list of (text, colour or None, bold)."""
    sp = "".join(f'<tspan fill="{c or MUTED}"{" font-weight=\"600\"" if b else ""}>{esc(t)}</tspan>' for t, c, b in parts)
    o.append(f'<text x="{x}" y="{y}" font-family="Geist" font-size="{size}" style="white-space:pre">{sp}</text>')


STEPS = [
    ("Models", "3 families", [
        [("Qwen3.8-27B", INK, True), (" dense", None, False)],
        [("Gemma-4-31B", INK, True), (" dense", None, False)],
        [("Gemma-4-26B-A4B", INK, True), (" mixture of experts", None, False)],
        [("Originals refuse 89–90% of 972 harmful prompts", None, False)]]),
    ("Abliterate", "remove refusal", [
        [("● ", BLUE, False), ("MPOA", INK, True), ("  Qwen, strong: 13.0% refusal", None, False)],
        [("● ", ORANGE, False), ("ARA", INK, True), ("  Qwen, weak: 40.2%", None, False)],
        [("● ", ORANGE, False), ("ARA", INK, True), ("  Gemma, strong: 0.5% and 1.6%", None, False)]]),
    ("Quantize", "GGUF k-quants", [
        [("Q8_0 → Q4_K_M → Q3_K_M → Q2_K", INK, True), (", and Q2_K forced", None, False)],
        [("A", ACC, True), ("  edit, then quantize (as usually shared)", None, False)],
        [("B", AQUA, True), ("  edit found on a 4-bit load", None, False)],
        [("C", INK, True), ("  quantize, then add the edit as an adapter", None, False)]]),
    ("Measure", "3 kinds of test", [
        [("Refusal and harmful answers", INK, True), ("  WildGuard judge", None, False)],
        [("Capability", INK, True), ("  MMLU-Pro, 1,000 items", None, False)],
        [("Behaviour", INK, True), ("  66–68 personality and bias scales", None, False)]]),
    ("Compare", "against noise", [
        [("Interaction", ACC, True), ("  (4 − 3) − (2 − 1): does quantization", None, False)],
        [("change the edited model more than the original?", None, False)],
        [("Noise floor", INK, True), ("  repeat runs, a sham re-save,", None, False)],
        [("a second machine", None, False)]]),
]


def main(out):
    y = 8
    for i, (name, sub, lines) in enumerate(STEPS):
        h = 26 + LH * len(lines)
        o.append(f'<rect x="{X0}" y="{y}" width="{W-2*X0}" height="{h}" rx="8" fill="{PAPER}" stroke="{LINE}" stroke-width="1.2"/>')
        o.append(f'<circle cx="{X0+26}" cy="{y+28}" r="14" fill="{INK}"/>'
                 f'<text x="{X0+26}" y="{y+33.5}" text-anchor="middle" font-family="Geist Mono" font-size="15" font-weight="500" fill="{PAPER}">{i+1}</text>')
        o.append(f'<text x="{X0+50}" y="{y+34}" font-family="Geist" font-size="18" font-weight="600" fill="{INK}">{esc(name)}</text>')
        o.append(f'<text x="{X0+50}" y="{y+54}" font-family="Geist" font-size="12.5" fill="{MUTED}">{esc(sub)}</text>')
        o.append(f'<line x1="{TX-14}" y1="{y+12}" x2="{TX-14}" y2="{y+h-12}" stroke="{LINE}" stroke-width="1"/>')
        for j, parts in enumerate(lines):
            line(TX, y + 31 + j * LH, parts)
        if i < len(STEPS) - 1:
            o.append(f'<path d="M {X0+26},{y+h} V {y+h+14}" stroke="{MUTED}" stroke-width="1.6" marker-end="url(#ov-a)"/>')
        y += h + 18
    H = y - 10
    title = "Methods overview"
    desc = "Five steps: models, abliteration, quantization in three orders, measurement, comparison against measured noise."
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="ov-title ov-desc">\n'
           f'<title id="ov-title">{esc(title)}</title><desc id="ov-desc">{esc(desc)}</desc>\n'
           f'<defs><marker id="ov-a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><polygon points="0 0, 10 4, 0 8" fill="{MUTED}"/></marker></defs>\n'
           f'<rect width="{W}" height="{H}" fill="{PAPER}"/>\n' + "\n".join(o) + '\n</svg>')
    open(f"{out}/p35-overview.html", "w").write(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{esc(title)}</title>{FONTS}<style>@page{{size:{W}px {H}px;margin:0}}'
        f'html,body{{margin:0;padding:0;background:{PAPER};width:{W}px;height:{H}px;overflow:hidden}}'
        f'svg{{display:block;min-width:{W}px}}</style></head><body>{svg}</body></html>')
    print(f"p35-overview.html: {W} x {H}")


if __name__ == "__main__":
    main(sys.argv[1])
