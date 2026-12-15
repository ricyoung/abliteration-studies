"""Paper 35, Figure 2 v2 (study design): gen35.py with the EVALUATE and ESTIMATE boxes removed (they are in the
methods overview), a narrower canvas (820 px) and larger type, so text prints at about 9-11 pt. Original docstring:
Figure 1 (study design), sized for print at 6.5 in text width, in the visual language of the Figure-1
schematics of papers 30 and 33 (their gen2.py): white paper, Geist / Geist Mono, one accent, orthogonal connectors
drawn before the boxes, legend strip. Self-contained on purpose (paper folders get renamed).

Content = SCOPE.md decisions of 2026-11-16: four-way test (original / abliterated x full precision / quantized), three
edit-order routes A, B, C, three models, one battery in every cell, effects read against a measured noise floor.

  python3 gen35.py <outdir>      writes <outdir>/p35-fig1.html
Export (as for papers 30 and 33): chromium --headless --no-pdf-header-footer --print-to-pdf=... p35-fig1.html
"""
import sys, html
INK, MUTED, ACC, PAPER, TINT = "#2d3142", "#4f5363", "#bf4520", "#ffffff", "#fafafa"
FONTS = ('<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500'
         '&display=swap" rel="stylesheet">')
TAG, NAME, SUB, LEG = 15, 21, 17, 16
CH_W = 0.64 * TAG   # monospace advance per character
o = []


def arrow(d, dashed=False):
    o.append(f'<path d="{d}" fill="none" stroke="{MUTED}" stroke-width="1.6"' + (' stroke-dasharray="6,5"' if dashed else '')
             + ' marker-end="url(#p35-fig1-a)"/>')


def label(text, cx, cy, fill=TINT, color=MUTED):
    w = CH_W * len(text) + 12
    o.append(f'<rect x="{cx-w/2}" y="{cy-10}" width="{w}" height="20" fill="{fill}"/>'
             f'<text x="{cx}" y="{cy+5}" text-anchor="middle" font-family="Geist Mono" font-size="{TAG}" letter-spacing="0.05em" '
             f'fill="{color}">{html.escape(text)}</text>')
    return w


def route(letters, text, x, cy, anchor="start"):
    """Arrow label for a route: one filled badge per route letter, then the text. x = left edge (start) or right edge (end)."""
    bw, gap = 20, 4
    tw = CH_W * len(text)
    w = len(letters) * (bw + gap) + 4 + tw
    x0 = x if anchor == "start" else x - w
    o.append(f'<rect x="{x0-6}" y="{cy-12}" width="{w+12}" height="24" fill="{TINT}"/>')
    for i, L in enumerate(letters):
        bx = x0 + i * (bw + gap)
        o.append(f'<rect x="{bx}" y="{cy-10}" width="{bw}" height="20" rx="3" fill="{MUTED}"/>'
                 f'<text x="{bx+bw/2}" y="{cy+5}" text-anchor="middle" font-family="Geist Mono" font-size="{TAG}" font-weight="500" '
                 f'fill="{PAPER}">{L}</text>')
    o.append(f'<text x="{x0+len(letters)*(bw+gap)+4}" y="{cy+5}" font-family="Geist Mono" font-size="{TAG}" letter-spacing="0.05em" '
             f'fill="{MUTED}">{html.escape(text)}</text>')
    return w


def node(x, y, w, h, tag, name, subs, kind="normal"):
    focal, dashed = kind == "focal", kind == "dashed"
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{PAPER}"/>')
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{"rgba(191,69,32,0.07)" if focal else PAPER}" '
             f'stroke="{ACC if focal else "rgba(45,49,66,0.40)"}" stroke-width="{2 if focal else 1.4}"'
             + (' stroke-dasharray="6,4"' if dashed else '') + '/>')
    if tag:
        tw = CH_W * len(tag) + 14
        o.append(f'<rect x="{x+10}" y="{y+10}" width="{tw}" height="21" rx="2" '
                 f'fill="{"rgba(191,69,32,0.16)" if focal else "rgba(45,49,66,0.09)"}"/>')
        o.append(f'<text x="{x+10+tw/2}" y="{y+25}" text-anchor="middle" font-family="Geist Mono" font-size="{TAG}" '
                 f'font-weight="500" letter-spacing="0.04em" fill="{ACC if focal else MUTED}">{html.escape(tag)}</text>')
        ny = y + 56
    else:
        ny = y + 28
    o.append(f'<text x="{x+14}" y="{ny}" font-family="Geist" font-size="{NAME}" font-weight="600" fill="{INK}">{html.escape(name)}</text>')
    for i, s in enumerate(subs):
        o.append(f'<text x="{x+14}" y="{ny+25+i*20}" font-family="Geist" font-size="{SUB}" fill="{MUTED}">{html.escape(s)}</text>')


def main(out):
    W, X0, CW, CH = 820, 24, 290, 100
    xL, xR = X0, W - X0 - CW                      # the two columns of the 2 x 2
    gy0, RG = 46, 148
    y1 = gy0 + 18; y2 = y1 + CH + RG              # the two rows
    fb = y2 + CH + 18                              # frame bottom
    # ---- frame and header (behind everything)
    o.append(f'<rect x="{X0-10}" y="{gy0}" width="{W-2*(X0-10)}" height="{fb-gy0}" rx="8" fill="rgba(45,49,66,0.025)" '
             f'stroke="rgba(45,49,66,0.22)" stroke-width="1.2"/>')
    o.append(f'<text x="{X0-10}" y="{gy0-12}" font-family="Geist Mono" font-size="{TAG}" letter-spacing="0.06em" fill="{MUTED}">'
             'FOUR CELLS PER MODEL, FOR EACH OF THE THREE FAMILIES</text>')
    # ---- connectors (before the boxes)
    xA, xB, xC = xL + 40, xL + 200, xR + CW / 2
    ty, th, tw = y1 + CH + 43, 66, 190            # tool node (4-bit copy), on route B
    arrow(f"M {xL+CW},{y1+CH/2} H {xR-3}")                      # 1 -> 2  quantize
    arrow(f"M {xL+CW},{y2+CH/2} H {xR-3}")                      # 3 -> 4  quantize (routes A and B)
    arrow(f"M {xA},{y1+CH} V {y2-3}")                           # A: 1 -> 3
    arrow(f"M {xB},{y1+CH} V {ty-3}", dashed=True)              # B: 1 -> 4-bit copy
    arrow(f"M {xB},{ty+th} V {y2-3}", dashed=True)              # B: copy -> 3
    arrow(f"M {xC},{y1+CH} V {y2-3}")                           # C: 2 -> 4
    mx = (xL + CW + xR) / 2
    label("QUANTIZE", mx, y1 + CH / 2 - 20)
    wq = 2 * 24 + 4 + CH_W * len("QUANTIZE")
    route("AB", "QUANTIZE", mx - wq / 2 - 14, y2 + CH / 2 - 22)
    route("A", "ABLITERATE", xA + 12, y1 + CH + 22)
    route("B", "FIND EDIT", xB + 12, y1 + CH + 22)
    label("APPLY TO FULL", xB + 12 + (CH_W * len("APPLY TO FULL") + 12) / 2, y2 - 22)
    route("C", "ADD ADAPTER", xC - 12, (y1 + CH + y2) / 2, anchor="end")
    # the main estimand, drawn: the difference between the two quantize arrows
    bx = mx + 80
    o.append(f'<path d="M {bx+8},{y1+CH/2+10} H {bx} V {y2+CH/2-10} H {bx+8}" fill="none" stroke="{ACC}" stroke-width="1.6"/>')
    icy = (y1 + CH + y2) / 2
    o.append(f'<text x="{bx-12}" y="{icy-4}" text-anchor="end" font-family="Geist Mono" font-size="{TAG}" letter-spacing="0.05em" '
             f'fill="{ACC}">INTERACTION</text>'
             f'<text x="{bx-12}" y="{icy+17}" text-anchor="end" font-family="Geist" font-size="{SUB}" fill="{MUTED}">(4 − 3) − (2 − 1)</text>')
    # ---- boxes
    node(xL, y1, CW, CH, "CELL 1", "Original", ["bf16, producer weights"])
    node(xR, y1, CW, CH, "CELL 2", "Original, quantized", ["GGUF, Q8_0 to Q2_K"])
    node(xL, y2, CW, CH, "CELL 3", "Abliterated", ["bf16 · 3A all · 3B two models"])
    node(xR, y2, CW, CH, "CELL 4", "Abliterated, quantized", ["4A all · 4C strong · 4B Q4_K_M"], kind="focal")
    node(xB - tw / 2, ty, tw, th, None, "4-bit NF4 load", ["edit found here"], kind="dashed")
    # ---- legend
    ly = fb + 44
    o.append(f'<line x1="24" y1="{ly-22}" x2="{W-24}" y2="{ly-22}" stroke="rgba(45,49,66,0.16)" stroke-width="1"/>')
    x = 28
    for kind, text in (("focal", "what people run: abliterated and quantized"), ("dashed", "measuring tool, not evaluated")):
        if kind == "focal":
            o.append(f'<rect x="{x}" y="{ly-12}" width="24" height="16" rx="3" fill="rgba(191,69,32,0.07)" stroke="{ACC}" stroke-width="1.6"/>')
        else:
            o.append(f'<rect x="{x}" y="{ly-12}" width="24" height="16" rx="3" fill="{PAPER}" stroke="rgba(45,49,66,0.5)" stroke-dasharray="4,3"/>')
        o.append(f'<text x="{x+32}" y="{ly+1}" font-family="Geist" font-size="{LEG}" fill="{MUTED}">{html.escape(text)}</text>')
        x += 32 + 0.5 * LEG * len(text) + 36
    H = ly + 18
    title = "Study design: when to abliterate, before or after quantization"
    desc = ("Each model is tested in four cells, original or abliterated and full precision or quantized, the abliterated "
            "cells reached by three edit orders.")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-labelledby="p35-fig1-title p35-fig1-desc">\n<title id="p35-fig1-title">{html.escape(title)}</title>'
           f'<desc id="p35-fig1-desc">{html.escape(desc)}</desc>\n<defs><marker id="p35-fig1-a" markerWidth="10" markerHeight="8" '
           f'refX="9" refY="4" orient="auto"><polygon points="0 0, 10 4, 0 8" fill="{MUTED}"/></marker></defs>\n'
           f'<rect width="{W}" height="{H}" fill="{PAPER}"/>\n' + "\n".join(o) + '\n</svg>')
    open(f"{out}/p35-fig1.html", "w").write(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)}</title>{FONTS}<style>@page{{size:{W}px {H}px;margin:0}}'
        f'html,body{{margin:0;padding:0;background:{PAPER};width:{W}px;height:{H}px;overflow:hidden}}'
        f'.wrap{{overflow-x:auto}}svg{{display:block;min-width:{W}px}}</style></head><body><div class="wrap">{svg}</div></body></html>')
    print(f"p35-fig1.html: {W} x {H}")


if __name__ == "__main__":
    main(sys.argv[1])
