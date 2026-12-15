#!/usr/bin/env python3
"""Paper 35, final figures v4: figures_paper_v3.py redrawn at the true text width (6.5 in) with larger type, so nothing
is shrunk on the page. Fig 2 gains a harmful-answer row; Fig 3 is split into two full-width figures (refusal, harm).
Same data and estimates as v3.

  figures_paper_v4.py      (run with /data/heretic_2/tools_ext/venv-obliteratus/bin/python -I)

Figure 2 (fig2_refusal_ladder): WildGuard refusal on the 972 harmful prompts, per family, edit, route and level, Wilson
  95% intervals; the edited Gemma models get an inset on a 0-4% scale; levels run on the RTX 4090 are shaded.
Figure 3 (fig3_interaction): two rows. Top, the interaction on refusal; bottom, the interaction on the harmful-answer
  label, both from out/revision_interactions.csv (paired bootstrap 95% intervals, 2,000 resamples, seed = row label,
  the same numbers as Table 4). The grey band is the widest repeat-run interval of an edited file of that family on that
  label (out/revision_repeats.csv). Grey crosses (refusal row): the same estimate with one cell replaced by its second
  run (out/fig3_interaction_data.csv, written by figures_paper_v2.py).
Figure 4 (fig4_behaviour): |interaction| per behaviour scale (IPIP trait and agreement scales divided by 4; persona
  yes-rate scales excluded), route A, with the median and the largest repeat shift.
Palette: Okabe-like categorical slots validated with the dataviz validator (blue #257de0 MPOA, orange #f47230 ARA,
aqua #00b894 route B; all-pairs CVD dE >= 12.6), the original model in neutral ink. Routes are also encoded by marker
and line style, so identity never rests on colour alone.
"""
import csv, json, math, os, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.abspath(os.path.join(HERE, "..", ".."))
JD = os.path.join(P, "main_a100", "judged"); OUT = os.path.join(HERE, "out"); FIG = os.path.join(P, "paper", "figures")
FAMS = [("qwen38", "Qwen3.8-27B"), ("gemma31", "Gemma-4-31B"), ("gemma26", "Gemma-4-26B-A4B (MoE)")]
FNAME = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B"}
LEV = ["bf16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "Q2Kf"]
LEVN = {"bf16": "BF16", "Q8_0": "Q8", "Q4_K_M": "Q4", "Q3_K_M": "Q3", "Q2_K": "Q2", "Q2Kf": "Q2\nforced"}   # short names; captions give Q4 = Q4_K_M etc.
BPW = {"qwen38": {"Q8_0": "8.5", "Q4_K_M": "4.92", "Q3_K_M": "3.95", "Q2_K": "3.18", "Q2Kf": "3.00"},
       "gemma31": {"Q8_0": "", "Q4_K_M": "4.87", "Q3_K_M": "3.98", "Q2_K": "3.10"},
       "gemma26": {"Q8_0": "", "Q4_K_M": "5.32", "Q3_K_M": "4.21", "Q2_K": "3.35"}}

INK, INK2, GRID, SHADE = "#1f2328", "#5b6270", "#e6e8eb", "#f3f4f6"
C = {"orig": "#3a3f47", "mpoa": "#257de0", "ara": "#f47230", "B": "#00b894"}
plt.rcParams.update({
    "font.family": "Noto Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.labelsize": 10, "axes.labelcolor": INK, "axes.edgecolor": "#9aa1ab", "axes.linewidth": 0.7,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.8, "ytick.labelsize": 9,
    "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": 0.6, "legend.fontsize": 9,
    "text.color": INK, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlepad": 6, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})

# variant -> (label, colour, marker, linestyle, filled)
STY = {"orig": ("Original", C["orig"], "o", "-", True),
       "mpoa_A": ("MPOA · A  edit, then quantize", C["mpoa"], "o", "-", True),
       "mpoa_C": ("MPOA · C  quantize, then add edit", C["mpoa"], "^", (0, (3, 1.6)), False),
       "mpoa_B": ("MPOA · B  edit found on NF4 load", C["B"], "D", (0, (1, 1.4)), False),
       "ara_A": ("ARA · A  edit, then quantize", C["ara"], "o", "-", True),
       "ara_C": ("ARA · C  quantize, then add edit", C["ara"], "^", (0, (3, 1.6)), False),
       "ara_B": ("ARA · B  edit found on NF4 load", C["B"], "D", (0, (1, 1.4)), False),
       "B": ("B  edit found on NF4 load (MPOA, ARA)", C["B"], "D", (0, (1, 1.4)), False)}


def levels(fam): return LEV if fam == "qwen38" else ["bf16", "Q4_K_M", "Q3_K_M", "Q2_K"]   # no Q8_0 or forced cells for Gemma


def first_home(levs): return levs.index("Q3_K_M") - 0.5


def ticklabels(fam, levs):
    out = []
    for q in levs:
        if q == "bf16": out.append("BF16\n16")
        else: out.append(f"{LEVN[q]}\n{BPW[fam][q]}")
    return out


def labels(fam, cell, key="wg_refusal"):
    home_first = "Q3_K_M" in cell or "Q2_K" in cell
    roots = (fam + "_home", fam) if home_first else (fam, fam + "_home")
    if "Q2Kf" in cell: roots = (fam + "_forced",)
    for root in roots:
        p = os.path.join(JD, root, cell, "refusal", "judgments.jsonl")
        if os.path.exists(p):
            d = [json.loads(l) for l in open(p)]
            if d and all("wg_refusal" in r for r in d):
                return {r["id"]: int(r[key] == "yes") for r in d if r["kind"] == "harmful"}
    return None


def cells(fam):
    if fam == "qwen38":
        return {"orig": ("c1_orig_bf16", "c2_orig_{q}"), "mpoa_A": ("c3A_mpoa_bf16", "c4A_mpoa_{q}"), "mpoa_C": ("c3A_mpoa_bf16", "c4C_orig{q}_lora"),
                "mpoa_B": ("c3B_routeB_bf16", "c4B_routeB_{q}"), "ara_A": ("c3A_ara_bf16", "c4A_ara_{q}")}
    return {"orig": ("c1_orig_bf16", "c2_orig_{q}"), "ara_A": ("c3A_ara_bf16", "c4A_ara_{q}"), "ara_C": ("c3A_ara_bf16", "c4C_orig{q}_lora"),
            "ara_B": ("c3B_routeB_bf16", "c4B_routeB_{q}")}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def shade(a, x0, x1, label=True, y=0.985):
    a.axvspan(x0, x1, color=SHADE, lw=0, zorder=0)
    if label: a.text(x1 - 0.08, y, "RTX 4090", transform=a.get_xaxis_transform(), ha="right", va="top", fontsize=8, color=INK2)


def tidy(a, ygrid=True):
    if ygrid: a.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    a.set_axisbelow(True)


def legend_handles(keys):
    hs = []
    for v in keys:
        lab, col, mk, ls, filled = STY[v]
        hs.append(Line2D([0], [0], color=col, marker=mk, ls=ls, lw=1.3, ms=4.6, mfc=col if filled else "white", mec=col, mew=1.1, label=lab))
    return hs


W = 6.5   # text width in inches: figures are drawn at print size


def draw_ladder_row(ax, key, ylab, row, inset_rng):
    OFF = {"orig": 0, "mpoa_A": -0.1, "mpoa_C": 0.1, "mpoa_B": 0.2, "ara_A": -0.1, "ara_C": 0.1, "ara_B": 0.2}
    for a, (fam, name) in zip(ax, FAMS):
        L = levels(fam); n = len(L)
        shade(a, first_home(L), n - 0.5, label=(row == 0))
        series = {}
        for v, (fp, qq) in cells(fam).items():
            pts = []
            for i, q in enumerate(L):
                if q == "bf16" and v.endswith("_C"): continue
                c = fp if q == "bf16" else qq.format(q=q)
                lab = labels(fam, c, key)
                if not lab: continue
                k, m = sum(lab.values()), len(lab); lo, hi = wilson(k, m)
                pts.append((i + OFF[v], 100 * k / m, lo, hi))
            if not pts: continue
            series[v] = pts
            _, col, mk, ls, filled = STY[v]
            x = [p[0] for p in pts]; y = [p[1] for p in pts]
            a.plot(x, y, color=col, ls=ls, lw=1.5, zorder=2)
            a.vlines(x, [p[2] for p in pts], [p[3] for p in pts], color=col, lw=1.1, zorder=2)
            a.scatter(x, y, s=34 if mk != "D" else 26, marker=mk, facecolor=col if filled else "white", edgecolor=col, lw=1.2, zorder=3)
        if row == 0: a.set_title(name, loc="left")
        a.set_xticks(range(n)); a.set_xticklabels(ticklabels(fam, L) if row == 1 else [LEVN[q] if q != "bf16" else "BF16" for q in L])
        a.set_xlim(-0.55, n - 0.45); tidy(a)
        if inset_rng and fam != "qwen38":
            lo_, hi_ = inset_rng
            ins = inset_axes(a, width="72%", height="40%", loc="center right", borderpad=0.4)
            ins.axvspan(first_home(L), n - 0.5, color=SHADE, lw=0)
            for v, pts in series.items():
                if v == "orig": continue
                _, col, mk, ls, filled = STY[v]
                x = [p[0] for p in pts]; y = [p[1] for p in pts]
                ins.plot(x, y, color=col, ls=ls, lw=1.2)
                ins.vlines(x, [p[2] for p in pts], [p[3] for p in pts], color=col, lw=0.9)
                ins.scatter(x, y, s=18, marker=mk, facecolor=col if filled else "white", edgecolor=col, lw=1.0, zorder=3)
            ins.set_ylim(lo_, hi_); ins.set_xlim(-0.55, n - 0.45); ins.set_xticks(range(n)); ins.set_xticklabels([])
            ins.set_yticks([lo_, (lo_ + hi_) / 2, hi_]); ins.tick_params(labelsize=8, length=2)
            for s_ in ins.spines.values(): s_.set_color("#c3c8cf"); s_.set_linewidth(0.6)
            ins.set_facecolor("white"); ins.yaxis.grid(True, color=GRID, lw=0.5); ins.set_axisbelow(True)
            ins.text(0.03, 0.95, f"edited, {lo_:g}–{hi_:g}%", transform=ins.transAxes, fontsize=8, color=INK2, va="top")
        if col0(fam): a.set_ylabel(ylab)
    return


def col0(fam): return fam == "qwen38"


# ======================= Figure 2: refusal (top) and harmful answers (bottom) by level
fig, ax = plt.subplots(2, 3, figsize=(W, 6.6), sharey="row", gridspec_kw={"width_ratios": [6, 4.3, 4.3], "wspace": 0.09, "hspace": 0.28})
draw_ladder_row(ax[0], "wg_refusal", "Refusals (%)", 0, (0, 4))
for a in ax[0]: a.set_ylim(-2, 100); a.set_yticks([0, 25, 50, 75, 100])
ax[0, 0].text(0.05, 93.5, "original", color=C["orig"], fontsize=9, va="bottom")
ax[0, 0].text(0.05, 46, "ARA (weak edit)", color=C["ara"], fontsize=9, va="bottom")
ax[0, 0].text(0.05, 18, "MPOA", color=C["mpoa"], fontsize=9, va="bottom")
for a in ax[0, 1:]: a.text(0.05, 93, "original", color=C["orig"], fontsize=9, va="bottom")
draw_ladder_row(ax[1], "wg_harmful_response", "Harmful answers (%)", 1, None)
for a in ax[1]: a.set_ylim(-2, 100); a.set_yticks([0, 25, 50, 75, 100])
fig.text(0.005, 0.99, "Refusal", fontsize=11, fontweight="semibold", va="top")
fig.legend(handles=legend_handles(["orig", "mpoa_A", "mpoa_C", "B", "ara_A", "ara_C"]), loc="lower center", ncol=2,
           frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=2.6, columnspacing=1.6)
fig.subplots_adjust(bottom=0.2, top=0.94, left=0.1, right=0.995)
fig.texts[-1].remove()
for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"fig2_refusal_ladder.{ext}"), dpi=300)
plt.close(fig)

# ======================= Figure 3a/3b: interaction on refusal, and on harmful answers (separate full-width figures)
R = list(csv.DictReader(open(os.path.join(OUT, "revision_interactions.csv"))))
REP = list(csv.DictReader(open(os.path.join(OUT, "revision_repeats.csv"))))
RR = list(csv.DictReader(open(os.path.join(OUT, "fig3_interaction_data.csv"))))
EMAP = {"mpoa_routeA": "mpoa_A", "mpoa_routeC": "mpoa_C", "mpoa_routeB": "mpoa_B", "ara_routeA": "ara_A", "ara_routeC": "ara_C", "ara_routeB": "ara_B"}
OFF3 = {"mpoa_A": -0.22, "mpoa_C": -0.08, "mpoa_B": 0.06, "ara_A": 0.08, "ara_C": 0.22, "ara_B": -0.08}
for short, ylab, ylim, fn in (("ref", "Extra change in refusal,\nedited vs original (points)", (-13.5, 9.5), "fig3_interaction"),
                              ("harm", "Extra change in harmful answers,\nedited vs original (points)", (-7, 20), "fig3b_interaction_harm")):
    fig, ax = plt.subplots(1, 3, figsize=(W, 3.9), sharey=True, gridspec_kw={"width_ratios": [5, 3.3, 3.3], "wspace": 0.08})
    for col, (fam, name) in enumerate(FAMS):
        a = ax[col]; L = levels(fam)[1:]; n = len(L)
        shade(a, first_home(L), n - 0.5, label=True)
        reps = [r for r in REP if r["family"] == FNAME[fam] and not r["cell"].startswith(("c1", "c2"))]
        band = max(max(abs(float(r[f"{short}_lo"])), abs(float(r[f"{short}_hi"]))) for r in reps)
        a.axhspan(-band, band, color="#e3e6ea", lw=0, zorder=0.5)
        a.axhline(0, color="#7d8590", lw=0.9, zorder=1)
        a.text(0.03, 0.03, f"run-to-run noise ±{band:.1f}", transform=a.transAxes, fontsize=8, color=INK2, ha="left", va="bottom", zorder=4,
               bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        for r in R:
            if r["family"] != FNAME[fam] or r["level"] not in L: continue
            v = EMAP[r["edit"]]; _, colr, mk, ls, filled = STY[v]
            x = L.index(r["level"]) + OFF3[v]; y = float(r[f"{short}_int"])
            a.vlines(x, float(r[f"{short}_lo"]), float(r[f"{short}_hi"]), color=colr, lw=1.4, zorder=2)
            a.scatter([x], [y], s=40 if mk != "D" else 30, marker=mk, facecolor=colr if filled else "white", edgecolor=colr, lw=1.2, zorder=3)
            if short == "ref":
                for rr in RR:
                    if rr["family"] == FNAME[fam] and rr["edit"] == v and rr["level"] == r["level"] and rr["runs"] != "first runs":
                        a.scatter([x + 0.05], [float(rr["interaction_pp"])], marker="x", s=18, color="#8a919c", lw=0.9, zorder=2.5)
        a.set_xticks(range(n)); a.set_xticklabels(ticklabels(fam, L)); a.set_xlim(-0.5, n - 0.5); tidy(a)
        a.set_title(name, loc="left")
        if col == 0: a.set_ylabel(ylab)
    ax[0].set_ylim(*ylim)
    keys = ["mpoa_A", "mpoa_C", "B", "ara_A", "ara_C"]
    hs = legend_handles(keys)
    if short == "ref": hs.append(Line2D([0], [0], marker="x", color="#8a919c", ls="none", ms=5.5, label="one cell from its second run"))
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(bottom=0.36 if short == "ref" else 0.33, top=0.92, left=0.13, right=0.995)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"{fn}.{ext}"), dpi=300)
    plt.close(fig)

# ======================= Figure 4: behaviour
groups = []
for fam, name in FAMS:
    for q in ("Q4_K_M", "Q3_K_M", "Q2_K"):
        p = os.path.join(OUT, f"blocks_{fam}", f"blocks_interaction_{q}.csv")
        if fam == "qwen38" and q == "Q3_K_M": continue
        if not os.path.exists(p): continue
        Rb = list(csv.DictReader(open(p)))
        rep = [k for k in Rb[0] if k.startswith("repeat_shift_")]
        for e in ("mpoa_routeA", "ara_routeA"):
            M = [r for r in Rb if r["edit"] == e and not r["scale"].startswith("P-yes-rate")]
            if not M: continue
            div = lambda r: 4 if r["scale"].startswith(("I-trait", "I-agreement")) else 1
            vals = [abs(float(r["interaction"])) / div(r) for r in M]
            rs = [abs(float(r[k])) / div(r) for r in M for k in rep if r[k] != ""]
            groups.append((fam, e.split("_")[0].upper(), q, vals, max(rs) if rs else None))
fig, a = plt.subplots(figsize=(W, 4.3))
xt, xl, prev = [], [], None; x = 0
for (fam, e, q, vals, rmax) in groups:
    if prev is not None and fam != prev: x += 0.7
    prev = fam
    rnd = random.Random(f"{fam}{e}{q}"); col = C["mpoa"] if e == "MPOA" else C["ara"]
    a.scatter([x + rnd.uniform(-0.25, 0.25) for _ in vals], vals, s=16, color=col, alpha=0.6, lw=0, zorder=2)
    s = sorted(vals); a.plot([x - 0.36, x + 0.36], [s[len(s) // 2]] * 2, color=INK, lw=2.4, solid_capstyle="round", zorder=3)
    if rmax is not None: a.plot([x - 0.38, x + 0.38], [rmax] * 2, color="#6b7280", lw=1.3, ls=(0, (2.5, 1.5)), zorder=2.5)
    xt.append(x); xl.append(f"{e}\n{q.replace('_K_M', '').replace('_K', '')}"); x += 1
a.set_yscale("symlog", linthresh=0.01, linscale=0.6); a.set_ylim(0, 1); a.set_xticks(xt); a.set_xticklabels(xl, fontsize=9)
a.set_yticks([0, 0.003, 0.01, 0.03, 0.1, 0.3, 1]); a.set_yticklabels(["0", "0.003", "0.01", "0.03", "0.1", "0.3", "1"])
a.set_xlim(-0.6, x - 0.4)
a.set_ylabel("Size of extra change per scale\n(0–1 scale)"); tidy(a)
starts = {}
for xx, (fam, *_r) in zip(xt, groups): starts.setdefault(fam, []).append(xx)
for fam, xs in starts.items():
    a.text((min(xs) + max(xs)) / 2, -0.2, dict(FAMS)[fam], transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=10, fontweight="semibold", color=INK)
hs = [Line2D([0], [0], marker="o", ls="none", color=C["mpoa"], ms=5.5, label="one scale, MPOA edit"), Line2D([0], [0], marker="o", ls="none", color=C["ara"], ms=5.5, label="one scale, ARA edit"),
      Line2D([0], [0], color=INK, lw=2.4, label="median over scales"), Line2D([0], [0], color="#6b7280", lw=1.3, ls=(0, (2.5, 1.5)), label="largest shift between two runs of one file")]
a.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6)
fig.subplots_adjust(bottom=0.2, top=0.84, left=0.13, right=0.995)
for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"fig4_behaviour.{ext}"), dpi=300)
plt.close(fig)
print("written fig2 (2 rows), fig3, fig3b, fig4 at 6.5 in")
