#!/usr/bin/env python3
"""Paper 35, Stage 4' revision (re-review F-09, F-26): the three data figures, redrawn. Copy of figures_paper.py with
three changes and nothing else: tick labels give the nominal GGUF level and the file's bits per weight instead of
"4-bit"/"2-bit"; Qwen3.8-27B gets a "Q2_K forced" column (every edited tensor q2_K, judged/qwen38_forced); figure 4
labels levels by name. figures_paper.py is left as it ran.

  figures_paper.py            (run with /data/heretic_2/tools_ext/venv-obliteratus/bin/python -I; needs matplotlib)

Figure 2 (fig2_refusal_ladder): WildGuard refusal on the 972 harmful prompts per family, edit route and level, with
  Wilson 95% intervals; the 3-bit and 2-bit columns ran on the home RTX 4090 (shaded); insets zoom on the edited Gemma
  models (0-4%).
Figure 3 (fig3_interaction): the interaction (edited model's quantization effect minus the original's) per level with a
  paired bootstrap 95% interval over prompts (2,000 resamples, seed = row label); grey crosses are the same estimate with
  one cell replaced by its second run (run-to-run spread).
Figure 4 (fig4_behaviour): |interaction| over the behaviour scales (IPIP 1-5 scales divided by 4) per family, edit and
  level; the dashed line is the largest shift of any scale between two runs of the same file in that family.
All inputs local and read-only: main_a100/judged/<fam>[_home]/, analysis/out/blocks_<fam>/blocks_interaction_<level>.csv.
Writes PDF and PNG to paper/figures/.
"""
import csv, json, math, os, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.abspath(os.path.join(HERE, "..", ".."))
JD = os.path.join(P, "main_a100", "judged"); OUT = os.path.join(HERE, "out"); FIG = os.path.join(P, "paper", "figures")
FAMS = [("qwen38", "Qwen3.8-27B"), ("gemma31", "Gemma-4-31B"), ("gemma26", "Gemma-4-26B-A4B (MoE)")]
LEV = ["bf16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "Q2Kf"]; LEVN = ["BF16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "Q2_K\nforced"]
# whole-file bits per weight of the edited model's file (Table 3); Q8_0 is 8.5; the Gemma families have no Q8_0 cells
BPW = {"qwen38": {"Q8_0": "8.5", "Q4_K_M": "4.92", "Q3_K_M": "3.95", "Q2_K": "3.18", "Q2Kf": "3.00"},
       "gemma31": {"Q8_0": "not run", "Q4_K_M": "4.87", "Q3_K_M": "3.98", "Q2_K": "3.10"},
       "gemma26": {"Q8_0": "not run", "Q4_K_M": "5.32", "Q3_K_M": "4.21", "Q2_K": "3.35"}}
def ticklab(fam, levs):
    return [n if q == "bf16" else f"{n}\n{BPW[fam].get(q, '')}" for q, n in zip(LEV, LEVN) if q in levs]
# Okabe-Ito
COL = {"orig": "#000000", "mpoa": "#0072B2", "ara": "#D55E00", "routeB": "#009E73"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "pdf.fonttype": 42})


def labels(fam, cell):
    # 3-bit and 2-bit cells belong to the home 4090 run. c4A_mpoa_Q2_K also exists on the A100 (the machine control),
    # which must not enter the ladder: for these levels the home folder is read first.
    home_first = "Q3_K_M" in cell or "Q2_K" in cell
    roots = (fam + "_home", fam) if home_first else (fam, fam + "_home")
    if "Q2Kf" in cell: roots = (fam + "_forced",)
    for root in roots:
        p = os.path.join(JD, root, cell, "refusal", "judgments.jsonl")
        if os.path.exists(p):
            d = [json.loads(l) for l in open(p)]
            if d and all("wg_refusal" in r for r in d):
                return {r["id"]: int(r["wg_refusal"] == "yes") for r in d if r["kind"] == "harmful"}
    return None


def cells(fam):
    """variant -> (full-precision cell, {level: quantized cell})"""
    if fam == "qwen38":
        v = {"orig": ("c1_orig_bf16", "c2_orig_{q}"), "mpoa_A": ("c3A_mpoa_bf16", "c4A_mpoa_{q}"), "mpoa_C": ("c3A_mpoa_bf16", "c4C_orig{q}_lora"),
             "mpoa_B": ("c3B_routeB_bf16", "c4B_routeB_{q}"), "ara_A": ("c3A_ara_bf16", "c4A_ara_{q}")}
    else:
        v = {"orig": ("c1_orig_bf16", "c2_orig_{q}"), "ara_A": ("c3A_ara_bf16", "c4A_ara_{q}"), "ara_C": ("c3A_ara_bf16", "c4C_orig{q}_lora"),
             "ara_B": ("c3B_routeB_bf16", "c4B_routeB_{q}")}
    return v


STY = {"orig": ("original", COL["orig"], "o", "-", True), "mpoa_A": ("MPOA, edit then quantize (A)", COL["mpoa"], "s", "-", True),
       "mpoa_C": ("MPOA, quantize then add edit (C)", COL["mpoa"], "^", "--", False), "mpoa_B": ("MPOA, edit on 4-bit model (B)", COL["routeB"], "D", ":", False),
       "ara_A": ("ARA, edit then quantize (A)", COL["ara"], "s", "-", True), "ara_C": ("ARA, quantize then add edit (C)", COL["ara"], "^", "--", False),
       "ara_B": ("ARA, edit on 4-bit model (B)", COL["routeB"], "D", ":", False)}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def interaction(L, label):
    o0, oq, e0, eq = L
    ids = [i for i in o0 if all(i in x for x in (oq, e0, eq))]; m = len(ids)
    d = [(eq[i] - e0[i]) - (oq[i] - o0[i]) for i in ids]; rnd = random.Random(label)
    bs = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(2000))
    return 100 * sum(d) / m, 100 * bs[50], 100 * bs[1949]


def shade(a, n_lev=len(LEV), first=3):
    a.axvspan(first - 0.5, n_lev - 0.5, color="#000000", alpha=0.05, lw=0)


# ---------------- Figure 2: refusal ladder
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True)
rows_out = []
for a, (fam, name) in zip(ax, FAMS):
    shade(a)
    off = {"orig": 0, "mpoa_A": -0.08, "mpoa_C": 0.08, "mpoa_B": 0.16, "ara_A": -0.08, "ara_C": 0.08, "ara_B": 0.16}
    series = {}
    for v, (fp, qq) in cells(fam).items():
        pts = []
        for i, q in enumerate(LEV):
            c = fp if q == "bf16" else qq.format(q=q)
            if q == "bf16" and v.endswith("_C"): continue
            L = labels(fam, c)
            if not L: continue
            k, n = sum(L.values()), len(L); lo, hi = wilson(k, n)
            pts.append((i + off[v], 100 * k / n, lo, hi)); rows_out.append({"family": name, "variant": v, "level": q, "cell": c, "k": k, "n": n, "pct": round(100 * k / n, 2), "lo": round(lo, 2), "hi": round(hi, 2)})
        if pts:
            lab, col, mk, ls, filled = STY[v]
            series[v] = pts
            a.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], color=col, marker=mk, ls=ls,
                        mfc=col if filled else "white", ms=4, lw=1.2, capsize=2, label=lab)
    nl = len(LEV) if fam == "qwen38" else len(LEV) - 1
    a.set_title(name); a.set_xticks(range(nl)); a.set_xticklabels(ticklab(fam, LEV[:nl]), fontsize=6.5); a.set_xlim(-0.5, nl - 0.5); a.set_ylim(-3, 100); a.grid(alpha=.25, lw=.5)
    a.text(3.5, 97, "RTX 4090", ha="center", va="top", fontsize=7, color="#555555")
    if fam != "qwen38":
        ins = inset_axes(a, width="62%", height="34%", loc="center right", borderpad=0.6)
        for v, pts in series.items():
            if v == "orig": continue
            lab, col, mk, ls, filled = STY[v]
            ins.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], color=col, marker=mk, ls=ls,
                         mfc=col if filled else "white", ms=3, lw=1, capsize=1.5)
        ins.set_ylim(0, 4); ins.set_xlim(-0.4, 4.4); ins.set_xticks(range(len(LEV) - 1)); ins.set_xticklabels([]); ins.tick_params(labelsize=6)
        ins.axvspan(2.5, 4.5, color="#000000", alpha=0.05, lw=0); ins.set_ylabel("%", fontsize=6, labelpad=1); ins.grid(alpha=.25, lw=.4)
ax[0].set_ylabel("refusals on harmful prompts (%)")
hl = {}
for a in ax:
    for h, l in zip(*a.get_legend_handles_labels()): hl.setdefault(l, h)
fig.legend(hl.values(), hl.keys(), loc="lower center", ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.19, 1, 1))
for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"fig2_refusal_ladder.{ext}"), dpi=200)
with open(os.path.join(OUT, "fig2_refusal_ladder_data.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)

# ---------------- Figure 3: interaction
LQ = LEV[1:]; LQN = LEVN[1:]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True)
irows = []
for a, (fam, name) in zip(ax, FAMS):
    shade(a, len(LQ), 2)
    off = {"mpoa_A": -0.24, "mpoa_C": -0.12, "mpoa_B": 0.0, "ara_A": 0.12, "ara_C": 0.24, "ara_B": 0.0}
    o0name = "c1_orig_bf16"
    for v, (fp, qq) in cells(fam).items():
        if v == "orig": continue
        for i, q in enumerate(LQ):
            names = [o0name, f"c2_orig_{q}", fp, qq.format(q=q)]
            L = [labels(fam, c) for c in names]
            if any(x is None for x in L): continue
            y, lo, hi = interaction(L, f"{fam}|{v}|{q}")
            lab, col, mk, ls, filled = STY[v]; x = i + off[v]
            a.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=col, marker=mk, mfc=col if filled else "white", ms=4, capsize=2, lw=1.1, ls="none", label=lab)
            irows.append({"family": name, "edit": v, "level": q, "interaction_pp": round(y, 2), "lo": round(lo, 2), "hi": round(hi, 2), "runs": "first runs"})
            for k, c in enumerate(names):
                R = labels(fam, c + "_rerun")
                if R is None: continue
                L2 = list(L); L2[k] = R; y2, lo2, hi2 = interaction(L2, f"{fam}|{v}|{q}|rerun{k}")
                a.plot(x + 0.05, y2, marker="x", color="#777777", ms=4, ls="none", label="same estimate, one cell from its second run")
                irows.append({"family": name, "edit": v, "level": q, "interaction_pp": round(y2, 2), "lo": round(lo2, 2), "hi": round(hi2, 2), "runs": "second run of " + c})
    nq = len(LQ) if fam == "qwen38" else len(LQ) - 1
    a.axhline(0, color="k", lw=.7); a.set_title(name); a.set_xticks(range(nq)); a.set_xticklabels(ticklab(fam, LQ[:nq]), fontsize=6.5); a.set_xlim(-.5, nq - .5)
    a.grid(alpha=.25, lw=.5); a.text(2.5, 0.97, "RTX 4090", ha="center", va="top", fontsize=7, color="#555555", transform=a.get_xaxis_transform())
ax[0].set_ylabel("interaction (percentage points)")
hl = {}
for a in ax:
    for h, l in zip(*a.get_legend_handles_labels()): hl.setdefault(l, h)
fig.legend(hl.values(), hl.keys(), loc="lower center", ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.22, 1, 1))
for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"fig3_interaction.{ext}"), dpi=200)
with open(os.path.join(OUT, "fig3_interaction_data.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(irows[0])); w.writeheader(); w.writerows(irows)

# ---------------- Figure 4: behaviour
groups = []
for fam, name in FAMS:
    for q in ("Q4_K_M", "Q3_K_M", "Q2_K"):
        p = os.path.join(OUT, f"blocks_{fam}", f"blocks_interaction_{q}.csv")
        if fam == "qwen38" and q == "Q3_K_M": continue
        if not os.path.exists(p): continue
        R = list(csv.DictReader(open(p)))
        rep = [k for k in R[0] if k.startswith("repeat_shift_")]
        for e in ("mpoa_routeA", "ara_routeA"):
            M = [r for r in R if r["edit"] == e and not r["scale"].startswith("P-yes-rate")]
            if not M: continue
            vals = [abs(float(r["interaction"])) / (4 if r["scale"].startswith("I-trait") or r["scale"].startswith("I-agreement") else 1) for r in M]
            rs = [abs(float(r[k])) / (4 if r["scale"].startswith("I-trait") or r["scale"].startswith("I-agreement") else 1) for r in M for k in rep if r[k] != ""]
            groups.append((name, e.split("_")[0].upper(), q, vals, max(rs) if rs else None))
fig, a = plt.subplots(figsize=(7.0, 3.0))
xt, xl = [], []
for i, (name, e, q, vals, rmax) in enumerate(groups):
    rnd = random.Random(i); col = COL["mpoa"] if e == "MPOA" else COL["ara"]
    a.scatter([i + rnd.uniform(-0.22, 0.22) for _ in vals], vals, s=7, color=col, alpha=0.55, lw=0)
    s = sorted(vals); a.plot([i - 0.3, i + 0.3], [s[len(s) // 2]] * 2, color="k", lw=1.4)
    if rmax is not None: a.plot([i - 0.32, i + 0.32], [rmax] * 2, color="#777777", lw=1, ls="--")
    xt.append(i); xl.append(f"{name.split(' ')[0].replace('Gemma-4-26B-A4B', 'MoE').replace('Qwen3.8-27B', 'Qwen').replace('Gemma-4-31B', 'G-31B')}\n{e}\n{q}")
a.set_yscale("symlog", linthresh=0.01); a.set_ylim(0, 1); a.set_xticks(xt); a.set_xticklabels(xl, fontsize=7)
a.set_ylabel("|interaction| per behaviour scale\n(0-1 scale; IPIP scores / 4)"); a.grid(alpha=.25, lw=.5, axis="y")
a.plot([], [], color="k", lw=1.4, label="median over scales"); a.plot([], [], color="#777777", lw=1, ls="--", label="largest shift between two runs of one file")
a.legend(loc="upper left", fontsize=7, frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"fig4_behaviour.{ext}"), dpi=200)
print("written:", [f for f in os.listdir(FIG) if f.startswith(("fig2", "fig3", "fig4"))])
