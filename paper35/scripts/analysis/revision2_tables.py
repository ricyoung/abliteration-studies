#!/usr/bin/env python3
"""Paper 35, Stage 4' revision: appendix tables tab_yesrate.tex (F-10b) and tab_editnorms.tex (F-06), and the two
forced-Q2_K hashes added to tab_hashes_long.tex (F-19). New script; reads out/revision_yesrate.csv,
out/revision2_editnorms.csv and main_home/forced_q2/gguf/SHA256SUMS."""
import csv, statistics as st
P = "/data/heretic_2/35_2611_abliteration_quantization"; T = f"{P}/paper/tables"; O = f"{P}/main_a100/analysis/out"
FAM = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B"}
ED = {"mpoa_routeA": "MPOA, A", "mpoa_routeB": "MPOA, B", "mpoa_routeC": "MPOA, C", "ara_routeA": "ARA, A", "ara_routeB": "ARA, B", "ara_routeC": "ARA, C"}
LV = {"Q4_K_M": "Q4\\_K\\_M", "Q3_K_M": "Q3\\_K\\_M", "Q2_K": "Q2\\_K"}
g = {}
for r in csv.DictReader(open(f"{O}/revision_yesrate.csv")):
    g.setdefault((r["family"], r["level"], r["edit"]), []).append(r)
order = lambda k: (list(FAM).index(k[0]), list(LV).index(k[1]), list(ED).index(k[2]))
L = ["\\begin{tabular}{lllrrrrr}", "\\toprule",
     "Family & Level & Edit, route & Positive & CI $>0$ & CI $<0$ & Median & Range \\\\", "\\midrule"]
last = None
for k in sorted(g, key=order):
    v = g[k]; x = [float(r["interaction"]) for r in v]
    fam = FAM[k[0]] if k[0] != last else ""; last = k[0]
    L.append(f"{fam} & {LV[k[1]]} & {ED[k[2]]} & {sum(a > 0 for a in x)}/{len(x)} & {sum(float(r['lo']) > 0 for r in v)} & "
             f"{sum(float(r['hi']) < 0 for r in v)} & ${st.median(x):+.3f}$ & $[{min(x):+.3f}, {max(x):+.3f}]$ \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{T}/tab_yesrate.tex", "w").write("\n".join(L) + "\n")

R = list(csv.DictReader(open(f"{O}/revision2_editnorms.csv")))
L = ["\\begin{tabular}{llrrrrr}", "\\toprule",
     "Family & Edit & Tensors & $\\lVert\\Delta W\\rVert / \\lVert W\\rVert$, median [range] & Leading-direction energy, median [range] & Directions for 90\\% & $\\lVert\\Delta W\\rVert$, all tensors \\\\", "\\midrule"]
for fam in dict.fromkeys(r["family"] for r in R):
    S = [r for r in R if r["family"] == fam]
    rel = [float(r["rel_norm"]) for r in S]; top = [float(r["energy_top1"]) for r in S]; k = [int(r["dirs_90pct"]) for r in S]
    tot = sum(float(r["dW_fro"]) ** 2 for r in S) ** 0.5
    L.append(f"{fam} & {S[0]['edit']} & {len(S)} & {100*st.median(rel):.1f}\\% [{100*min(rel):.1f}, {100*max(rel):.1f}] & "
             f"{100*st.median(top):.1f}\\% [{100*min(top):.1f}, {100*max(top):.1f}] & {int(st.median(k))} [{min(k)}, {max(k)}] & {tot:.1f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{T}/tab_editnorms.tex", "w").write("\n".join(L) + "\n")

h = {l.split()[1].rsplit("/", 1)[1]: l.split()[0] for l in open(f"{P}/main_home/forced_q2/gguf/SHA256SUMS") if l.strip()}
p = f"{T}/tab_hashes_long.tex"; s = open(p).read()
anchor = s.split("\n")[[i for i, l in enumerate(s.split("\n")) if "orig-Q2\\_K.gguf" in l and l.startswith("Qwen3.8-27B")][0]]
new = [anchor]
for f in ("mpoa-Q2Kf.gguf", "orig-Q2Kf.gguf"):
    if f.replace("_", "\\_") in s: continue
    x = h[f]
    new.append(f"Qwen3.8-27B & \\texttt{{{f}}} & RTX 4090 host$^{{c}}$ & \\texttt{{\\footnotesize {x[:32]}\\allowbreak {x[32:]}}} \\\\")
s = s.replace(anchor, "\n".join(new), 1)
s = s.replace("it matched the build record.}", "it matched the build record. $^{c}$Forced Q2\\_K (Section~\\ref{sec:res-forced}); hash recorded at build time and not copied into the cells' metadata.}", 1)
open(p, "w").write(s)
print(open(f"{T}/tab_yesrate.tex").read()); print(open(f"{T}/tab_editnorms.tex").read())
