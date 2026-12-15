#!/usr/bin/env python3
"""Paper 35, Stage 4.5: tab_editnorms.tex from the exact Qwen3.8-27B edit spectra (out/revision2_editnorms_exact.csv,
full checkpoints) and the adapter-based Gemma spectra (out/revision2_editnorms.csv; the Gemma adapters keep at least
99.70% and 99.87% of each edit's energy). Supersedes the table written by revision2_tables.py."""
import csv, statistics as st
O = "/data/heretic_2/35_2611_abliteration_quantization/main_a100/analysis/out"
rows = []
X = list(csv.DictReader(open(f"{O}/revision2_editnorms_exact.csv")))
for lab, name, strength in (("MPOA (nominal rank 3)", "MPOA, nominal rank 3", "strong"), ("ARA (nominal rank 50)", "ARA, nominal rank 50", "weak")):
    R = [r for r in X if r["edit"] == lab]
    rows.append(("Qwen3.8-27B", f"{name} ({strength})", "checkpoint", R))
A = list(csv.DictReader(open(f"{O}/revision2_editnorms.csv")))
for fam in ("Gemma-4-31B", "Gemma-4-26B-A4B"):
    R = [r for r in A if r["family"] == fam]
    rows.append((fam, "ARA, nominal rank 50 (strong)", "adapter", R))
L = ["\\begin{tabular}{lllrrrr}", "\\toprule",
     "Family & Edit & Source & Tensors & $\\lVert\\Delta W\\rVert / \\lVert W\\rVert$, median [range] & Leading direction, share of energy & Directions for 90\\% \\\\", "\\midrule"]
for fam, ed, src, R in rows:
    rel = [float(r["rel_norm"]) for r in R]; top = [float(r["energy_top1"]) for r in R]; k = [int(r["dirs_90pct"]) for r in R]
    L.append(f"{fam} & {ed} & {src} & {len(R)} & {100*st.median(rel):.1f}\\% [{100*min(rel):.1f}, {100*max(rel):.1f}] & "
             f"{100*st.median(top):.1f}\\% [{100*min(top):.1f}, {100*max(top):.1f}] & {int(st.median(k))} [{min(k)}, {max(k)}] \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open("/data/heretic_2/35_2611_abliteration_quantization/paper/tables/tab_editnorms.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
