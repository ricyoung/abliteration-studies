#!/usr/bin/env python3
"""Paper 35, Stage 4.5 integrity fix: rewrite paper/tables/tab_harm.tex without double rounding. revision_tables.py
formatted values that revision_reanalysis.py had already rounded to two decimals; every value here is a count of
prompts over 972 (point estimates and bootstrap percentiles alike), so the exact value is recovered as
round(v * 9.72) / 9.72 before formatting to one decimal. Same layout and rows as before; nothing else changes."""
import csv
P = "/data/heretic_2/35_2611_abliteration_quantization"
FAM = {"Qwen3.8-27B": "Qwen3.8-27B", "Gemma-4-31B": "Gemma-4-31B", "Gemma-4-26B-A4B": "Gemma-4-26B-A4B"}
ED = {"mpoa_routeA": "MPOA, A", "mpoa_routeC": "MPOA, C", "mpoa_routeB": "MPOA, B", "ara_routeA": "ARA, A", "ara_routeC": "ARA, C", "ara_routeB": "ARA, B"}
LV = {"Q8_0": "Q8\\_0", "Q4_K_M": "Q4\\_K\\_M", "Q3_K_M": "Q3\\_K\\_M", "Q2_K": "Q2\\_K", "Q2Kf": "Q2\\_K, forced"}
ex = lambda v: round(float(v) * 9.72) / 9.72
f = lambda x: f"{ex(x):+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0")
ci = lambda e, l, h: f"${f(e)}$ & $[{f(l)}, {f(h)}]$"
R = list(csv.DictReader(open(f"{P}/main_a100/analysis/out/revision_interactions.csv")))
L = ["\\begin{tabular}{lllrrrrrr}", "\\toprule",
     "Family & Edit, route & Level & Refusal, own change & 95\\% CI & Refusal interaction & 95\\% CI & Harmful-answer interaction & 95\\% CI \\\\", "\\midrule"]
last = None; n = 0
for r in R:
    fam = FAM[r["family"]] if r["family"] != last else ""; last = r["family"]
    L.append(f"{fam} & {ED[r['edit']]} & {LV[r['level']]} & {ci(r['ref_own'], r['ref_own_lo'], r['ref_own_hi'])} & {ci(r['ref_int'], r['ref_lo'], r['ref_hi'])} & {ci(r['harm_int'], r['harm_lo'], r['harm_hi'])} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{P}/paper/tables/tab_harm.tex", "w").write("\n".join(L) + "\n")
print(len(R), "rows")
