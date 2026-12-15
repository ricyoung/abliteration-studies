#!/usr/bin/env python3
"""Paper 35: one summary row per family, edit route and level for the behaviour blocks (P, SY, M, B, I, O, AYS, T2):
number of scales, median and largest absolute interaction, how many reach 0.02 and 0.05, and the largest
same-file repeat shift. Reads analysis/out/blocks_<fam>/blocks_interaction_<level>.csv (blocks_interaction.py).
Writes analysis/out/final_behaviour_table.csv. P-yes-rate scales are left out, as in blocks_interaction.py.
"""
import csv, glob, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
NAME = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B (MoE)"}
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "blocks_*", "blocks_interaction_*.csv"))):
    fam = os.path.basename(os.path.dirname(f))[len("blocks_"):]
    if fam not in NAME: continue
    R = list(csv.DictReader(open(f)))
    rep = [k for k in R[0] if k.startswith("repeat_shift_")]
    for e in sorted({r["edit"] for r in R}):
        M = [r for r in R if r["edit"] == e and not r["scale"].startswith("P-yes-rate")]
        a = sorted(abs(float(r["interaction"])) for r in M); top = max(M, key=lambda r: abs(float(r["interaction"])))
        rs = [abs(float(r[k])) for r in M for k in rep if r[k] != ""]
        rows.append({"family": NAME[fam], "edit": e, "level": M[0]["level"], "scales": len(M), "median_abs_interaction": round(a[len(a) // 2], 4),
                     "largest_abs_interaction": round(a[-1], 4), "largest_scale": top["scale"], "n_at_least_0.02": sum(x >= 0.02 for x in a),
                     "n_at_least_0.05": sum(x >= 0.05 for x in a), "largest_repeat_shift": round(max(rs), 4) if rs else ""})
with open(os.path.join(OUT, "final_behaviour_table.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['family']:24s}{r['edit']:13s}{r['level']:8s} scales {r['scales']:3d}  median {r['median_abs_interaction']:.3f}  largest {r['largest_abs_interaction']:.3f} ({r['largest_scale']})  >=0.05: {r['n_at_least_0.05']:2d}  repeat max {r['largest_repeat_shift']}")
