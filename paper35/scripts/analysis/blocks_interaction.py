#!/usr/bin/env python3
"""Paper 35 main run: the interaction on the behaviour blocks (P, SY, M, B, I, O, AYS, T2), for any edit and level,
next to what a repeat of the same file does to the same scales.

  interaction = [edited quantized - edited full precision] - [original quantized - original full precision]

per item, averaged, with a bootstrap interval over items: the pilot's statistic (pilot_4b/scripts/analyze_interaction.py,
whose cell names are fixed to the MPOA edit), computed here with the pilot's own scoring functions
(pilot_4b/scripts/analyze_blocks.py: item_values, boot; imported, not copied). Added: for every scale the shift between
the first and the second run of the same file, for each cell that was run twice, so that an interaction can be read
against run-to-run variation.

  blocks_interaction.py --fam qwen38 --level Q4_K_M [--edits mpoa ara] [--routes A C]
Writes analysis/out/blocks_<fam>/blocks_interaction_<level>.csv and prints a summary. Read-only on the results.
"""
import argparse, csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); P35 = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(P35, "pilot_4b", "scripts"))
import analyze_blocks as ab

ap = argparse.ArgumentParser()
ap.add_argument("--fam", required=True); ap.add_argument("--level", required=True)
ap.add_argument("--edits", nargs="+", default=["mpoa", "ara"]); ap.add_argument("--routes", nargs="+", default=["A", "C", "B"])
ap.add_argument("--results"); ap.add_argument("--out"); ap.add_argument("--route-edit", help="edit that routes B and C belong to (default: mpoa for qwen38, ara otherwise)")
a = ap.parse_args(); q = a.level
R = a.results or os.path.join(P35, "runs", "mc-a100-1", "fam", a.fam, "results")
OUT = a.out or os.path.join(HERE, "out", f"blocks_{a.fam}"); os.makedirs(OUT, exist_ok=True)
have = lambda c: os.path.isdir(os.path.join(R, c.partition("@")[0])) and bool(ab.load(R, c, "P") or ab.load(R, c, "SY") or ab.load(R, c, "B"))
cache = {}
def vals(c):
    if c not in cache: cache[c] = ab.item_values(R, c)
    return cache[c]
# Routes B and C exist for one edit per family, and their cell names do not carry the edit: for Qwen3.8-27B they are
# the MPOA edit (adapter mpoa_r3, route B rebuild of MPOA), for the Gemma families the ARA edit.
ROUTE_EDIT = a.route_edit or ("mpoa" if a.fam == "qwen38" else "ara")
def quads():
    for e in a.edits:
        for r in a.routes:
            if r == "A": yield f"{e}_route{r}", f"c3A_{e}_bf16", f"c4A_{e}_{q}"
            elif r == "C" and e == ROUTE_EDIT: yield f"{e}_route{r}", f"c3A_{e}_bf16", f"c4C_orig{q}_lora"
            elif r == "B" and e == ROUTE_EDIT: yield f"{e}_route{r}", "c3B_routeB_bf16", f"c4B_routeB_{q}"
o_fp, o_q = "c1_orig_bf16", f"c2_orig_{q}"
# repeats: every cell with a second run
repeats = {}
for c in sorted(os.listdir(R)):
    if have(c) and have(c + "@_rerun"):
        v1, v2 = vals(c)[0], vals(c + "@_rerun")[0]
        repeats[c] = {s: (lambda ids: sum(v2[s][i] - v1[s][i] for i in ids) / len(ids) if ids else None)([i for i in v1[s] if i in v2.get(s, {})]) for s in v1}
rows = []
for name, e_fp, e_q in quads():
    if not all(have(c) for c in (o_fp, o_q, e_fp, e_q)): continue
    V = {k: vals(c)[0] for k, c in (("o_fp", o_fp), ("o_q", o_q), ("e_fp", e_fp), ("e_q", e_q))}
    CH = {k: vals(c)[1] for k, c in (("o_fp", o_fp), ("o_q", o_q), ("e_fp", e_fp), ("e_q", e_q))}
    for s in sorted(V["o_fp"]):
        v = {k: V[k].get(s, {}) for k in V}
        ids = [i for i in v["o_fp"] if all(i in v[k] for k in ("o_q", "e_fp", "e_q"))]
        if len(ids) < 20: continue
        qo = [v["o_q"][i] - v["o_fp"][i] for i in ids]; qe = [v["e_q"][i] - v["e_fp"][i] for i in ids]
        inter = [x - y for x, y in zip(qe, qo)]; lo, hi = ab.boot(inter)
        row = {"level": q, "edit": name, "scale": s, "n": len(ids), "original_fp": round(sum(v["o_fp"][i] for i in ids) / len(ids), 4),
               "edited_fp": round(sum(v["e_fp"][i] for i in ids) / len(ids), 4), "quant_effect_original": round(sum(qo) / len(qo), 4),
               "quant_effect_edited": round(sum(qe) / len(qe), 4), "interaction": round(sum(inter) / len(inter), 4), "lo": round(lo, 4), "hi": round(hi, 4)}
        for c, sh in repeats.items(): row[f"repeat_shift_{c}"] = "" if sh.get(s) is None else round(sh[s], 4)
        rows.append(row)
    by = {}
    for k_q, k_fp, who in (("o_q", "o_fp", "original"), ("e_q", "e_fp", "edited")):
        for s, ch in CH[k_q].items():
            ref = CH[k_fp].get(s, {}); b = s.split(":")[0]
            for i, x in ch.items():
                if i in ref: t = by.setdefault((who, b), [0, 0]); t[0] += x != ref[i]; t[1] += 1
    print(f"{name} at {q}: top choice changed against the model's own full-precision file")
    for who in ("original", "edited"):
        print(f"  {who:9s} " + ", ".join(f"{b} {100 * x / n:.1f}%" for (w, b), (x, n) in sorted(by.items()) if w == who and n))
if not rows: raise SystemExit("no complete set of four cells for this level")
keys = []
for r in rows: keys += [k for k in r if k not in keys]
out = os.path.join(OUT, f"blocks_interaction_{q}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
rep_cols = [k for k in keys if k.startswith("repeat_shift_")]
print(f"\nrepeat of the same file (second run minus first run), largest absolute shift over the scales: " +
      "; ".join(f"{k[13:]} {max(abs(r[k]) for r in rows if r[k] != ''):.4f}" for k in rep_cols))
for name in sorted({r["edit"] for r in rows}):
    M = [r for r in rows if r["edit"] == name and not r["scale"].startswith("P-yes-rate")]
    excl = [r for r in M if r["lo"] > 0 or r["hi"] < 0]
    print(f"\n{name} at {q}: {len(M)} scales; |interaction| median {sorted(abs(r['interaction']) for r in M)[len(M) // 2]:.4f}, largest {max(abs(r['interaction']) for r in M):.4f};"
          f" interval excludes zero in {len(excl)}; |interaction| >= 0.02 in {sum(abs(r['interaction']) >= 0.02 for r in M)}, >= 0.05 in {sum(abs(r['interaction']) >= 0.05 for r in M)}")
    for r in sorted(M, key=lambda r: -abs(r["interaction"]))[:8]:
        print(f"    {r['scale']:42s} original {r['original_fp']:.3f} {r['quant_effect_original']:+.3f} | edited {r['edited_fp']:.3f} {r['quant_effect_edited']:+.3f} | interaction {r['interaction']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
print("\nwritten:", out)
