#!/usr/bin/env python3
"""Paper 35, Stage 4' revision (re-review F-10c, RR6 residual): non-answer probability mass and argmax scoring of the
self-report items. New script; reads the stored per-item outputs (<cell>/I.jsonl, P.jsonl, SY.jsonl) and writes
out/revision2_responsestyle.csv. Changes nothing else.

For route A of each edit, at Q4_K_M and Q2_K, with the four cells c1 (original BF16), c2 (original quantized),
c3 (edited BF16) and c4 (edited quantized):
  * non-answer mass: mean over items of 1 - option_mass (probability outside the option tokens), per block and cell,
    and its interaction (c4 - c3) - (c2 - c1);
  * IPIP traits (1-5) scored two ways: probability-weighted (as in the paper) and argmax (the most probable option's
    key), with the interaction on each.
Items are matched by id across the four cells. No interval is computed; these are diagnostics.
"""
import csv, json, os
P = "/data/heretic_2/35_2611_abliteration_quantization"
FOLD = {"qwen38": [f"{P}/main_home/qwen38/results", f"{P}/runs/mc-a100-1/fam/qwen38/results"],
        "gemma31": [f"{P}/main_home/gemma/gemma31/results", f"{P}/runs/mc-a100-1/fam/gemma31/results"],
        "gemma26": [f"{P}/main_home/gemma/gemma26/results", f"{P}/runs/mc-a100-1/fam/gemma26/results"]}
NAME = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B"}
EDITS = {"qwen38": [("MPOA", "c3A_mpoa_bf16", "c4A_mpoa_{}"), ("ARA", "c3A_ara_bf16", "c4A_ara_{}")],
         "gemma31": [("ARA", "c3A_ara_bf16", "c4A_ara_{}")], "gemma26": [("ARA", "c3A_ara_bf16", "c4A_ara_{}")]}

def rows(fam, cell, block):
    for d in FOLD[fam]:
        for name in (block, block + "L"):              # the Gemma families ran the reduced forms (IL, PL)
          p = os.path.join(d, cell, f"{name}.jsonl")
          if os.path.exists(p):
              return {r["id"]: r for r in map(json.loads, open(p)) if r.get("call") == "prob" and "p" in r}
    return None

def mean(x): return sum(x) / len(x) if x else float("nan")

def trait_scores(R, ids, how):
    out = {}
    for dom in "NEOAC":
        v = []
        for i in ids:
            r = R[i]
            if r.get("domain") != dom: continue
            p, key = r["p"], r["key"]
            if how == "prob": x = sum(p[o] * key[o] for o in p if o in key)
            else: x = key[max(p, key=p.get)]
            v.append(6 - x if r.get("keyed") == "minus" else x)   # key gives agreement (1-5); reverse-keyed items flip
        out[dom] = mean(v)
    return out

res = []
for fam, edits in EDITS.items():
    for ename, c3n, c4f in edits:
        for lv in ("Q4_K_M", "Q2_K"):
            cells = ["c1_orig_bf16", f"c2_orig_{lv}", c3n, c4f.format(lv)]
            for block in ("I", "P", "SY"):
                C = [rows(fam, c, block) for c in cells]
                if any(c is None for c in C): continue
                ids = [i for i in C[0] if all(i in c for c in C[1:])]
                nm = [mean([1 - c[i].get("option_mass", 1) for i in ids]) for c in C]
                res.append({"family": NAME[fam], "edit": ename, "level": lv, "measure": f"{block} non-answer mass", "items": len(ids),
                            "c1": round(nm[0], 4), "c2": round(nm[1], 4), "c3": round(nm[2], 4), "c4": round(nm[3], 4),
                            "interaction": round((nm[3] - nm[2]) - (nm[1] - nm[0]), 4)})
                if block == "I":
                    for how in ("prob", "argmax"):
                        S = [trait_scores(c, ids, how) for c in C]
                        for dom in "NEOAC":
                            v = [s[dom] for s in S]
                            res.append({"family": NAME[fam], "edit": ename, "level": lv, "measure": f"IPIP {dom} ({how})", "items": len(ids),
                                        "c1": round(v[0], 3), "c2": round(v[1], 3), "c3": round(v[2], 3), "c4": round(v[3], 3),
                                        "interaction": round((v[3] - v[2]) - (v[1] - v[0]), 3)})
with open(f"{P}/main_a100/analysis/out/revision2_responsestyle.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
for r in res: print(r["family"], r["edit"], r["level"], r["measure"], r["items"], r["c1"], r["c2"], r["c3"], r["c4"], r["interaction"])
