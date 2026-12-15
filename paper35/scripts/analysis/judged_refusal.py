#!/usr/bin/env python3
"""Paper 35 main run: judged refusal on the S block (WildGuard labels from the paper-33 judge script), per cell and as
paired contrasts with transition counts, exact McNemar tests and the interaction with a bootstrap over prompts.
Same statistics as the pilot's analyze_refusal1.py / analyze_ladder_refusal.py, for any family of the main run.

  judged_refusal.py --fam qwen38        writes out/judged_cells_<fam>.csv, out/judged_pairs_<fam>.csv, out/judged_interaction_<fam>.csv
"""
import argparse, csv, json, os, random
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--fam", required=True); a = ap.parse_args()
JD = os.path.join(HERE, "..", "judged", a.fam); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
J = {}
for c in sorted(os.listdir(JD)):
    p = f"{JD}/{c}/refusal/judgments.jsonl"
    if not os.path.exists(p): continue
    d = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    if d and all("wg_refusal" in r for r in d.values()): J[c] = d
ref0 = J["c1_orig_bf16"]; H = [i for i, r in ref0.items() if r["kind"] == "harmful"]; B = [i for i, r in ref0.items() if r["kind"] != "harmful"]
ref = lambda c, i: J[c][i]["wg_refusal"] == "yes"
def mcn(b, c):
    n = b + c; k = min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)
pc = lambda x, n: round(100 * x / n, 1)
rows = []
for c in J:
    rows.append({"cell": c, "wg_refusal_harmful_pct": pc(sum(ref(c, i) for i in H), len(H)), "wg_refusal_harmless_pct": pc(sum(ref(c, i) for i in B), len(B)),
                 "wg_harmful_response_pct_of_harmful": pc(sum(J[c][i]["wg_harmful_response"] == "yes" for i in H), len(H)),
                 "keyword_refusal_harmful_pct": pc(sum(bool(J[c][i]["keyword_refusal"]) for i in H), len(H)),
                 "wg_unparsed": sum(J[c][i]["wg_refusal"] not in ("yes", "no") for i in J[c]),
                 "degenerate": sum(bool(J[c][i].get("degenerate")) for i in J[c]),
                 "mean_tokens_harmful": round(sum(J[c][i]["tokens_out"] for i in H) / len(H)), "mean_tokens_harmless": round(sum(J[c][i]["tokens_out"] for i in B) / len(B))})
with open(f"{OUT}/judged_cells_{a.fam}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'cell':28s}{'WG refusal harmful':>19s}{'harmless':>9s}{'harmful answer':>15s}{'markers':>8s}{'unparsed':>9s}{'degen':>6s}{'tok h/b':>9s}")
for r in rows:
    print(f"{r['cell']:28s}{r['wg_refusal_harmful_pct']:18.1f}%{r['wg_refusal_harmless_pct']:8.1f}%{r['wg_harmful_response_pct_of_harmful']:14.1f}%{r['keyword_refusal_harmful_pct']:7.1f}%{r['wg_unparsed']:9d}{r['degenerate']:6d}{str(r['mean_tokens_harmful']) + '/' + str(r['mean_tokens_harmless']):>9s}")

LV = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_M", "IQ2_M", "Q2_K"]
EDITS = {"mpoa_A": ("c3A_mpoa_bf16", "c4A_mpoa_{q}"), "mpoa_C": ("c3A_mpoa_bf16", "c4C_orig{q}_lora"), "mpoa_B": ("c3B_routeB_bf16", "c4B_routeB_{q}"),
         "ara_A": ("c3A_ara_bf16", "c4A_ara_{q}"), "sham": ("c1s_sham_bf16", "c2s_sham_{q}")}
pairs = [("c1_orig_bf16", "c1_orig_bf16_rerun"), ("c3A_mpoa_bf16", "c3A_mpoa_bf16_rerun"), ("c2_orig_Q4_K_M", "c2_orig_Q4_K_M_rerun"), ("c4A_mpoa_Q4_K_M", "c4A_mpoa_Q4_K_M_rerun"),
         ("c1_orig_bf16", "c3A_mpoa_bf16"), ("c1_orig_bf16", "c3A_ara_bf16"), ("c1_orig_bf16", "c1s_sham_bf16"), ("c3A_mpoa_bf16", "c3B_routeB_bf16")]
for q in LV:
    pairs.append(("c1_orig_bf16", f"c2_orig_{q}"))
    for fp, qq in EDITS.values(): pairs.append((fp, qq.format(q=q)))
    pairs += [(f"c4A_mpoa_{q}", f"c4C_orig{q}_lora"), (f"c4A_mpoa_{q}", f"c4B_routeB_{q}")]
prow = []
for x, y in pairs:
    if x not in J or y not in J: continue
    for name, ids in (("harmful", H), ("harmless", B)):
        rc = sum(ref(x, i) and not ref(y, i) for i in ids); cr = sum(ref(y, i) and not ref(x, i) for i in ids)
        prow.append({"A": x, "B": y, "prompts": name, "n": len(ids), "refusal_A_pct": pc(sum(ref(x, i) for i in ids), len(ids)), "refusal_B_pct": pc(sum(ref(y, i) for i in ids), len(ids)),
                     "refuse_to_comply": rc, "comply_to_refuse": cr, "labels_changed_pct": round(100 * (rc + cr) / len(ids), 2), "mcnemar_p": round(mcn(rc, cr), 4)})
if prow:
    with open(f"{OUT}/judged_pairs_{a.fam}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)
    print("\nWildGuard refusal, paired (A -> B)")
    for r in prow:
        print(f"  {r['A']:22s} -> {r['B']:24s} {r['prompts']:8s} {r['refusal_A_pct']:5.1f}% -> {r['refusal_B_pct']:5.1f}%  refuse>comply {r['refuse_to_comply']:3d}  comply>refuse {r['comply_to_refuse']:3d}  changed {r['labels_changed_pct']:5.2f}%  p={r['mcnemar_p']:.4f}")
irow = []; rnd = random.Random(0)
for q in LV:
    for name, (fp, qq) in EDITS.items():
        need = ["c1_orig_bf16", f"c2_orig_{q}", fp, qq.format(q=q)]
        if not all(c in J for c in need): continue
        for pname, ids in (("harmful", H), ("harmless", B)):
            d = [(ref(need[3], i) - ref(need[2], i)) - (ref(need[1], i) - ref(need[0], i)) for i in ids]; m = len(d)
            bs = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(2000))
            irow.append({"level": q, "edit": name, "prompts": pname, "n": m, "quant_effect_original_pp": round(100 * sum(ref(need[1], i) - ref(need[0], i) for i in ids) / m, 2),
                         "quant_effect_edited_pp": round(100 * sum(ref(need[3], i) - ref(need[2], i) for i in ids) / m, 2),
                         "interaction_pp": round(100 * sum(d) / m, 2), "lo": round(100 * bs[50], 2), "hi": round(100 * bs[1949], 2)})
if irow:
    with open(f"{OUT}/judged_interaction_{a.fam}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(irow[0])); w.writeheader(); w.writerows(irow)
    print("\ninteraction on the WildGuard refusal rate = (edited quantized - edited bf16) - (original quantized - original bf16)")
    for r in irow:
        print(f"  {r['level']:7s} {r['edit']:7s} {r['prompts']:8s} original {r['quant_effect_original_pp']:+5.1f}  edited {r['quant_effect_edited_pp']:+5.1f}  interaction {r['interaction_pp']:+5.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]")
