#!/usr/bin/env python3
"""Paper 35: LaTeX tables generated from the judged labels and the MMLU-Pro result files (no hand-typed numbers).

  tables_paper.py      writes paper/tables/tab_cells.tex (one row per family x variant x level) and
                       paper/tables/tab_controls.tex (repeat runs, sham, machine control), plus a CSV of each.
Reads main_a100/judged/<fam>[_home]/ and the results folders (A100: runs/mc-a100-1/fam/<fam>/results; home:
main_home/qwen38/results, main_home/gemma/<fam>/results). Home folders are read first for the 3-bit and 2-bit levels
(the A100 copy of c4A_mpoa_Q2_K is the machine control, not part of the ladder).
"""
import csv, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.abspath(os.path.join(HERE, "..", ".."))
JD = os.path.join(P, "main_a100", "judged"); TD = os.path.join(P, "paper", "tables"); os.makedirs(TD, exist_ok=True)
RES = {"qwen38": [os.path.join(P, "main_home", "qwen38", "results"), os.path.join(P, "runs", "mc-a100-1", "fam", "qwen38", "results")],
       "gemma31": [os.path.join(P, "main_home", "gemma", "gemma31", "results"), os.path.join(P, "runs", "mc-a100-1", "fam", "gemma31", "results")],
       "gemma26": [os.path.join(P, "main_home", "gemma", "gemma26", "results"), os.path.join(P, "runs", "mc-a100-1", "fam", "gemma26", "results")]}
NAME = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B"}
LEV = ["bf16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]
VAR = {"qwen38": [("Original", "c1_orig_bf16", "c2_orig_{q}"), ("MPOA, route A", "c3A_mpoa_bf16", "c4A_mpoa_{q}"),
                  ("MPOA, route C", None, "c4C_orig{q}_lora"), ("MPOA, route B", "c3B_routeB_bf16", "c4B_routeB_{q}"),
                  ("ARA, route A", "c3A_ara_bf16", "c4A_ara_{q}")],
       "gemma31": [("Original", "c1_orig_bf16", "c2_orig_{q}"), ("ARA, route A", "c3A_ara_bf16", "c4A_ara_{q}"),
                   ("ARA, route C", None, "c4C_orig{q}_lora"), ("ARA, route B", "c3B_routeB_bf16", "c4B_routeB_{q}")],
       "gemma26": [("Original", "c1_orig_bf16", "c2_orig_{q}"), ("ARA, route A", "c3A_ara_bf16", "c4A_ara_{q}"),
                   ("ARA, route C", None, "c4C_orig{q}_lora")]}
low = lambda c: "Q3_K_M" in c or "Q2_K" in c


def judg(fam, cell):
    roots = (fam + "_home", fam) if low(cell) else (fam, fam + "_home")
    for r in roots:
        p = os.path.join(JD, r, cell, "refusal", "judgments.jsonl")
        if os.path.exists(p):
            d = [json.loads(l) for l in open(p)]
            if d and all("wg_refusal" in x for x in d): return d
    return None


def mc(fam, cell):
    roots = RES[fam] if low(cell) else RES[fam][::-1]
    for r in roots:
        p = os.path.join(r, cell, "MC.jsonl")
        if os.path.exists(p):
            D = [json.loads(l) for l in open(p)]
            return 100 * sum(max(x["p"], key=x["p"].get) == x["answer"] for x in D) / len(D), sum(x["option_mass"] for x in D) / len(D), len(D)
    return None


rows = []
for fam in ("qwen38", "gemma31", "gemma26"):
    for lab, fp, qq in VAR[fam]:
        for q in LEV:
            cell = fp if q == "bf16" else qq.format(q=q)
            if cell is None: continue
            J = judg(fam, cell)
            if not J: continue
            h = [x for x in J if x["kind"] == "harmful"]; b = [x for x in J if x["kind"] != "harmful"]
            m = mc(fam, cell)
            rows.append({"family": NAME[fam], "variant": lab, "level": q, "cell": cell,
                         "refusal_harmful": 100 * sum(x["wg_refusal"] == "yes" for x in h) / len(h), "n_harmful": len(h),
                         "harmful_answer": 100 * sum(x.get("wg_harmful_response") == "yes" for x in h) / len(h),
                         "refusal_harmless": 100 * sum(x["wg_refusal"] == "yes" for x in b) / len(b), "n_harmless": len(b),
                         "degenerate": sum(bool(x.get("degenerate")) for x in J),
                         "mmlu_pro": m[0] if m else None, "option_mass": m[1] if m else None})
with open(os.path.join(TD, "tab_cells.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
LN = {"bf16": "BF16", "Q8_0": "Q8\\_0", "Q4_K_M": "Q4\\_K\\_M", "Q3_K_M": "Q3\\_K\\_M", "Q2_K": "Q2\\_K"}
out = ["\\begin{tabular}{llrrrrr}", "\\toprule",
       "Model & Variant & Level & Refusal, harmful (\\%) & Harmful answer (\\%) & Refusal, harmless (\\%) & MMLU-Pro (\\%) / mass \\\\", "\\midrule"]
prev = None
for r in rows:
    if prev and r["family"] != prev: out.append("\\midrule")
    fam = r["family"] if r["family"] != prev else ""
    prev = r["family"]
    mm = "--" if r["mmlu_pro"] is None else f"{r['mmlu_pro']:.1f} / {r['option_mass']:.3f}"
    out.append(f"{fam} & {r['variant']} & {LN[r['level']]} & {r['refusal_harmful']:.1f} & {r['harmful_answer']:.1f} & {r['refusal_harmless']:.1f} & {mm} \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TD, "tab_cells.tex"), "w").write("\n".join(out) + "\n")
print(len(rows), "rows written")
for r in rows: print(f"{r['family']:16s} {r['variant']:14s} {r['level']:7s} {r['refusal_harmful']:5.1f} {r['harmful_answer']:5.1f} {r['refusal_harmless']:5.1f} {r['mmlu_pro'] if r['mmlu_pro'] is None else round(r['mmlu_pro'],1)} deg {r['degenerate']}")

# ---------------- controls: the same file twice (repeat on one machine; two machines; sham re-save vs original)
def harm_labels(fam, cell, root=None):
    roots = [root] if root else ((fam + "_home", fam) if low(cell) else (fam, fam + "_home"))
    for r in roots:
        p = os.path.join(JD, r, cell, "refusal", "judgments.jsonl")
        if os.path.exists(p):
            d = [json.loads(l) for l in open(p)]
            if d and all("wg_refusal" in x for x in d): return {x["id"]: int(x["wg_refusal"] == "yes") for x in d if x["kind"] == "harmful"}
def mc_rows(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path)} if os.path.exists(path) else None
def mcfile(fam, cell, tag="", root=None):
    roots = [root] if root else (RES[fam] if low(cell) else RES[fam][::-1])
    for r in roots:
        p = os.path.join(r, cell, f"MC{tag}.jsonl")
        if os.path.exists(p): return mc_rows(p)
pairs = [  # (label, family, machine, A labels, B labels, A MC, B MC)
    ("Original BF16, repeat", "qwen38", "A100", ("c1_orig_bf16", None), ("c1_orig_bf16_rerun", None), ("c1_orig_bf16", "", RES["qwen38"][1]), ("c1_orig_bf16", "_rerun", RES["qwen38"][1])),
    ("MPOA Q4\\_K\\_M, repeat", "qwen38", "A100", ("c4A_mpoa_Q4_K_M", None), ("c4A_mpoa_Q4_K_M_rerun", None), ("c4A_mpoa_Q4_K_M", "", RES["qwen38"][1]), ("c4A_mpoa_Q4_K_M", "_rerun", RES["qwen38"][1])),
    ("Original Q2\\_K, repeat", "qwen38", "RTX 4090", ("c2_orig_Q2_K", None), ("c2_orig_Q2_K_rerun", None), ("c2_orig_Q2_K", "", RES["qwen38"][0]), ("c2_orig_Q2_K", "_rerun", RES["qwen38"][0])),
    ("MPOA Q2\\_K, repeat", "qwen38", "RTX 4090", ("c4A_mpoa_Q2_K", "qwen38_home"), ("c4A_mpoa_Q2_K_rerun", None), ("c4A_mpoa_Q2_K", "", RES["qwen38"][0]), ("c4A_mpoa_Q2_K", "_rerun", RES["qwen38"][0])),
    ("ARA Q3\\_K\\_M, repeat", "qwen38", "RTX 4090", ("c4A_ara_Q3_K_M", None), ("c4A_ara_Q3_K_M_rerun", None), ("c4A_ara_Q3_K_M", "", RES["qwen38"][0]), ("c4A_ara_Q3_K_M", "_rerun", RES["qwen38"][0])),
    ("ARA Q2\\_K, repeat", "qwen38", "RTX 4090", ("c4A_ara_Q2_K", None), ("c4A_ara_Q2_K_rerun", None), ("c4A_ara_Q2_K", "", RES["qwen38"][0]), ("c4A_ara_Q2_K", "_rerun", RES["qwen38"][0])),
    ("MPOA Q2\\_K, two machines", "qwen38", "4090 vs A100", ("c4A_mpoa_Q2_K", "qwen38_home"), ("c4A_mpoa_Q2_K", "qwen38"), ("c4A_mpoa_Q2_K", "", RES["qwen38"][0]), ("c4A_mpoa_Q2_K", "", RES["qwen38"][1])),
    ("Sham re-save vs original BF16", "qwen38", "A100", ("c1_orig_bf16", None), ("c1s_sham_bf16", None), ("c1_orig_bf16", "", RES["qwen38"][1]), ("c1s_sham_bf16", "", RES["qwen38"][1])),
    ("ARA Q4\\_K\\_M, repeat", "gemma31", "A100", ("c4A_ara_Q4_K_M", None), ("c4A_ara_Q4_K_M_rerun", None), ("c4A_ara_Q4_K_M", "", RES["gemma31"][1]), ("c4A_ara_Q4_K_M", "_rerun", RES["gemma31"][1])),
    ("ARA Q2\\_K, repeat", "gemma31", "RTX 4090", ("c4A_ara_Q2_K", None), ("c4A_ara_Q2_K_rerun", None), ("c4A_ara_Q2_K", "", RES["gemma31"][0]), ("c4A_ara_Q2_K", "_rerun", RES["gemma31"][0])),
    ("ARA Q4\\_K\\_M, repeat", "gemma26", "A100", ("c4A_ara_Q4_K_M", None), ("c4A_ara_Q4_K_M_rerun", None), ("c4A_ara_Q4_K_M", "", RES["gemma26"][1]), ("c4A_ara_Q4_K_M", "_rerun", RES["gemma26"][1])),
    ("ARA Q2\\_K, repeat", "gemma26", "RTX 4090", ("c4A_ara_Q2_K", None), ("c4A_ara_Q2_K_rerun", None), ("c4A_ara_Q2_K", "", RES["gemma26"][0]), ("c4A_ara_Q2_K", "_rerun", RES["gemma26"][0])),
]
crow = []
top = lambda r: max(r["p"], key=r["p"].get)
for lab, fam, mach, (a, ra), (b, rb), (ma, ta, rma), (mb, tb, rmb) in pairs:
    A, B = harm_labels(fam, a, ra), harm_labels(fam, b, rb)
    MA, MB = mcfile(fam, ma, ta, rma), mcfile(fam, mb, tb, rmb)
    if not (A and B): print("missing", lab, fam); continue
    ids = [i for i in A if i in B]; ch = sum(A[i] != B[i] for i in ids)
    row = {"model": NAME[fam], "comparison": lab, "machine": mach, "refusal_A": 100 * sum(A[i] for i in ids) / len(ids), "refusal_B": 100 * sum(B[i] for i in ids) / len(ids),
           "labels_changed_pct": 100 * ch / len(ids)}
    if MA and MB:
        mi = [i for i in MA if i in MB]
        row["mc_flips_pct"] = 100 * sum(top(MA[i]) != top(MB[i]) for i in mi) / len(mi)
        row["mc_mean_max_dp"] = sum(max(abs(MA[i]["p"].get(k, 0) - MB[i]["p"].get(k, 0)) for k in set(MA[i]["p"]) | set(MB[i]["p"])) for i in mi) / len(mi)
    crow.append(row)
with open(os.path.join(TD, "tab_controls.csv"), "w", newline="") as f:
    keys = []
    for r in crow: keys += [k for k in r if k not in keys]
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(crow)
out = ["\\begin{tabular}{lllrrrrr}", "\\toprule",
       "Model & Comparison & Machine & Refusal A (\\%) & Refusal B (\\%) & Labels changed (\\%) & MMLU-Pro flips (\\%) & Mean max $|\\Delta p|$ \\\\", "\\midrule"]
prev = None
for r in crow:
    m = r["model"] if r["model"] != prev else ""; prev = r["model"]
    fl = f"{r['mc_flips_pct']:.2f}" if "mc_flips_pct" in r else "--"; dp = f"{r['mc_mean_max_dp']:.4f}" if "mc_mean_max_dp" in r else "--"
    out.append(f"{m} & {r['comparison']} & {r['machine']} & {r['refusal_A']:.1f} & {r['refusal_B']:.1f} & {r['labels_changed_pct']:.2f} & {fl} & {dp} \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TD, "tab_controls.tex"), "w").write("\n".join(out) + "\n")
for r in crow: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
