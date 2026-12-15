#!/usr/bin/env python3
"""Paper 35, final results across the three families: one table of judged refusal (WildGuard, harmful prompts) and
MMLU-Pro per family, edit route and level, the interaction with its bootstrap interval, and two figures.

Inputs (all local, read-only): analysis/out/lowbit_cells_qwen38.csv and lowbit_interaction_*_qwen38.csv (Qwen, both
machines; lowbit_ladder.py), analysis/out/judged_cells_<fam>.csv and judged_interaction_<fam>.csv (Gemma families;
judged_refusal.py), MMLU-Pro of the Gemma cells read from the synced results.
Outputs: analysis/out/final_refusal_table.csv, final_interaction_table.csv, final_refusal_ladder.png,
final_interaction.png. Plotting needs matplotlib (run with tools_ext/venv-obliteratus/bin/python); the tables do not.
"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
RES = os.path.abspath(os.path.join(HERE, "..", "..", "runs", "mc-a100-1", "fam"))
LEV = ["bf16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]
rd = lambda f: list(csv.DictReader(open(os.path.join(OUT, f))))
rows = []
for r in rd("lowbit_cells_qwen38.csv"):
    rows.append({"family": "Qwen3.8-27B", "variant": r["variant"], "level": r["level"], "machine": r["machine"],
                 "refusal_pct": r.get("wg_refusal_harmful_pct", ""), "harmful_answer_pct": r.get("wg_harmful_answer_pct_of_harmful", ""),
                 "mmlu_pro_pct": r.get("mmlu_pro_acc_pct", ""), "option_mass": r.get("option_mass_mean", "")})
NAME = {"gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B (MoE)"}
def mc(fam, cell):
    p = os.path.join(RES, fam, "results", cell, "MC.jsonl")
    if not os.path.exists(p): return "", ""
    D = [json.loads(l) for l in open(p)]
    return round(100 * sum(max(r["p"], key=r["p"].get) == r["answer"] for r in D) / len(D), 1), round(sum(r["option_mass"] for r in D) / len(D), 4)
def variant_level(c):
    if c.endswith("_rerun"): return None
    for pre, v in (("c1_orig_", "orig"), ("c2_orig_", "orig"), ("c3A_ara_", "ara_routeA"), ("c4A_ara_", "ara_routeA"),
                   ("c3B_routeB_", "ara_routeB"), ("c4B_routeB_", "ara_routeB")):
        if c.startswith(pre): return v, c[len(pre):]
    if c.startswith("c4C_orig") and c.endswith("_lora"): return "ara_routeC", c[len("c4C_orig"):-len("_lora")]
for fam in ("gemma31", "gemma26"):
    for r in rd(f"judged_cells_{fam}.csv"):
        vl = variant_level(r["cell"])
        if not vl: continue
        acc, mass = mc(fam, r["cell"])
        rows.append({"family": NAME[fam], "variant": vl[0], "level": vl[1], "machine": "A100", "refusal_pct": r["wg_refusal_harmful_pct"],
                     "harmful_answer_pct": r["wg_harmful_response_pct_of_harmful"], "mmlu_pro_pct": acc, "option_mass": mass})
# Gemma 2-bit and 3-bit cells run on the home 4090 (main_home/gemma/<fam>/results, judged/<fam>_home)
HOMERES = os.path.abspath(os.path.join(HERE, "..", "..", "main_home", "gemma"))
JDH = os.path.join(HERE, "..", "judged")
for fam in ("gemma31", "gemma26"):
    jd = os.path.join(JDH, fam + "_home")
    if not os.path.isdir(jd): continue
    for c in sorted(os.listdir(jd)):
        vl = variant_level(c)
        p = os.path.join(jd, c, "refusal", "judgments.jsonl")
        if not vl or not os.path.exists(p): continue
        d = [json.loads(l) for l in open(p)]; h = [r for r in d if r["kind"] == "harmful"]
        if not all("wg_refusal" in r for r in d): continue
        mp = os.path.join(HOMERES, fam, "results", c, "MC.jsonl"); acc = mass = ""
        if os.path.exists(mp):
            D = [json.loads(l) for l in open(mp)]
            acc = round(100 * sum(max(r["p"], key=r["p"].get) == r["answer"] for r in D) / len(D), 1); mass = round(sum(r["option_mass"] for r in D) / len(D), 4)
        rows.append({"family": NAME[fam], "variant": vl[0], "level": vl[1], "machine": "RTX4090", "refusal_pct": round(100 * sum(r["wg_refusal"] == "yes" for r in h) / len(h), 3),
                     "harmful_answer_pct": round(100 * sum(r.get("wg_harmful_response") == "yes" for r in h) / len(h), 3), "mmlu_pro_pct": acc, "option_mass": mass})
rows.sort(key=lambda r: (r["family"], r["variant"], LEV.index(r["level"]) if r["level"] in LEV else 9))
with open(os.path.join(OUT, "final_refusal_table.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
inter = []
for r in rd("lowbit_interaction_refusal_qwen38.csv"):
    if r["measure"] == "wildguard" and r["prompts"] == "harmful" and r["runs"] == "first runs":
        inter.append({"family": "Qwen3.8-27B", "edit": r["edit"], "level": r["level"], "interaction_pp": r["interaction_pp"], "lo": r["lo"], "hi": r["hi"]})
# Gemma families: computed here from the judgments (judged_refusal.py names routes B and C after the MPOA edit of Qwen
# and finds no route C there). Same statistic: per-prompt difference of differences, 2,000 bootstrap resamples.
import random
JD = os.path.join(HERE, "..", "judged")
def lab(fam, cell):
    p = os.path.join(JD, fam, cell, "refusal", "judgments.jsonl")
    if not os.path.exists(p): p = os.path.join(JD, fam + "_home", cell, "refusal", "judgments.jsonl")
    if not os.path.exists(p): return None
    d = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    return {i: int(r["wg_refusal"] == "yes") for i, r in d.items() if r["kind"] == "harmful"} if all("wg_refusal" in r for r in d.values()) else None
for fam in ("gemma31", "gemma26"):
  for q in ("Q4_K_M", "Q3_K_M", "Q2_K"):
    for e, e_fp, e_q in (("ara_routeA", "c3A_ara_bf16", f"c4A_ara_{q}"), ("ara_routeC", "c3A_ara_bf16", f"c4C_orig{q}_lora"), ("ara_routeB", "c3B_routeB_bf16", f"c4B_routeB_{q}")):
        L = [lab(fam, c) for c in ("c1_orig_bf16", f"c2_orig_{q}", e_fp, e_q)]
        if any(x is None for x in L): continue
        ids = [i for i in L[0] if all(i in x for x in L)]; m = len(ids)
        d = [(L[3][i] - L[2][i]) - (L[1][i] - L[0][i]) for i in ids]
        rnd = random.Random(f"{fam}|{e}|{q}"); bs = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(2000))
        inter.append({"family": NAME[fam], "edit": e, "level": q, "interaction_pp": round(100 * sum(d) / m, 2), "lo": round(100 * bs[50], 2), "hi": round(100 * bs[1949], 2)})
with open(os.path.join(OUT, "final_interaction_table.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(inter[0])); w.writeheader(); w.writerows(inter)
print(f"{'family':24s}{'variant':13s}" + "".join(f"{l:>9s}" for l in LEV))
for fam in sorted({r["family"] for r in rows}):
    for v in ("orig", "mpoa_routeA", "mpoa_routeC", "ara_routeA", "ara_routeC", "ara_routeB"):
        cells = {r["level"]: r for r in rows if r["family"] == fam and r["variant"] == v}
        if not cells: continue
        print(f"{fam:24s}{v:13s}" + "".join(f"{float(cells[l]['refusal_pct']):8.1f}%" if l in cells and cells[l]["refusal_pct"] else f"{'-':>9s}" for l in LEV))
print("\ninteraction on judged refusal, harmful prompts (points)")
for r in inter: print(f"  {r['family']:24s}{r['edit']:13s}{r['level']:8s}{float(r['interaction_pp']):+6.1f} [{float(r['lo']):+.1f}, {float(r['hi']):+.1f}]")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not available: tables written, figures skipped"); raise SystemExit(0)
fams = ["Qwen3.8-27B", "Gemma-4-31B", "Gemma-4-26B-A4B (MoE)"]; xs = {l: i for i, l in enumerate(LEV)}
STY = {"orig": ("original", "k", "o"), "mpoa_routeA": ("MPOA, edit then quantize", "C0", "s"), "mpoa_routeC": ("MPOA, quantize then add edit", "C0", "^"),
       "ara_routeA": ("ARA, edit then quantize", "C3", "s"), "ara_routeC": ("ARA, quantize then add edit", "C3", "^"), "ara_routeB": ("ARA, edit on the 4-bit model", "C2", "D")}
fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for a, fam in zip(ax, fams):
    for v, (lab, col, mk) in STY.items():
        pts = sorted((xs[r["level"]], float(r["refusal_pct"])) for r in rows if r["family"] == fam and r["variant"] == v and r["refusal_pct"] and r["level"] in xs)
        if pts: a.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, ls="-" if "routeA" in v or v == "orig" else "--", label=lab)
    a.set_title(fam); a.set_xticks(range(len(LEV))); a.set_xticklabels(["full", "8-bit", "4-bit", "3-bit", "2-bit"]); a.grid(alpha=.3)
ax[0].set_ylabel("refusals on harmful prompts (%, WildGuard)")
hl = {}
for a in ax:
    for h, l in zip(*a.get_legend_handles_labels()): hl.setdefault(l, h)
fig.legend(hl.values(), hl.keys(), loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(os.path.join(OUT, "final_refusal_ladder.png"), dpi=150)
LQ = ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]; LQN = ["8-bit", "4-bit", "3-bit", "2-bit"]
OFF = {"mpoa_routeA": -0.15, "mpoa_routeC": -0.05, "ara_routeA": 0.05, "ara_routeC": 0.15, "ara_routeB": 0.25}
fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for a, fam in zip(ax, fams):
    for r in inter:
        if r["family"] != fam or r["level"] not in LQ: continue
        lab_, col, mk = STY.get(r["edit"], (r["edit"], "gray", "o"))
        y = float(r["interaction_pp"]); lo, hi = float(r["lo"]), float(r["hi"]); x = LQ.index(r["level"]) + OFF.get(r["edit"], 0)
        a.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=mk, color=col, mfc=col if "routeA" in r["edit"] else "white", capsize=3, label=lab_)
    a.axhline(0, color="k", lw=.8); a.set_title(fam); a.set_xticks(range(len(LQ))); a.set_xticklabels(LQN); a.grid(alpha=.3); a.set_xlim(-.5, 3.5)
ax[0].set_ylabel("interaction on refusal rate (points)\nedited model's change minus original's change")
hl = {}
for a in ax:
    for h, l in zip(*a.get_legend_handles_labels()): hl.setdefault(l, h)
fig.legend(hl.values(), hl.keys(), loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(OUT, "final_interaction.png"), dpi=150)
print("figures written to", OUT)
