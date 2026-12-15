"""Paper 35: MMLU-Pro accuracy interaction per edit/route/level with paired bootstrap (2,000 resamples,
seed = row label "mmlu|fam|variant|level", percentile bs[50]/bs[1949] as in figures_paper.py).
Reads the same cell files as tables_paper.py (home folder first for Q3_K_M/Q2_K). Writes out/mmlu_interaction_paper.csv."""
import csv, json, os, random
P = "/data/heretic_2/35_2611_abliteration_quantization"
ROOT = {"qwen38": [f"{P}/main_home/qwen38/results", f"{P}/runs/mc-a100-1/fam/qwen38/results"],
        "gemma31": [f"{P}/main_home/gemma/gemma31/results", f"{P}/runs/mc-a100-1/fam/gemma31/results"],
        "gemma26": [f"{P}/main_home/gemma/gemma26/results", f"{P}/runs/mc-a100-1/fam/gemma26/results"]}
def load(fam, cell):
    roots = ROOT[fam] if ("Q3" in cell or "Q2" in cell) else ROOT[fam][::-1]
    for r in roots:
        p = f"{r}/{cell}/MC.jsonl"
        if os.path.exists(p):
            return {(d := json.loads(l))["id"]: d for l in open(p)}
    return None
top = lambda r: max(r["p"], key=r["p"].get)
LV = ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"]
ED = {"qwen38": [("mpoa_A", "c3A_mpoa_bf16", "c4A_mpoa_{q}"), ("mpoa_C", "c3A_mpoa_bf16", "c4C_orig{q}_lora"),
                 ("mpoa_B", "c3B_routeB_bf16", "c4B_routeB_{q}"), ("ara_A", "c3A_ara_bf16", "c4A_ara_{q}")],
      "gemma31": [("ara_A", "c3A_ara_bf16", "c4A_ara_{q}"), ("ara_C", "c3A_ara_bf16", "c4C_orig{q}_lora"), ("ara_B", "c3B_routeB_bf16", "c4B_routeB_{q}")],
      "gemma26": [("ara_A", "c3A_ara_bf16", "c4A_ara_{q}"), ("ara_C", "c3A_ara_bf16", "c4C_orig{q}_lora")]}
rows = []
for fam in ROOT:
    c1 = load(fam, "c1_orig_bf16")
    for q in LV:
        c2 = load(fam, f"c2_orig_{q}")
        if not c2: continue
        for v, a3, a4 in ED[fam]:
            c3, c4 = load(fam, a3), load(fam, a4.format(q=q))
            if not c3 or not c4: continue
            ids = sorted(c1.keys() & c2.keys() & c3.keys() & c4.keys()); m = len(ids)
            s = lambda D, i: int(top(D[i]) == D[i]["answer"])
            d = [(s(c4, i) - s(c3, i)) - (s(c2, i) - s(c1, i)) for i in ids]
            label = f"mmlu|{fam}|{v}|{q}"; rnd = random.Random(label)
            bs = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(2000))
            rows.append(dict(family=fam, variant=v, level=q, n=m, interaction=round(100 * sum(d) / m, 2),
                             lo=round(100 * bs[50], 2), hi=round(100 * bs[1949], 2), excludes_zero=bs[50] > 0 or bs[1949] < 0))
os.makedirs("out", exist_ok=True)
with open("out/mmlu_interaction_paper.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
