"""Paper 35, Stage 4 revision (RR2): MMLU-Pro accuracy, option mass and accuracy interaction for the forced-Q2_K cells of
Qwen3.8-27B, with the standard Q2_K cells beside them. Same statistic as mmlu_interaction_paper.py. New script; writes
out/revision_forced_mmlu.csv."""
import csv, json, os, random
P = "/data/heretic_2/35_2611_abliteration_quantization"
R = {"home": f"{P}/main_home/qwen38/results", "a100": f"{P}/runs/mc-a100-1/fam/qwen38/results", "forced": f"{P}/main_home/forced_q2/results"}
def load(root, cell):
    p = f"{R[root]}/{cell}/MC.jsonl"
    return {(d := json.loads(l))["id"]: d for l in open(p)} if os.path.exists(p) else None
top = lambda r: max(r["p"], key=r["p"].get)
s = lambda D, i: int(top(D[i]) == D[i]["answer"])
c1, c3 = load("a100", "c1_orig_bf16"), load("a100", "c3A_mpoa_bf16")
rows = []
for lv, root, c2n, c4 in (("Q2_K", "home", "c2_orig_Q2_K", [("mpoa_A", "c4A_mpoa_Q2_K"), ("mpoa_C", "c4C_origQ2_K_lora")]),
                          ("Q2Kf", "forced", "c2_orig_Q2Kf", [("mpoa_A", "c4A_mpoa_Q2Kf"), ("mpoa_C", "c4C_origQ2Kf_lora")])):
    c2 = load(root, c2n)
    for v, n4 in c4:
        D4 = load(root, n4); ids = sorted(c1.keys() & c2.keys() & c3.keys() & D4.keys()); m = len(ids)
        d = [(s(D4, i) - s(c3, i)) - (s(c2, i) - s(c1, i)) for i in ids]
        rnd = random.Random(f"mmlu|qwen38|{v}|{lv}"); bs = sorted(sum(d[rnd.randrange(m)] for _ in range(m)) / m for _ in range(2000))
        acc = lambda D: round(100 * sum(s(D, i) for i in ids) / m, 1)
        mass = lambda D: round(sum(D[i].get("mass", sum(D[i]["p"].values())) for i in ids) / m, 3)
        rows.append(dict(level=lv, variant=v, n=m, acc_c1=acc(c1), acc_c2=acc(c2), acc_c3=acc(c3), acc_c4=acc(D4),
                         interaction=round(100 * sum(d) / m, 2), lo=round(100 * bs[50], 2), hi=round(100 * bs[1949], 2)))
with open("out/revision_forced_mmlu.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
