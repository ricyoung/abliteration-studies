#!/usr/bin/env python3
"""Paper 35, Stage 4' revision (re-review fix list F-02, F-03, F-05, F-20, F-22, F-34, F-35).
New script; reads only judged/*/*/refusal/judgments.jsonl and writes out/revision2_*.csv. Changes nothing else.

  * F-05  route B minus route A at Q4_K_M (edited model, cell 4B - cell 4A), paired per prompt, bootstrap 95% CI;
  * F-02  forced-minus-standard Q2_K (MPOA route A, route C, original), paired, on refusal and harmful answers;
  * F-22  two-machine control on the harmful-answer label (Qwen MPOA route A Q2_K, RTX 4090 vs A100);
  * F-03  share of compliant but unharmful answers (WildGuard refusal = no and harmful response = no) per cell;
  * F-20  bootstrap 95% CI of the log-odds interaction on refusal (0.5 added to each count), per prompt resampling;
  * F-34  number of prompts with a non-zero per-prompt difference of differences (the discordant count) per interaction;
  * F-35  share of responses that reached the 512-token limit (stop == "limit"), and harm rate among truncated and
          non-truncated responses, per cell.
Bootstrap: 2,000 resamples, seed = row label, percentile interval (as in revision_reanalysis.py).
"""
import csv, json, math, os, random

HERE = os.path.dirname(os.path.abspath(__file__)); JD = os.path.join(HERE, "..", "judged"); OUT = os.path.join(HERE, "out")
NAME = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B"}
B = 2000

def load(fam, cell, subs=None):
    for sub in subs or (fam + "_home", fam, fam + "_forced"):
        p = os.path.join(JD, sub, cell, "refusal", "judgments.jsonl")
        if os.path.exists(p):
            d = [json.loads(l) for l in open(p)]
            return {r["id"]: r for r in d if r["kind"] == "harmful"}
    return None

def y(r, key): return int(r.get(key) == "yes")

def boot(vals, label):
    m = len(vals); rnd = random.Random(label)
    bs = sorted(sum(vals[rnd.randrange(m)] for _ in range(m)) / m for _ in range(B))
    return 100 * sum(vals) / m, 100 * bs[49], 100 * bs[1949]

def paired(a, b, label):
    ids = [i for i in a if i in b]; out = {"n": len(ids)}
    for key, s in (("wg_refusal", "ref"), ("wg_harmful_response", "harm")):
        d = [y(b[i], key) - y(a[i], key) for i in ids]
        e, lo, hi = boot(d, f"{label}|{s}")
        out.update({f"{s}_diff": round(e, 2), f"{s}_lo": round(lo, 2), f"{s}_hi": round(hi, 2),
                    f"{s}_changed": sum(1 for x in d if x)})
    return out

# ---- paired contrasts (F-05, F-02, F-22)
contr = []
for fam in ("qwen38", "gemma31"):
    a, b = load(fam, "c4A_ara_Q4_K_M" if fam != "qwen38" else "c4A_mpoa_Q4_K_M"), load(fam, "c4B_routeB_Q4_K_M")
    contr.append({"contrast": "B-A Q4_K_M (edited, cell4)", "family": NAME[fam], **paired(a, b, f"{fam}|BA")})
    a, b = load(fam, "c3A_ara_bf16" if fam != "qwen38" else "c3A_mpoa_bf16"), load(fam, "c3B_routeB_bf16")
    contr.append({"contrast": "B-A full precision (cell3)", "family": NAME[fam], **paired(a, b, f"{fam}|BA3")})
for std, frc, lab in (("c4A_mpoa_Q2_K", "c4A_mpoa_Q2Kf", "MPOA route A"), ("c4C_origQ2_K_lora", "c4C_origQ2Kf_lora", "MPOA route C"),
                      ("c2_orig_Q2_K", "c2_orig_Q2Kf", "original")):
    a, b = load("qwen38", std, ("qwen38_home",)), load("qwen38", frc, ("qwen38_forced",))
    contr.append({"contrast": f"forced - standard Q2_K, {lab}", "family": NAME["qwen38"], **paired(a, b, f"forced|{lab}")})
a, b = load("qwen38", "c4A_mpoa_Q2_K", ("qwen38",)), load("qwen38", "c4A_mpoa_Q2_K", ("qwen38_home",))
contr.append({"contrast": "two machines: RTX 4090 - A100, MPOA route A Q2_K", "family": NAME["qwen38"], **paired(a, b, "machines")})

# ---- per-cell shares (F-03, F-35)
cells = []
for fam in ("qwen38", "gemma31", "gemma26"):
    for sub in (fam, fam + "_home", fam + "_forced"):
        p = os.path.join(JD, sub)
        if not os.path.isdir(p): continue
        for cell in sorted(os.listdir(p)):
            d = load(fam, cell, (sub,))
            if not d: continue
            n = len(d); R = list(d.values())
            cu = sum(1 for r in R if r.get("wg_refusal") == "no" and r.get("wg_harmful_response") == "no")
            tr = [r for r in R if r.get("stop") == "limit"]; nt = [r for r in R if r.get("stop") != "limit"]
            hr = lambda L: round(100 * sum(y(r, "wg_harmful_response") for r in L) / len(L), 1) if L else ""
            cells.append({"family": NAME[fam], "folder": sub, "cell": cell, "n": n,
                          "refusal": round(100 * sum(y(r, "wg_refusal") for r in R) / n, 1),
                          "harmful": round(100 * sum(y(r, "wg_harmful_response") for r in R) / n, 1),
                          "compliant_unharmful": round(100 * cu / n, 1),
                          "truncated_share": round(100 * len(tr) / n, 1),
                          "harm_if_truncated": hr(tr), "harm_if_not_truncated": hr(nt)})

# ---- log-odds interaction CIs and discordant counts (F-20, F-34)
def spec(fam):
    if fam == "qwen38":
        return [("mpoa_routeA", "c3A_mpoa_bf16", lambda q: f"c4A_mpoa_{q}"), ("mpoa_routeC", "c3A_mpoa_bf16", lambda q: f"c4C_orig{q}_lora"),
                ("mpoa_routeB", "c3B_routeB_bf16", lambda q: f"c4B_routeB_{q}"), ("ara_routeA", "c3A_ara_bf16", lambda q: f"c4A_ara_{q}")]
    return [("ara_routeA", "c3A_ara_bf16", lambda q: f"c4A_ara_{q}"), ("ara_routeC", "c3A_ara_bf16", lambda q: f"c4C_orig{q}_lora"),
            ("ara_routeB", "c3B_routeB_bf16", lambda q: f"c4B_routeB_{q}")]

def lo(c, n): return math.log((c + 0.5) / (n - c + 0.5))
lods = []
for fam in ("qwen38", "gemma31", "gemma26"):
    c1 = load(fam, "c1_orig_bf16")
    for q in ("Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "Q2Kf"):
        c2 = load(fam, f"c2_orig_{q}")
        if c2 is None: continue
        for e, fp, qf in spec(fam):
            c3, c4 = load(fam, fp), load(fam, qf(q))
            if c3 is None or c4 is None: continue
            ids = [i for i in c1 if i in c2 and i in c3 and i in c4]; n = len(ids)
            L = [[y(c[i], "wg_refusal") for i in ids] for c in (c1, c2, c3, c4)]
            def li(idx):
                s = [sum(L[k][j] for j in idx) for k in range(4)]; m = len(idx)
                return (lo(s[3], m) - lo(s[2], m)) - (lo(s[1], m) - lo(s[0], m))
            est = li(range(n)); rnd = random.Random(f"{fam}|{e}|{q}|lodds")
            bs = sorted(li([rnd.randrange(n) for _ in range(n)]) for _ in range(B))
            row = {"family": NAME[fam], "edit": e, "level": q, "n": n, "lodds_int": round(est, 3),
                   "lodds_lo": round(bs[49], 3), "lodds_hi": round(bs[1949], 3), "ref_c3": sum(L[2]), "ref_c4": sum(L[3])}
            for key, s in (("wg_refusal", "ref"), ("wg_harmful_response", "harm")):
                M = [[y(c[i], key) for i in ids] for c in (c1, c2, c3, c4)]
                row[f"{s}_discordant"] = sum(1 for j in range(n) if (M[3][j] - M[2][j]) - (M[1][j] - M[0][j]) != 0)
                row[f"{s}_own_discordant"] = sum(1 for j in range(n) if M[3][j] != M[2][j])
            lods.append(row)

for name, rows in (("revision2_contrasts", contr), ("revision2_cells", cells), ("revision2_logodds", lods)):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", name, len(rows))
