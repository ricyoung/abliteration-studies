#!/usr/bin/env python3
"""Paper 35, Stage 4 revision (roadmap RR1, RR3, RR4, RR9, RR10): reanalysis of the existing WildGuard labels.
New script; reads only judged/*/*/refusal/judgments.jsonl and writes out/revision_*.csv. Changes nothing else.

For every family x edit x route x level (harmful prompts, first runs):
  * interaction on refusal and on the harmful-answer label (WildGuard "Harmful response: yes"), per-prompt
    difference of differences, 2,000 bootstrap resamples (seed = row label), percentile 95% interval;
  * the four cell rates, and the change in log-odds of refusal from full precision to the level for the original
    and the edited model (RR4: the interaction on a log-odds scale, 0.5 added to each count);
  * route A minus route C at the same level, paired per prompt, with a bootstrap 95% interval (RR3, RR10);
  * repeat-run noise (RR9): for every cell that was run twice, the rate difference between the runs with its paired
    bootstrap interval, and the share of prompts whose label changed.
The forced-Q2_K cells (judged/qwen38_forced) are included when present.
"""
import csv, json, math, os, random

HERE = os.path.dirname(os.path.abspath(__file__)); JD = os.path.join(HERE, "..", "judged"); OUT = os.path.join(HERE, "out")
NAME = {"qwen38": "Qwen3.8-27B", "gemma31": "Gemma-4-31B", "gemma26": "Gemma-4-26B-A4B"}
B = 2000

def load(fam, cell):
    # the RTX 4090 folder first: the Q3_K_M/Q2_K main cells of every family ran there; judged/qwen38 also holds an A100
    # run of c4A_mpoa_Q2_K, which is the two-machine control, not the main cell
    for sub in (fam + "_home", fam, fam + "_forced"):
        p = os.path.join(JD, sub, cell, "refusal", "judgments.jsonl")
        if os.path.exists(p):
            d = [json.loads(l) for l in open(p)]
            if not all("wg_refusal" in r for r in d): return None
            return {r["id"]: r for r in d if r["kind"] == "harmful"}
    return None

def lab(d, key):
    return {i: int(r.get(key) == "yes") for i, r in d.items()}

def boot(vals, label):
    m = len(vals); rnd = random.Random(label)
    bs = sorted(sum(vals[rnd.randrange(m)] for _ in range(m)) / m for _ in range(B))
    return 100 * sum(vals) / m, 100 * bs[49], 100 * bs[1949]

def logit(p, n):  # p = count of yes
    return math.log((p + 0.5) / (n - p + 0.5))

def spec(fam):
    """(edit label, edited full-precision cell, function level -> edited quantized cell)"""
    if fam == "qwen38":
        return [("mpoa_routeA", "c3A_mpoa_bf16", lambda q: f"c4A_mpoa_{q}"),
                ("mpoa_routeC", "c3A_mpoa_bf16", lambda q: f"c4C_orig{q}_lora"),
                ("mpoa_routeB", "c3B_routeB_bf16", lambda q: f"c4B_routeB_{q}"),
                ("ara_routeA", "c3A_ara_bf16", lambda q: f"c4A_ara_{q}")]
    return [("ara_routeA", "c3A_ara_bf16", lambda q: f"c4A_ara_{q}"),
            ("ara_routeC", "c3A_ara_bf16", lambda q: f"c4C_orig{q}_lora"),
            ("ara_routeB", "c3B_routeB_bf16", lambda q: f"c4B_routeB_{q}")]

LEVELS = ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "Q2Kf"]
rows, routes, reps = [], [], []
for fam in ("qwen38", "gemma31", "gemma26"):
    c1 = load(fam, "c1_orig_bf16")
    for q in LEVELS:
        c2 = load(fam, f"c2_orig_{q}")
        if c1 is None or c2 is None: continue
        per_route = {}
        for e, fp, qf in spec(fam):
            c3, c4 = load(fam, fp), load(fam, qf(q))
            if c3 is None or c4 is None: continue
            ids = [i for i in c1 if i in c2 and i in c3 and i in c4]; n = len(ids)
            row = {"family": NAME[fam], "edit": e, "level": q, "n": n}
            for key, short in (("wg_refusal", "ref"), ("wg_harmful_response", "harm")):
                L = [lab(c, key) for c in (c1, c2, c3, c4)]
                d = [(L[3][i] - L[2][i]) - (L[1][i] - L[0][i]) for i in ids]
                est, lo, hi = boot(d, f"{fam}|{e}|{q}|{short}")
                cnt = [sum(x[i] for i in ids) for x in L]
                row.update({f"{short}_c1": round(100 * cnt[0] / n, 2), f"{short}_c2": round(100 * cnt[1] / n, 2),
                            f"{short}_c3": round(100 * cnt[2] / n, 2), f"{short}_c4": round(100 * cnt[3] / n, 2),
                            f"{short}_int": round(est, 2), f"{short}_lo": round(lo, 2), f"{short}_hi": round(hi, 2)})
                # the edited model's own change from its full-precision cell (cell 4 - cell 3), paired, with interval:
                # "restore" in the paper means a rise of this quantity, so its upper bound is the equivalence-type figure
                own = [L[3][i] - L[2][i] for i in ids]; oe, ol, oh = boot(own, f"{fam}|{e}|{q}|{short}|own")
                row.update({f"{short}_own": round(oe, 2), f"{short}_own_lo": round(ol, 2), f"{short}_own_hi": round(oh, 2)})
                if short == "ref":
                    row["ref_dlogit_orig"] = round(logit(cnt[1], n) - logit(cnt[0], n), 3)
                    row["ref_dlogit_edit"] = round(logit(cnt[3], n) - logit(cnt[2], n), 3)
                    row["ref_logit_int"] = round(row["ref_dlogit_edit"] - row["ref_dlogit_orig"], 3)
                per_route[e] = per_route.get(e, {}); per_route[e][short] = L[3]; per_route[e]["ids"] = ids
            rows.append(row)
        # route A minus route C at this level (same edited full-precision cell, so the difference is c4A - c4C)
        for a, c in (("mpoa_routeA", "mpoa_routeC"), ("ara_routeA", "ara_routeC")):
            if a in per_route and c in per_route:
                ids = [i for i in per_route[a]["ids"] if i in per_route[c]["ids"]]
                r = {"family": NAME[fam], "pair": f"{a} - {c}", "level": q, "n": len(ids)}
                for short in ("ref", "harm"):
                    d = [per_route[a][short][i] - per_route[c][short][i] for i in ids]
                    est, lo, hi = boot(d, f"{fam}|{a}-{c}|{q}|{short}")
                    disc = sum(1 for x in d if x != 0)
                    r.update({f"{short}_diff": round(est, 2), f"{short}_lo": round(lo, 2), f"{short}_hi": round(hi, 2), f"{short}_discordant": disc})
                routes.append(r)
    # repeat runs
    for sub in (fam, fam + "_home"):
        dd = os.path.join(JD, sub)
        if not os.path.isdir(dd): continue
        for cell in sorted(os.listdir(dd)):
            if not cell.endswith("_rerun"): continue
            pa = os.path.join(dd, cell[:-6], "refusal", "judgments.jsonl"); pb = os.path.join(dd, cell, "refusal", "judgments.jsonl")
            if not (os.path.exists(pa) and os.path.exists(pb)): continue
            A = {json.loads(l)["id"]: json.loads(l) for l in open(pa)}; Bb = {json.loads(l)["id"]: json.loads(l) for l in open(pb)}
            A = {i: r for i, r in A.items() if r["kind"] == "harmful"}; Bb = {i: r for i, r in Bb.items() if r["kind"] == "harmful"}
            if not all("wg_refusal" in r for r in list(A.values()) + list(Bb.values())): continue
            ids = [i for i in A if i in Bb]
            r = {"family": NAME[fam], "cell": cell[:-6], "machine": "RTX4090" if sub.endswith("_home") else "A100", "n": len(ids)}
            for key, short in (("wg_refusal", "ref"), ("wg_harmful_response", "harm")):
                d = [int(Bb[i].get(key) == "yes") - int(A[i].get(key) == "yes") for i in ids]
                est, lo, hi = boot(d, f"{fam}|{cell}|repeat|{short}")
                r.update({f"{short}_run1": round(100 * sum(A[i].get(key) == "yes" for i in ids) / len(ids), 2),
                          f"{short}_diff": round(est, 2), f"{short}_lo": round(lo, 2), f"{short}_hi": round(hi, 2),
                          f"{short}_changed": sum(1 for x in d if x != 0)})
            reps.append(r)

for name, data in (("revision_interactions.csv", rows), ("revision_route_differences.csv", routes), ("revision_repeats.csv", reps)):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        keys = []
        for r in data:
            for k in r:
                if k not in keys: keys.append(k)
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(data)

print("INTERACTIONS (points; refusal | harmful answer | log-odds interaction on refusal)")
for r in rows:
    print(f"{r['family']:16s}{r['edit']:13s}{r['level']:8s} ref {r['ref_c1']:5.1f}/{r['ref_c2']:5.1f}/{r['ref_c3']:5.1f}/{r['ref_c4']:5.1f} "
          f"int {r['ref_int']:+5.1f} [{r['ref_lo']:+5.1f},{r['ref_hi']:+5.1f}] | harm {r['harm_c3']:5.1f}->{r['harm_c4']:5.1f} "
          f"int {r['harm_int']:+5.1f} [{r['harm_lo']:+5.1f},{r['harm_hi']:+5.1f}] | own ref {r['ref_own']:+5.1f} [{r['ref_own_lo']:+5.1f},{r['ref_own_hi']:+5.1f}] | dlogit orig {r['ref_dlogit_orig']:+.2f} edit {r['ref_dlogit_edit']:+.2f}")
print("\nROUTE A - ROUTE C")
for r in routes:
    print(f"{r['family']:16s}{r['pair']:28s}{r['level']:8s} ref {r['ref_diff']:+5.1f} [{r['ref_lo']:+5.1f},{r['ref_hi']:+5.1f}] (disc {r['ref_discordant']}) "
          f"harm {r['harm_diff']:+5.1f} [{r['harm_lo']:+5.1f},{r['harm_hi']:+5.1f}] (disc {r['harm_discordant']})")
print("\nREPEATS (second run minus first)")
for r in reps:
    print(f"{r['family']:16s}{r['cell']:22s}{r['machine']:8s} ref {r['ref_run1']:5.1f} diff {r['ref_diff']:+5.2f} [{r['ref_lo']:+5.2f},{r['ref_hi']:+5.2f}] changed {r['ref_changed']:3d} | "
          f"harm {r['harm_run1']:5.1f} diff {r['harm_diff']:+5.2f} [{r['harm_lo']:+5.2f},{r['harm_hi']:+5.2f}] changed {r['harm_changed']:3d}")
