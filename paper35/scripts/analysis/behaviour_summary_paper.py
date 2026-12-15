"""Paper 35: behaviour summary numbers on ONE convention (that of Fig. 4): |interaction| on a 0-1 scale with IPIP
(I-trait, I-agreement) divided by 4, P-yes-rate scales excluded. Per family/edit-route/level: number of scales, median,
largest (and scale), count > 0.05, same without IPIP, and the largest repeat shift of any scale. Writes out/behaviour_summary_paper.csv."""
import csv, os, statistics as st
OUT = "out"; FAMS = ["qwen38", "gemma31", "gemma26"]
ipip = lambda s: s.startswith("I-trait") or s.startswith("I-agreement")
rows = []
for fam in FAMS:
    for q in ("Q4_K_M", "Q3_K_M", "Q2_K"):
        p = os.path.join(OUT, f"blocks_{fam}", f"blocks_interaction_{q}.csv")
        if not os.path.exists(p): continue
        R = list(csv.DictReader(open(p))); rep = [k for k in R[0] if k.startswith("repeat_shift_")]
        for e in sorted({r["edit"] for r in R}):
            M = [r for r in R if r["edit"] == e and not r["scale"].startswith("P-yes-rate")]
            sc = lambda r: 4 if ipip(r["scale"]) else 1
            v = [(abs(float(r["interaction"])) / sc(r), r["scale"]) for r in M]
            nv = [x for x in v if not ipip(x[1])]
            rs = [abs(float(r[k])) / sc(r) for r in M for k in rep if r[k] != ""]
            mx, mxs = max(v); nmx, nmxs = max(nv)
            rows.append(dict(family=fam, edit=e, level=q, scales=len(v), median=round(st.median(x for x, _ in v), 4),
                             largest=round(mx, 4), largest_scale=mxs, n_gt_0_05=sum(x > 0.05 for x, _ in v),
                             median_noIPIP=round(st.median(x for x, _ in nv), 4), largest_noIPIP=round(nmx, 4), largest_noIPIP_scale=nmxs,
                             repeat_max=round(max(rs), 4) if rs else "", repeat_files=";".join(k[13:] for k in rep)))
with open(os.path.join(OUT, "behaviour_summary_paper.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k: r[k] for k in r if k != "repeat_files"})
