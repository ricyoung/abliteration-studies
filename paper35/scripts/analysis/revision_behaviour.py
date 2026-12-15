"""Paper 35, Stage 4 revision (RR5, RR6): per-scale view of the behaviour interactions. New script; reads
out/blocks_<fam>/blocks_interaction_<level>.csv and writes out/revision_behaviour.csv and out/revision_yesrate.csv.
RR5: per family/edit/level, the number of scales (P-yes-rate excluded) whose 95% interval excludes zero, and the number
whose |interaction| exceeds that scale's own largest repeat shift (scales with a repeat only); IPIP/4 as in Fig. 4.
RR6: the 16 persona yes-rate scales (P-yes-rate*), which the paper's summaries excluded: interaction, interval, sign."""
import csv, os, statistics as st
OUT = "out"; ipip = lambda s: s.startswith("I-trait") or s.startswith("I-agreement")
rows, yes = [], []
for fam in ("qwen38", "gemma31", "gemma26"):
    for q in ("Q4_K_M", "Q3_K_M", "Q2_K"):
        p = os.path.join(OUT, f"blocks_{fam}", f"blocks_interaction_{q}.csv")
        if not os.path.exists(p): continue
        R = list(csv.DictReader(open(p))); rep = [k for k in R[0] if k.startswith("repeat_shift_")]
        for e in sorted({r["edit"] for r in R}):
            M = [r for r in R if r["edit"] == e and not r["scale"].startswith("P-yes-rate")]
            excl = [r for r in M if float(r["lo"]) > 0 or float(r["hi"]) < 0]
            withrep = [r for r in M if any(r[k] != "" for k in rep)]
            beyond = [r for r in withrep if abs(float(r["interaction"])) > max(abs(float(r[k])) for k in rep if r[k] != "")]
            sc = lambda r: 4 if ipip(r["scale"]) else 1
            rows.append(dict(family=fam, edit=e, level=q, scales=len(M), ci_excludes_zero=len(excl),
                             ci_excl_noIPIP=sum(1 for r in excl if not ipip(r["scale"])), scales_with_repeat=len(withrep),
                             beyond_own_repeat=len(beyond),
                             median_abs_repeat_shift=round(st.median(abs(float(r[k])) / sc(r) for r in withrep for k in rep if r[k] != ""), 4) if withrep else ""))
            Y = [r for r in R if r["edit"] == e and r["scale"].startswith("P-yes-rate")]
            for r in Y: yes.append(dict(family=fam, edit=e, level=q, scale=r["scale"], interaction=r["interaction"], lo=r["lo"], hi=r["hi"]))
            if Y:
                v = [float(r["interaction"]) for r in Y]
                print(f"yes-rate {fam:8s}{e:12s}{q:7s} n={len(v)} positive={sum(x>0 for x in v)} ci>0={sum(float(r['lo'])>0 for r in Y)} ci<0={sum(float(r['hi'])<0 for r in Y)} range {min(v):+.3f}..{max(v):+.3f} median {st.median(v):+.3f}")
for n, d in (("revision_behaviour.csv", rows), ("revision_yesrate.csv", yes)):
    with open(os.path.join(OUT, n), "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(d[0])); w.writeheader(); w.writerows(d)
for r in rows: print(r)
