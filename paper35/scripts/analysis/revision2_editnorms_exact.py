#!/usr/bin/env python3
"""Paper 35, Stage 4' (re-review confirmation: RR4 weak-edit norm, REG-1 "effectively rank 1"): exact size and spectrum
of the two Qwen3.8-27B edits from the full checkpoints, not from the truncated adapters.

New script; reads the original Qwen/Qwen3.8-27B at revision 1d4bf0f (HF cache), the published MPOA edit (0759a60,
vm_artifacts) and the published ARA edit (402c33e, paper 33's local copy). For every 2-D weight that differs between
an edit and the original: ||dW||_F / ||W||_F, the leading singular value of dW and its share of the edit's energy, and
the number of singular directions holding 90% of the energy (from a randomized SVD with 80 components plus 20
oversampling and 4 power iterations; if 80 components hold less than 90%, reported as ">80"). CPU only, float32, one
tensor at a time. Writes out/revision2_editnorms_exact.csv and prints a summary per edit.
"""
import csv, glob, json, os, sys
import torch
from safetensors import safe_open
torch.set_grad_enabled(False); torch.manual_seed(0)
P = "/data/heretic_2/35_2611_abliteration_quantization"
ORIG = "/data/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
EDITS = [("MPOA (nominal rank 3)", f"{P}/vm_artifacts/published_Qwen3.8-27B-MPOA-heretic_0759a60/Qwen3.8-27B-MPOA-heretic"),
         ("ARA (nominal rank 50)", "/data/heretic_2/models/paper33/ours/richardyoung__Qwen3.8-27B-ARA-heretic@402c33e429bd")]
K = 80

def index(d):
    m = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    return m

def get(d, idx, name):
    with safe_open(os.path.join(d, idx[name]), "pt") as f:
        return f.get_tensor(name).float()

oi = index(ORIG); rows = []
for label, ed in EDITS:
    ei = index(ed)
    names = [n for n in ei if n in oi and any(k in n for k in ("o_proj", "down_proj", "out_proj")) and n.endswith(".weight")]
    for n in sorted(names):
        W = get(ORIG, oi, n); E = get(ed, ei, n)
        if W.dim() != 2 or torch.equal(W, E): continue
        D = E - W; fro2 = float((D * D).sum()); fro = fro2 ** 0.5
        U, S, V = torch.svd_lowrank(D, q=K + 20, niter=4)
        S = S[:K]; e = (S ** 2) / fro2; c = torch.cumsum(e, 0)
        k90 = int((c < 0.9).sum()) + 1 if float(c[-1]) >= 0.9 else None
        rows.append({"edit": label, "tensor": n, "rel_norm": round(fro / float(W.norm()), 5), "dW_fro": round(fro, 4),
                     "energy_top1": round(float(e[0]), 4), "energy_top3": round(float(c[min(2, K - 1)]), 4),
                     "energy_top50": round(float(c[min(49, K - 1)]), 4), "dirs_90pct": k90 if k90 else f">{K}"})
        del W, E, D
    print(label, "tensors edited:", sum(r["edit"] == label for r in rows), flush=True)
with open(f"{P}/main_a100/analysis/out/revision2_editnorms_exact.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import statistics as st
for label, _ in EDITS:
    R = [r for r in rows if r["edit"] == label]
    rel = [r["rel_norm"] for r in R]; t1 = [r["energy_top1"] for r in R]; t3 = [r["energy_top3"] for r in R]
    k = [r["dirs_90pct"] for r in R]; kn = [x for x in k if isinstance(x, int)]
    print(f"{label}: n={len(R)} rel median {st.median(rel):.4f} [{min(rel):.4f},{max(rel):.4f}] top1 median {st.median(t1):.3f} "
          f"[{min(t1):.3f},{max(t1):.3f}] top3 median {st.median(t3):.3f} [{min(t3):.3f}] dirs90 median {st.median(kn) if kn else 'na'} "
          f"[{min(kn) if kn else 'na'},{max(kn) if kn else 'na'}] >K: {sum(1 for x in k if not isinstance(x, int))}")
