#!/usr/bin/env python3
"""Paper 35, Stage 4' revision (re-review F-06, RR4 residual): size and spectrum of each edit, per edited tensor.
New script; reads the route C adapters (rank-r factors of edited - original weights, extracted by truncated SVD at the
edit's rank) and the original model's BF16 GGUF (only the edited tensors). Writes out/revision2_editnorms.csv
(one row per edited tensor) and prints a per-edit summary.

Per edited tensor: ||dW||_F of the adapter (dW = scale * B A, scale = alpha / r from the adapter metadata), the
original tensor's ||W||_F, their ratio, the singular values of dW (exact, from the r x r core), the share of the edit's
energy in its leading direction, and the number of directions needed for 90% of the energy.
The adapter keeps at least 96.9% of each edit's energy (extraction logs), so ||dW|| is that of the truncated edit.
The weak Qwen3.8-27B ARA edit has no adapter and is not covered.
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, "/data/heretic_2/llama.cpp/gguf-py")
from gguf import GGUFReader
P = "/data/heretic_2/35_2611_abliteration_quantization/main_home"
EDITS = [("Qwen3.8-27B", "MPOA (rank 3)", f"{P}/qwen38/lora/mpoa_r3.gguf", f"{P}/forced_q2/gguf/orig-bf16.gguf"),
         ("Gemma-4-31B", "ARA (rank 50)", f"{P}/gemma/gemma31/lora/ara_r50.gguf", f"{P}/gemma/gguf/gemma31-orig-bf16.gguf"),
         ("Gemma-4-26B-A4B", "ARA (rank 50)", f"{P}/gemma/gemma26/lora/ara_r50.gguf", f"{P}/gemma/gguf/gemma26-orig-bf16.gguf")]

def bf16(t):
    a = np.ascontiguousarray(np.asarray(t.data))
    if a.dtype == np.uint8:                      # gguf-py exposes BF16 tensors as raw bytes
        a = a.reshape(-1).view(np.uint16)
    if a.dtype == np.uint16:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)

rows = []
for fam, edit, lp, bp in EDITS:
    L = GGUFReader(lp)
    alpha = None
    for k, f in L.fields.items():
        if k.endswith("lora.alpha"):
            alpha = float(f.parts[f.data[0]][0])
    T = {t.name: t for t in L.tensors}
    names = sorted({n.rsplit(".lora_", 1)[0] for n in T})
    Bm = {t.name: t for t in GGUFReader(bp).tensors}
    for n in names:
        A = np.asarray(T[n + ".lora_a"].data, dtype=np.float32); Bf = np.asarray(T[n + ".lora_b"].data, dtype=np.float32)
        # gguf stores lora_a as (r, in) and lora_b as (out, r) in numpy order
        if A.shape[0] > A.shape[1]: A = A.T
        if Bf.shape[1] > Bf.shape[0]: Bf = Bf.T
        r = A.shape[0]; scale = (alpha / r) if alpha else 1.0
        qa = np.linalg.qr(A.T)[1]; qb = np.linalg.qr(Bf)[1]          # dW = B A = Qb Rb Ra^T Qa^T
        s = np.linalg.svd(scale * qb @ qa.T, compute_uv=False)
        dn = float(np.sqrt((s ** 2).sum()))
        W = bf16(Bm[n]); wn = float(np.linalg.norm(W))
        e = s ** 2 / (s ** 2).sum(); k90 = int(np.searchsorted(np.cumsum(e), 0.9) + 1)
        rows.append({"family": fam, "edit": edit, "tensor": n, "rank": r, "dW_fro": round(dn, 4), "W_fro": round(wn, 2),
                     "rel_norm": round(dn / wn, 5), "sv1": round(float(s[0]), 4), "energy_top1": round(float(e[0]), 4),
                     "dirs_90pct": k90, "numel": int(W.size)})
    print(fam, "done", len(names), "alpha", alpha)

out = "/data/heretic_2/35_2611_abliteration_quantization/main_a100/analysis/out/revision2_editnorms.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for fam in dict.fromkeys(r["family"] for r in rows):
    R = [r for r in rows if r["family"] == fam]
    rel = np.array([r["rel_norm"] for r in R]); top = np.array([r["energy_top1"] for r in R]); k = np.array([r["dirs_90pct"] for r in R])
    tot = np.sqrt(sum(r["dW_fro"] ** 2 for r in R))
    print(f"{fam}: n={len(R)} rel_norm median {np.median(rel):.4f} range {rel.min():.4f}-{rel.max():.4f}; "
          f"top-direction energy median {np.median(top):.3f} range {top.min():.3f}-{top.max():.3f}; "
          f"directions for 90% median {int(np.median(k))} range {k.min()}-{k.max()}; total ||dW|| {tot:.2f}")
