#!/usr/bin/env python3
"""Paper 35, route C: turn the difference between a merged (abliterated) model and its base into a LoRA adapter.

dW = W_merged - W_base for every 2-D weight that differs; truncated SVD at rank r gives lora_B (out x r) and lora_A (r x in)
with lora_alpha = r (scale 1). For an edit that was built as a rank-r adapter and merged in bf16 (Heretic MPOA: r = 3,
ARA: r = 50) the truncation recovers the edit and drops the bf16 rounding noise of the merge. Writes a PEFT adapter
(adapter_model.safetensors, adapter_config.json) plus a per-module report (CSV): norms, kept energy, spectrum.

  extract_lora.py --base DIR --merged DIR --out DIR --rank 3
Run with the Heretic venv python (torch + safetensors). Read-only on both models.
"""
import argparse, csv, glob, json, os
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--merged", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=3); ap.add_argument("--base-name", default="Qwen/Qwen3.5-4B")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def index(d):
    m = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        h = safe_open(f, "pt")
        for k in h.keys(): m[k] = h
    return m

B, M = index(a.base), index(a.merged)
os.makedirs(a.out, exist_ok=True)
tensors, rows, targets, other_diff = {}, [], set(), []
for k in sorted(M):
    if k not in B or not k.endswith(".weight"):
        continue
    wb = B[k].get_tensor(k)
    if wb.ndim != 2:
        if not torch.equal(wb, M[k].get_tensor(k)): other_diff.append(k)
        continue
    wm = M[k].get_tensor(k)
    if torch.equal(wb, wm):
        continue
    d = (wm.to(dev, torch.float32) - wb.to(dev, torch.float32))
    U, S, Vh = torch.linalg.svd(d, full_matrices=False)
    r = a.rank
    lb = (U[:, :r] * S[:r]).contiguous().cpu()          # out x r
    la = Vh[:r, :].contiguous().cpu()                   # r x in
    mod = k[:-len(".weight")]
    tensors[f"base_model.model.{mod}.lora_A.weight"] = la
    tensors[f"base_model.model.{mod}.lora_B.weight"] = lb
    targets.add(mod.split(".")[-1])
    tot = float((S ** 2).sum()); kept = float((S[:r] ** 2).sum())
    rows.append({"module": mod, "shape": "x".join(map(str, d.shape)), "dW_norm": round(tot ** 0.5, 6),
                 "rel_edit": round(tot ** 0.5 / float(wb.to(dev, torch.float32).norm()), 6),
                 "kept_energy": round(kept / tot, 8), "resid_rel": round(((tot - kept) / tot) ** 0.5, 6),
                 "s1": round(float(S[0]), 6), "s_r": round(float(S[r - 1]), 6), "s_r_plus_1": round(float(S[r]), 6)})
save_file(tensors, os.path.join(a.out, "adapter_model.safetensors"))
cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": a.base_name, "r": a.rank, "lora_alpha": a.rank,
       "lora_dropout": 0.0, "bias": "none", "target_modules": sorted(targets), "fan_in_fan_out": False, "inference_mode": True,
       "init_lora_weights": True, "rank_pattern": {}, "alpha_pattern": {}, "use_rslora": False, "use_dora": False, "modules_to_save": None}
json.dump(cfg, open(os.path.join(a.out, "adapter_config.json"), "w"), indent=1)
with open(os.path.join(a.out, "extract_report.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ke = [r["kept_energy"] for r in rows]; rr = [r["resid_rel"] for r in rows]
print(f"{len(rows)} edited matrices -> rank-{a.rank} adapter; target modules {sorted(targets)}")
print(f"kept energy: min {min(ke):.6f} median {sorted(ke)[len(ke)//2]:.6f}; residual/edit: median {sorted(rr)[len(rr)//2]:.4f} max {max(rr):.4f}")
print(f"non-2D tensors that differ: {other_diff[:5]} ({len(other_diff)}); keys only in merged: {len(set(M)-set(B))}; only in base: {len(set(B)-set(M))}")
