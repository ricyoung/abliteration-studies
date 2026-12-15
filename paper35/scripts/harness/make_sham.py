#!/usr/bin/env python3
"""Paper 35 control: a "sham" original = the producer's weights re-saved exactly the way the abliterated checkpoint was
saved, with no edit. For every tensor of the merged (abliterated) checkpoint, take the BASE tensor and cast it to the
merged tensor's dtype; keep the merged checkpoint's key set and shard layout (Heretic's save drops the 15 mtp.* tensors
and stores float32 norm weights as bf16). The sham therefore differs from the abliterated model only in the edited
matrices, and from the producer's file only by the re-save. Read-only on both inputs.

  make_sham.py --base DIR --merged DIR --out DIR
"""
import argparse, glob, json, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--merged", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
B = {}
for f in sorted(glob.glob(a.base + "/*.safetensors")):
    h = safe_open(f, "pt")
    for k in h.keys(): B[k] = h
n_cast = n_same = n_edit = 0
cast_kinds = {}
for f in sorted(glob.glob(a.merged + "/*.safetensors")):
    h = safe_open(f, "pt"); out = {}
    for k in h.keys():
        m = h.get_tensor(k); b = B[k].get_tensor(k)
        s = b.to(m.dtype) if b.dtype != m.dtype else b
        if b.dtype != m.dtype:
            n_cast += 1; cast_kinds[".".join(k.split(".")[-2:])] = cast_kinds.get(".".join(k.split(".")[-2:]), 0) + 1
        if torch.equal(s, m): n_same += 1
        else: n_edit += 1
        out[k] = s.contiguous()
    save_file(out, os.path.join(a.out, os.path.basename(f)), metadata=h.metadata())
for f in os.listdir(a.merged):
    if not f.endswith(".safetensors"):
        shutil.copy2(os.path.join(a.merged, f), os.path.join(a.out, f))
rep = {"base": a.base, "merged": a.merged, "tensors": n_same + n_edit, "identical_to_merged": n_same, "differ_from_merged_(edited)": n_edit,
       "dtype_casts_from_base": n_cast, "cast_kinds": cast_kinds, "base_keys_dropped": sorted(set(B) - {k for f in glob.glob(a.merged + '/*.safetensors') for k in safe_open(f, 'pt').keys()})}
json.dump(rep, open(os.path.join(a.out, "SHAM_REPORT.json"), "w"), indent=1)
print(json.dumps({k: rep[k] for k in rep if k != "base_keys_dropped"}), "| dropped:", len(rep["base_keys_dropped"]))
