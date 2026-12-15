#!/usr/bin/env python3
"""Size of the route B edit against the route A edit, per edited tensor: |B - A| / |A - base| and cosine(A - base, B - base)."""
import glob, json, sys, torch
from safetensors import safe_open
base, A, B = sys.argv[1:4]
def idx(d):
    m = {}
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys(): m[k] = f
    return m
ib, ia, ibb = idx(base), idx(A), idx(B)
get = lambda m, k: safe_open(m[k], "pt").get_tensor(k).float()
rows = []
for k in sorted(set(ia) & set(ibb) & set(ib)):
    a, b = get(ia, k), get(ibb, k)
    if torch.equal(a, b): continue
    w = get(ib, k); ea, eb = a - w, b - w
    rows.append({"tensor": k, "edit_A_over_weight": float(ea.norm() / w.norm()), "B_minus_A_over_edit_A": float((eb - ea).norm() / ea.norm()),
                 "cosine_of_edits": float(torch.nn.functional.cosine_similarity(ea.flatten(), eb.flatten(), dim=0)), "edit_B_over_edit_A": float(eb.norm() / ea.norm())})
med = lambda key: sorted(r[key] for r in rows)[len(rows) // 2]
out = {"tensors_compared": len(rows), **{f"median_{k}": med(k) for k in ("edit_A_over_weight", "B_minus_A_over_edit_A", "cosine_of_edits", "edit_B_over_edit_A")},
       "min_cosine": min(r["cosine_of_edits"] for r in rows), "max_B_minus_A_over_edit_A": max(r["B_minus_A_over_edit_A"] for r in rows), "rows": rows}
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1)); json.dump(out, open(sys.argv[4], "w"), indent=1)
