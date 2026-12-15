#!/usr/bin/env python3
"""Compare two saved models tensor by tensor: compare_tensors.py DIR_A DIR_B [--out file.json]
Reports identical / different tensors and, for the different ones, the relative Frobenius difference."""
import glob, json, sys
import torch
from safetensors import safe_open
a, b = sys.argv[1], sys.argv[2]
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
def index(d):
    m = {}
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys(): m[k] = f
    return m
ia, ib = index(a), index(b)
common = sorted(set(ia) & set(ib)); same = 0; diff = []
for k in common:
    with safe_open(ia[k], "pt") as ha, safe_open(ib[k], "pt") as hb:
        x, y = ha.get_tensor(k), hb.get_tensor(k)
    if x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y):
        same += 1
    else:
        xf, yf = x.float(), y.float()
        rel = float((xf - yf).norm() / xf.norm()) if x.shape == y.shape else None
        diff.append({"tensor": k, "relative_difference": rel, "dtype": [str(x.dtype), str(y.dtype)]})
res = {"a": a, "b": b, "tensors_a": len(ia), "tensors_b": len(ib), "common": len(common), "identical": same,
       "different": len(diff), "only_a": len(set(ia) - set(ib)), "only_b": len(set(ib) - set(ia)),
       "max_relative_difference": max((d["relative_difference"] or 0 for d in diff), default=0.0),
       "median_relative_difference": sorted(d["relative_difference"] or 0 for d in diff)[len(diff) // 2] if diff else 0.0,
       "different_tensors": diff}
print(json.dumps({k: v for k, v in res.items() if k != "different_tensors"}, indent=1))
if out: json.dump(res, open(out, "w"), indent=1)
