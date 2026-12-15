#!/usr/bin/env python3
"""Paper 35 main run: do two GGUF files hold the same model? (decides whether a sham control needs its own cells)

Compares, tensor by tensor, name, shape, type and the sha256 of the data, and every metadata key outside general.*
(general.* holds names, the base-model link and the file type label; the harness sends rendered prompts, so the
chat template stored in the file is not used, but it is compared with the other tokenizer keys anyway).

  gguf_same_weights.py A.gguf B.gguf [--out report.json]
Exit code 0 = same tensors and same non-general metadata, 3 = different. Read-only; memory-mapped.
"""
import argparse, hashlib, json, sys
import numpy as np
sys.path.insert(0, "/workspace/paper35/llama.cpp/gguf-py")
from gguf import GGUFReader

ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out")
args = ap.parse_args()

def tensors(path):
    r = GGUFReader(path); out = {}
    for t in r.tensors:
        h = hashlib.sha256(memoryview(np.ascontiguousarray(t.data)).cast("B"))
        out[t.name] = (tuple(int(x) for x in t.shape), t.tensor_type.name, h.hexdigest())
    meta = {}
    for k, f in r.fields.items():
        if k.startswith("general.") or k.startswith("GGUF."):
            continue
        meta[k] = hashlib.sha256(b"".join(np.asarray(p).tobytes() for p in f.parts)).hexdigest()
    return out, meta

ta, ma = tensors(args.a); tb, mb = tensors(args.b)
only_a = sorted(set(ta) - set(tb)); only_b = sorted(set(tb) - set(ta))
differ = sorted(k for k in ta if k in tb and ta[k] != tb[k])
meta_differ = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
whole = lambda t: hashlib.sha256(json.dumps(sorted(t.items())).encode()).hexdigest()
rep = {"a": args.a, "b": args.b, "tensors_a": len(ta), "tensors_b": len(tb), "only_a": only_a[:40], "only_b": only_b[:40],
       "n_only_a": len(only_a), "n_only_b": len(only_b), "n_data_differ": len(differ), "data_differ": differ[:40],
       "metadata_differ": meta_differ, "tensor_set_sha256_a": whole(ta), "tensor_set_sha256_b": whole(tb),
       "same": not (only_a or only_b or differ or meta_differ)}
if args.out:
    json.dump(rep, open(args.out, "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k not in ("only_a", "only_b", "data_differ")})[:600])
sys.exit(0 if rep["same"] else 3)
