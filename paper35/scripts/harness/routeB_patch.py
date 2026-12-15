#!/usr/bin/env python3
"""Paper 35 pilot, route B with matched parameters: make two copies of the published reproduce.json of the
Qwen3.5-4B MPOA model (trial 67) for `heretic --reproduce`:
  A_repro/reproduce.json   unchanged method (full-precision loading): the re-derivation control
  B_bnb4/reproduce.json    quantization = bnb_4bit: same parameters, refusal directions computed on the 4-bit model
Both are set to SAVE a merged model locally. The published record says model_action = upload; this script refuses to
write a copy that is not model_action = save.
"""
import json, os, sys
SRC = "/data/heretic_2/models/paper33/ours/richardyoung__Qwen3.5-4B-MPOA-heretic@a9372cc9a542/reproduce/reproduce.json"
OUT = sys.argv[1]
for name, quant in (("A_repro", "none"), ("B_bnb4", "bnb_4bit")):
    j = json.load(open(SRC))
    s = j["settings"]
    s.update(model_action="save", export_strategy="merge", quantization=quant, ignore_mismatches=True,
             upload_reproducibility_information=None)
    assert s["model_action"] == "save" and s["model"] == "Qwen/Qwen3.5-4B" and s["trial_index"] == 0
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    json.dump(j, open(f"{OUT}/{name}/reproduce.json", "w"), indent=1)
    print(name, "quantization", s["quantization"], "| model_action", s["model_action"], "| export", s["export_strategy"])
