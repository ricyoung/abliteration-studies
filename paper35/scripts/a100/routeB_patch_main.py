#!/usr/bin/env python3
"""Paper 35 main run, route B with matched parameters (same method as the pilot's routeB_patch.py, any model):
make two copies of a published reproduce.json for `heretic --reproduce`:
  A_repro/reproduce.json   unchanged method (full-precision loading): the re-derivation control on this machine
  B_bnb4/reproduce.json    quantization = bnb_4bit: same parameters, refusal directions computed on the 4-bit model,
                           edit merged into the full-precision weights
Both are set to SAVE a merged model locally. The published record says model_action = upload; this script refuses to
write a copy that is not model_action = save.

  routeB_patch_main.py --src .../reproduce/reproduce.json --model Qwen/Qwen3.8-27B --out DIR
"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
for name, quant in (("A_repro", "none"), ("B_bnb4", "bnb_4bit")):
    j = json.load(open(a.src)); s = j["settings"]
    # trial_index only names the trial the author picked; in --reproduce mode Heretic applies the recorded "parameters"
    # directly (heretic/src/heretic/main.py), so any index is accepted (Qwen MPOA 0, Qwen ARA 5, Gemma-4-31B ARA 8).
    assert s["model"] == a.model and s["quantization"] == "none" and j.get("parameters"), (s["model"], s["quantization"])
    s.update(model_action="save", export_strategy="merge", quantization=quant, ignore_mismatches=True, upload_reproducibility_information=None)
    assert s["model_action"] == "save"
    os.makedirs(f"{a.out}/{name}", exist_ok=True)
    json.dump(j, open(f"{a.out}/{name}/reproduce.json", "w"), indent=1)
    print(name, "| model", s["model"], s["model_commit"][:12], "| quantization", s["quantization"], "| model_action", s["model_action"], "| export", s["export_strategy"],
          "| batch", s["batch_size"], "| trial", s["trial_index"], "| modifiers", [m["plugin"].split(".")[-1] for m in s["modifiers"]])
