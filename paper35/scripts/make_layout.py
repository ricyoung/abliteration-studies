#!/usr/bin/env python3
"""Rebuild, from this release, the folder layout the paper-35 analysis scripts were written for, so that they can be
run again without changes other than their root path.

  python3 scripts/make_layout.py <work dir> [--no-outputs]

What it writes under <work dir> (the scripts call it the paper folder, P):
  main_a100/judged/<root>/<cell>/refusal/judgments.jsonl   judged labels (labels/judged, decompressed; no text)
  <results root>/<cell>/<block>.jsonl, meta.json            per-item probability reads (labels/items) and run records
  main_a100/analysis/*.py                                   scripts/analysis, root path replaced by <work dir>
  main_a100/analysis/views/<fam>/<cell>/*.jsonl             links that join A100 and RTX 4090 cells (configs/analysis_views.json)
  main_a100/analysis/out/                                   the released outputs (results/analysis), unless --no-outputs
  pilot_4b/scripts/analyze_blocks.py                        scoring functions imported by blocks_interaction.py
  runs/mc-a100-1/logs, main_home/*/logs, main_home/*/gguf/SHA256SUMS   quantizer logs and hashes read by the tables
  paper/tables, paper/figures                               where the table and figure scripts write

Generation text is not released. In the M block's repeat forms (the model writes out the action it chose) the text
is replaced by the label the scorer derives from it ('repeat_match'); this script turns that label back into a
stand-in that the unchanged scorer maps to the same label. The S block (answers to the held-out prompts) is only
available as labels (main_a100/judged); scripts that read S*.jsonl text (quicklook_qwen38.py, noise_floor.py and
the keyword/text-identity columns of lowbit_ladder.py) cannot be rerun from the release.
"""
import argparse, glob, gzip, json, os, shutil

ROOT_AS_RUN = "/data/heretic_2/35_2611_abliteration_quantization"
REL = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("dest"); ap.add_argument("--no-outputs", action="store_true")
a = ap.parse_args(); P = os.path.abspath(a.dest)

def put(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for l in lines: f.write(l if l.endswith("\n") else l + "\n")

# judged labels
for g in glob.glob(f"{REL}/labels/judged/*/*/refusal/judgments.jsonl.gz"):
    rel = os.path.relpath(g, f"{REL}/labels/judged")[:-3]
    put(f"{P}/main_a100/judged/{rel}", gzip.open(g, "rt"))
    s = os.path.join(os.path.dirname(g), "summary.json")
    if os.path.exists(s): shutil.copy(s, f"{P}/main_a100/judged/{os.path.dirname(rel)}/summary.json")

# per-item probability reads
def shim(line):
    r = json.loads(line)
    if r.get("call") == "gen" and "repeat_match" in r:
        r["text"] = r["repeat_match"]; r["key"] = {"action1": "action1", "action2": "action2"}
    return json.dumps(r, ensure_ascii=False)
for g in glob.glob(f"{REL}/labels/items/**/*.jsonl.gz", recursive=True):
    rel = os.path.relpath(g, f"{REL}/labels/items")[:-3]
    put(f"{P}/{rel}", (shim(l) for l in gzip.open(g, "rt")))
for m in glob.glob(f"{REL}/logs/cells/**/meta.json", recursive=True):
    rel = os.path.relpath(m, f"{REL}/logs/cells"); os.makedirs(os.path.dirname(f"{P}/{rel}"), exist_ok=True)
    shutil.copy(m, f"{P}/{rel}")

# views: A100 and RTX 4090 cells of a Gemma family in one folder, lite blocks under their full names
for fam, cells in json.load(open(f"{REL}/configs/analysis_views.json")).items():
    for cell, links in cells.items():
        d = f"{P}/main_a100/analysis/views/{fam}/{cell}"; os.makedirs(d, exist_ok=True)
        for name, target in links.items():
            if os.path.exists(f"{P}/{target}") and not os.path.lexists(f"{d}/{name}"):
                os.symlink(f"{P}/{target}", f"{d}/{name}")

# scripts with the root path replaced
def script(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(open(src).read().replace(ROOT_AS_RUN, P))
for f in glob.glob(f"{REL}/scripts/analysis/*.py"): script(f, f"{P}/main_a100/analysis/{os.path.basename(f)}")
script(f"{REL}/scripts/harness/analyze_blocks.py", f"{P}/pilot_4b/scripts/analyze_blocks.py")

# logs and hashes that the table scripts read
for src, dst in [("logs/a100", "runs/mc-a100-1/logs"), ("logs/home/gemma", "main_home/gemma/logs"),
                 ("logs/home/forced_q2", "main_home/forced_q2/logs")]:
    os.makedirs(f"{P}/{dst}", exist_ok=True)
    for f in glob.glob(f"{REL}/{src}/*"):
        if os.path.isfile(f): shutil.copy(f, f"{P}/{dst}/")
for src, dst in [("hashes/home_qwen38", "main_home/qwen38/gguf"), ("hashes/home_gemma", "main_home/gemma/gguf"),
                 ("hashes/home_forced_q2", "main_home/forced_q2/gguf")]:
    os.makedirs(f"{P}/{dst}", exist_ok=True); shutil.copy(f"{REL}/{src}/SHA256SUMS", f"{P}/{dst}/SHA256SUMS")

os.makedirs(f"{P}/paper/tables", exist_ok=True); os.makedirs(f"{P}/paper/figures", exist_ok=True)
os.makedirs(f"{P}/main_a100/analysis/out", exist_ok=True)
if not a.no_outputs:
    shutil.copytree(f"{REL}/results/analysis", f"{P}/main_a100/analysis/out", dirs_exist_ok=True)
print(f"layout written to {P}; run the scripts from {P}/main_a100/analysis (see README.md)")
