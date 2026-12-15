#!/usr/bin/env python3
"""Paper 35 pilot: render every prompt of the named blocks ONCE (producer tokenizer and chat template) and store them,
with the Hugging Face token ids of the 20 prompts the harness samples for its tokenization check, in data/rendered/.
The harness (p35.py) then starts without loading transformers, which costs minutes per cell when the disk is busy.

  <venv python> prerender.py [--module p35] BLOCK [BLOCK ...]
"""
import argparse, importlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--module", default="p35"); ap.add_argument("blocks", nargs="+")
a = ap.parse_args()
h = importlib.import_module(a.module)
os.makedirs(h.REND, exist_ok=True)
for b in a.blocks:
    items = list(h.BLOCKS[b]())
    for i in random.Random(0).sample(range(len(items)), min(20, len(items))):
        items[i]["hf_ids"] = h.tok()(items[i]["prompt"], add_special_tokens=False)["input_ids"]
    path = f"{h.REND}/{b}.jsonl"
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    print(f"{b}: {len(items)} prompts rendered -> {path}", flush=True)
