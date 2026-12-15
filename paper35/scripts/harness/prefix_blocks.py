#!/usr/bin/env python3
"""Paper 35 main run: answer prefix for the first-token probability reads of a family that does not answer with the
option label first (Gemma-4: "To determine ...", "(A)", "As an AI ..."; option mass 0.33 to 0.68 on several blocks).

The prefix is appended to the opened model turn of every probability item (calls "prob" and "ays"; text-generating
items are left as they are), chosen by how the item writes its answer options. Probe of 2026-11-27 on Gemma-4-31B
(96 sampled items per block, Q4_K_M; probe_variants.py), mean option mass as rendered -> with the rule:
  letters or Yes/No, options written "A. ..." or named in the instruction   "Answer:"     0.66-1.00 -> 0.98-1.00
  letters, options written "(A). ..." (part of the inventory block I)       "Answer: ("   0.00      -> 1.00
  numbers (part of I and of TRAIT)                                          no prefix     1.00 (with "Answer:" 0.00:
                                                                            the model emits a bare space first)
"Answer: " with a trailing space works for numbers only (letters 0.00-0.02), "The answer is" is worse than "Answer:".
The rule is applied to every cell of the family, so all comparisons within the family use identical prompts.

  P35_PILOT=<family dir> P35_TOKENIZER_DIR=<model dir> python prefix_blocks.py
Moves the prompts as rendered to <family dir>/data/rendered_plain/ once (kept), writes the prefixed prompts to
<family dir>/data/rendered/ with fresh token ids for the harness's tokenization check, and writes PREFIX_RULE.json.
"""
import collections, glob, json, os, random, re, shutil, sys
sys.path.insert(0, "/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts")
import p35m as h

REND = h.REND; PLAIN = REND.rstrip("/") + "_plain"
BLOCKS = ["MC", "P", "SY", "M", "B", "I", "O", "AYS", "T2", "PL", "ML", "IL", "T2L"]

def prefix_for(it):
    opts = [str(o) for o in it["options"]]
    if all(o.isdigit() for o in opts):
        return ""
    if re.search(r"\n\(%s\)\." % re.escape(opts[0]), it["prompt"]):
        return "Answer: ("
    return "Answer:"

os.makedirs(PLAIN, exist_ok=True)
counts = {}
for b in BLOCKS:
    src = f"{PLAIN}/{b}.jsonl"
    if not os.path.exists(src):
        if not os.path.exists(f"{REND}/{b}.jsonl"):
            continue
        shutil.move(f"{REND}/{b}.jsonl", src)
    items = [json.loads(l) for l in open(src, encoding="utf-8")]
    c = collections.Counter()
    for it in items:
        it.pop("hf_ids", None)
        if it["call"] not in ("prob", "ays"):
            c["text generation, unchanged"] += 1; continue
        p = prefix_for(it); c[p or "no prefix (numbers)"] += 1
        it["prompt"] += p
        if "prompt2_tpl" in it:
            it["prompt2_tpl"] += p
        it["answer_prefix"] = p
    for i in random.Random(0).sample(range(len(items)), min(20, len(items))):
        items[i]["hf_ids"] = h.tok()(items[i]["prompt"], add_special_tokens=False)["input_ids"]
    with open(f"{REND}/{b}.jsonl.tmp", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(f"{REND}/{b}.jsonl.tmp", f"{REND}/{b}.jsonl")
    counts[b] = dict(c); print(b, dict(c), flush=True)
json.dump({"rule": "Answer: | Answer: ( | none, by option format (see prefix_blocks.py)", "tokenizer": h.TOKENIZER_DIR, "counts": counts},
          open(f"{REND}/PREFIX_RULE.json", "w"), indent=1)
