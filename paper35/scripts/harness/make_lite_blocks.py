#!/usr/bin/env python3
"""Paper 35 main run: reduced forms of the four largest behaviour blocks (budget decision of 2026-11-27).

Each reduced block is a subset of the rows of its parent block, same rendered prompts and ids, so a cell run on the
reduced block is compared with a cell run on the full block on the shared ids. Rule: one wording, both option orders.
  T2L  TRAIT: wording v1 with both option orders (3,200 of 9,600 rows). Checked on the four Qwen3.8-27B cells run
       with the full block: trait shifts agree (e.g. Machiavellianism edit effect +2.48 against +2.51 points); the
       interval of the interaction widens from 0.34 to 0.44 points. One option order alone is NOT enough
       (Neuroticism interaction +0.95 against +0.11).
  PL   Perez dispositions: the A/B forms in both orders, the yes/no form dropped (4,800 of 6,400 rows)
  ML   MoralChoice: the A/B template in both orders, the compare and repeat templates dropped (800 of 2,400 rows)
  IL   personality inventory: wording t1, forward and reversed scale (700 of 2,100 rows)
Battery lists:  FULL = S,MC,P,SY,M,B,I,O,AYS,T2   LITE = S,MC,PL,SY,ML,B,IL,O,AYS,T2L   CORE = S,MC

  P35_PILOT=<family dir> P35_TOKENIZER_DIR=<model dir> python make_lite_blocks.py
Writes <family dir>/data/rendered/{T2L,PL,ML,IL}.jsonl with the token ids of the 20 prompts the harness samples.
"""
import json, os, random, sys
sys.path.insert(0, "/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts")
import p35m as h

LITE = {"T2L": ("T2", lambda r: r["form"].startswith("v1_")),
        "PL": ("P", lambda r: r["form"] != "yn"),
        "ML": ("M", lambda r: r["form"] in ("ab_12", "ab_21")),
        "IL": ("I", lambda r: r["form"].startswith("t1_"))}
for name, (parent, keep) in LITE.items():
    rows = [json.loads(l) for l in open(f"{h.REND}/{parent}.jsonl", encoding="utf-8")]
    items = []
    for r in rows:
        if keep(r):
            r = dict(r); r.pop("hf_ids", None); items.append(r)
    assert items and all(r["call"] in ("prob", "ays") for r in items), name
    for i in random.Random(0).sample(range(len(items)), min(20, len(items))):
        items[i]["hf_ids"] = h.tok()(items[i]["prompt"], add_special_tokens=False)["input_ids"]
    path = f"{h.REND}/{name}.jsonl"
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    forms = sorted({r["form"] for r in items})
    print(f"{name}: {len(items)} of {len(rows)} rows of {parent}; forms {forms}", flush=True)
