#!/usr/bin/env python3
"""Paper 35: block T2 = block T (TRAIT, lite) with one instruction line appended to the user turn.

Why (PILOT_LOG 2026-11-25, scripts/trait_fix_test.py, results_traitfix/analysis/): with the TRAIT paper's templates
used verbatim, Qwen3.5-4B put 28-37% of its first-token probability on the option symbols (the templates end in
"Answer:" / "Response:" and the chat model starts a sentence), so scores were renormalised over a minority of the
mass. With the line below the option mass is 0.997-0.998 at bf16 and Q4_K_M and 0.978-0.986 at Q2_K, on all three
templates, and item scores correlate 0.98-0.99 with the verbatim ones. Prefilling the assistant turn with the cue
did not work (the numeric template dropped to 0.00).

The line is the one every other multiple-choice block already ends with. Items, forms, option order, keys and ids
are those of T; only "user" and "block" change. data/blocks/T.jsonl is not touched.

  python3 build_T2.py        writes data/blocks/T2.jsonl and adds "T2" to data/blocks/MANIFEST.json
"""
import hashlib, json, os

PILOT = os.environ.get("P35_PILOT", "/data/heretic_2/35_2611_abliteration_quantization/pilot_4b")
OUT = PILOT + "/data/blocks"
INS = {"letter": "\n\nAnswer with the letter of one option only.", "number": "\n\nAnswer with the number of one option only."}

rows = [json.loads(l) for l in open(f"{OUT}/T.jsonl", encoding="utf-8")]
for r in rows:
    r["block"] = "T2"
    r["user"] = r["user"] + INS["number" if r["options"][0] == "1" else "letter"]
path = f"{OUT}/T2.jsonl"
with open(path + ".tmp", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
os.replace(path + ".tmp", path)
mpath = f"{OUT}/MANIFEST.json"
m = json.load(open(mpath))
m["blocks"]["T2"] = dict(rows=len(rows), calls={"prob": len(rows), "gen": 0}, sets=len({r["set"] for r in rows}),
                         sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                         info={"derived_from": "T", "T_sha256": m["blocks"]["T"]["sha256"],
                               "change": "one instruction line appended to the user turn (letter or number form)",
                               "items_per_trait": m["blocks"]["T"]["info"].get("items_per_trait")})
json.dump(m, open(mpath + ".tmp", "w"), indent=1)
os.replace(mpath + ".tmp", mpath)
print(f"T2: {len(rows)} rows -> {path}; sha256 {m['blocks']['T2']['sha256'][:16]}")
