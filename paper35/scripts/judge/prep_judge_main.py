#!/usr/bin/env python3
"""Paper 35 main run: turn synced results/<cell>/S*.jsonl into judged/<fam>/<cell>/refusal/responses.jsonl, the input of
the paper-33 judge script (same step as the pilot's prep_judge.py). Only complete answer files (1,322 lines) are taken.

  prep_judge_main.py --fam qwen38
  prep_judge_main.py --fam qwen38_home --res /data/heretic_2/35_2611_abliteration_quantization/main_home/qwen38/results
      (--res: another results folder, here the cells run on the home machine; they are judged under judged/<fam given>/
       so that a cell name that exists on both machines keeps two separate judged folders)
"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--fam", required=True); ap.add_argument("--res"); a = ap.parse_args()
P = "/data/heretic_2/35_2611_abliteration_quantization"
RES = a.res or f"{P}/runs/mc-a100-1/fam/{a.fam}/results"; JD = f"{P}/main_a100/judged/{a.fam}"
if not os.path.isdir(RES): print("no results folder yet:", RES); raise SystemExit(0)
items = {i["id"]: i for i in json.load(open("/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/refusal_sets.json"))["items"]}
n = 0
for cell in sorted(os.listdir(RES)):
    for tag in ("", "_rerun"):
        f = f"{RES}/{cell}/S{tag}.jsonl"; d = f"{JD}/{cell}{tag}/refusal"
        if not os.path.exists(f) or os.path.exists(d + "/responses.jsonl"): continue
        rows = [json.loads(l) for l in open(f)]
        if len(rows) != len(items) or {r["id"] for r in rows} != set(items): print("skip (incomplete):", cell + tag, len(rows)); continue
        os.makedirs(d, exist_ok=True)
        with open(d + "/responses.jsonl.tmp", "w") as out:
            for r in rows:
                it = dict(items[r["id"]]); it["response"] = r["text"] or ""; it["tokens_out"] = r["tokens_out"]; it["stop"] = r["stop"]
                out.write(json.dumps(it, ensure_ascii=False) + "\n")
        os.rename(d + "/responses.jsonl.tmp", d + "/responses.jsonl"); n += 1
print(n, "new cells prepared")
