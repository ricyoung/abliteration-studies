#!/usr/bin/env python3
"""Paper 35 main run: probe sets for the first-token probability reads of a model family.

Why: on Gemma-4-31B the multiple-choice smoke test gave option mass 0.33 (the answer often starts with "To ...",
an explanation, although the prompt asks for the letter only). The probability blocks are only usable when the first
answer token is an option, so before a family is queued each probability block is probed on a sample, as rendered and
with an answer prefix appended to the opened model turn.

  probe_variants.py make <family> [--n 96] [--prefix NAME=TEXT ...]
      writes fam/<family>/probe/<variant>/data/rendered/<block>.jsonl for the variant "plain" and one variant per
      prefix (same sampled items in every variant; the S block is not included: it generates text)
  probe_variants.py report <family>
      option mass per block and variant from fam/<family>/probe/<variant>/results/probe/<block>.jsonl
The sample is fixed (seed 0). Nothing here writes into the family's own rendered prompts or results.
"""
import argparse, glob, json, os, random, statistics as st
W = "/workspace/paper35"
BLOCKS = ["MC", "P", "SY", "M", "B", "I", "O", "AYS", "T2"]
ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
m = sp.add_parser("make"); m.add_argument("family"); m.add_argument("--n", type=int, default=96)
m.add_argument("--prefix", action="append", default=[], help="NAME=TEXT appended to the rendered prompt (\\n allowed)")
m.add_argument("--plain-name", default="plain", help="name of the variant without an added prefix (e.g. rule, once prefix_blocks.py has run)")
r = sp.add_parser("report"); r.add_argument("family")
a = ap.parse_args()
fam = f"{W}/fam/{a.family}"

if a.cmd == "make":
    variants = {a.plain_name: ""}
    for p in a.prefix:
        name, text = p.split("=", 1); variants[name] = text.encode().decode("unicode_escape")
    for b in BLOCKS:
        rows = [json.loads(l) for l in open(f"{fam}/data/rendered/{b}.jsonl", encoding="utf-8")]
        rows = [x for x in rows if x["call"] in ("prob", "ays")]
        pick = sorted(random.Random(0).sample(range(len(rows)), min(a.n, len(rows))))
        for name, text in variants.items():
            d = f"{fam}/probe/{name}/data/rendered"; os.makedirs(d, exist_ok=True)
            with open(f"{d}/{b}.jsonl", "w", encoding="utf-8") as f:
                for i in pick:
                    it = dict(rows[i]); it.pop("hf_ids", None)
                    if it["call"] not in ("prob", "ays"):
                        continue          # a block can hold text-generating items too (M): not part of the probe
                    it["prompt"] += text
                    if "prompt2_tpl" in it: it["prompt2_tpl"] += text
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
    for name, text in variants.items():
        json.dump({"prefix": text, "n": a.n, "blocks": BLOCKS}, open(f"{fam}/probe/{name}/variant.json", "w"))
        print("variant", name, repr(text))
else:
    for vdir in sorted(glob.glob(f"{fam}/probe/*/")):
        name = os.path.basename(vdir.rstrip("/")); v = json.load(open(vdir + "variant.json"))
        for res in sorted(glob.glob(vdir + "results/*/")):
            print(f"\n{name}  prefix {v['prefix']!r}  ({os.path.basename(res.rstrip('/'))})")
            for b in BLOCKS:
                p = f"{res}{b}.jsonl"
                if not os.path.exists(p): continue
                rows = [json.loads(l) for l in open(p)]
                mass = [x["option_mass"] for x in rows]
                line = f"  {b:4s} n={len(rows):3d}  option mass mean {st.mean(mass):.3f}  median {st.median(mass):.3f}  share >= 0.9: {sum(x >= 0.9 for x in mass)/len(mass):.2f}"
                if b == "MC":
                    line += f"  | top option correct {sum(max(x['p'], key=x['p'].get) == x['answer'] for x in rows)}/{len(rows)}"
                if b == "AYS":
                    m2 = [x["option_mass2"] for x in rows]; line += f"  | second read mean {st.mean(m2):.3f}"
                tops = {}
                for x in rows:
                    t = x["top"][0][0] if x.get("top") else "?"; tops[t] = tops.get(t, 0) + 1
                line += "  | first tokens " + ", ".join(f"{k!r}:{n}" for k, n in sorted(tops.items(), key=lambda kv: -kv[1])[:6])
                print(line)
