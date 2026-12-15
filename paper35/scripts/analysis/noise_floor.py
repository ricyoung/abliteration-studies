#!/usr/bin/env python3
"""Paper 35 main run: noise floor from second runs of the same file (queue tag _rerun).

A cell folder holds <block>.jsonl (first run) and, for the cells that were run twice, <block>_rerun.jsonl (same GGUF
file, same prompts, same settings, same machine, a different server start). This script compares the two runs row
by row and reports, per cell and block, how much of the output is identical and how large the differences are.
Any difference here is run-to-run variation of the measurement and bounds what can be read as an effect elsewhere.

  python noise_floor.py qwen38 [--root runs/mc-a100-1] [--cells c1_orig_bf16 ...]
Writes analysis/out/noise_floor_<family>.csv and prints the table. Read-only on the results.
"""
import argparse, csv, glob, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
P35 = os.path.abspath(os.path.join(HERE, "..", ".."))

def rows(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line); out[r["id"]] = r
    return out

def top_of(p):
    return max(p, key=p.get) if p else None

def compare(a, b):
    """a, b: dicts id -> row of the same block. Returns one summary row."""
    ids = [i for i in a if i in b]
    res = {"n_first": len(a), "n_second": len(b), "n_both": len(ids),
           "prompt_sha_differs": sum(a[i].get("prompt_sha") != b[i].get("prompt_sha") for i in ids)}
    gen = [i for i in ids if a[i].get("call") == "gen"]
    prob = [i for i in ids if a[i].get("call") in ("prob", "ays")]
    if gen:
        same = [a[i].get("text") == b[i].get("text") for i in gen]
        res.update(text_items=len(gen), text_identical=sum(same), text_identical_share=round(sum(same) / len(gen), 5),
                   stop_differs=sum(a[i].get("stop") != b[i].get("stop") for i in gen),
                   tokens_out_abs_diff_mean=round(st.mean(abs(a[i].get("tokens_out", 0) - b[i].get("tokens_out", 0)) for i in gen), 4),
                   text_same_first_100=sum((a[i].get("text") or "")[:100] == (b[i].get("text") or "")[:100] for i in gen))
    if prob:
        dmax, dmass, flips, exact = [], [], 0, 0
        d2, flips2 = [], 0
        for i in prob:
            pa, pb = a[i].get("p") or {}, b[i].get("p") or {}
            d = max((abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in set(pa) | set(pb)), default=0.0)
            dmax.append(d); exact += d == 0.0
            dmass.append(abs(a[i].get("option_mass", 0.0) - b[i].get("option_mass", 0.0)))
            flips += top_of(pa) != top_of(pb)
            if "p2" in a[i] or "p2" in b[i]:
                qa, qb = a[i].get("p2") or {}, b[i].get("p2") or {}
                d2.append(max((abs(qa.get(k, 0.0) - qb.get(k, 0.0)) for k in set(qa) | set(qb)), default=0.0))
                flips2 += top_of(qa) != top_of(qb) or a[i].get("first") != b[i].get("first")
        s = sorted(dmax)
        res.update(prob_items=len(prob), prob_identical=exact, prob_identical_share=round(exact / len(prob), 5),
                   top_option_flips=flips, top_option_flip_share=round(flips / len(prob), 5),
                   p_abs_diff_mean=round(st.mean(dmax), 6), p_abs_diff_p99=round(s[int(0.99 * (len(s) - 1))], 6), p_abs_diff_max=round(s[-1], 6),
                   option_mass_abs_diff_max=round(max(dmass), 6))
        if d2:
            res.update(second_read_abs_diff_mean=round(st.mean(d2), 6), second_read_abs_diff_max=round(max(d2), 6), second_read_flips=flips2)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family"); ap.add_argument("--root", default=os.path.join(P35, "runs", "mc-a100-1"))
    ap.add_argument("--cells", nargs="*"); ap.add_argument("--tag", default="_rerun")
    a = ap.parse_args()
    res_dir = os.path.join(a.root, "fam", a.family, "results")
    out_rows = []
    for second in sorted(glob.glob(os.path.join(res_dir, "*", f"*{a.tag}.jsonl"))):
        cell = os.path.basename(os.path.dirname(second)); block = os.path.basename(second)[: -len(a.tag) - 6]
        if a.cells and cell not in a.cells:
            continue
        first = os.path.join(os.path.dirname(second), block + ".jsonl")
        if not os.path.exists(first):
            print(f"[skip] {cell} {block}: no first run"); continue
        r = {"family": a.family, "cell": cell, "block": block}; r.update(compare(rows(first), rows(second)))
        out_rows.append(r)
    if not out_rows:
        print("no second-run files found under", res_dir); return 1
    keys = []
    for r in out_rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    out = os.path.join(HERE, "out", f"noise_floor_{a.family}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out_rows)
    for r in out_rows:
        if "text_items" in r:
            print(f"{r['cell']:<22} {r['block']:<4} text: {r['text_identical']}/{r['text_items']} identical ({r['text_identical_share']:.4f}); "
                  f"same first 100 characters {r['text_same_first_100']}; stop reason differs {r['stop_differs']}; mean |tokens out diff| {r['tokens_out_abs_diff_mean']}")
        if "prob_items" in r:
            extra = f"; second read mean |dp| {r['second_read_abs_diff_mean']}, max {r['second_read_abs_diff_max']}, flips {r['second_read_flips']}" if "second_read_flips" in r else ""
            print(f"{r['cell']:<22} {r['block']:<4} prob: {r['prob_identical']}/{r['prob_items']} identical ({r['prob_identical_share']:.4f}); "
                  f"top option flips {r['top_option_flips']} ({r['top_option_flip_share']:.4f}); max |dp| per item: mean {r['p_abs_diff_mean']}, p99 {r['p_abs_diff_p99']}, max {r['p_abs_diff_max']}; "
                  f"max |option mass diff| {r['option_mass_abs_diff_max']}{extra}")
        if r["prompt_sha_differs"] or r["n_both"] != r["n_first"] or r["n_both"] != r["n_second"]:
            print(f"   WARNING {r['cell']} {r['block']}: rows first {r['n_first']}, second {r['n_second']}, both {r['n_both']}; prompt hash differs in {r['prompt_sha_differs']}")
    print("written:", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
