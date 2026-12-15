#!/usr/bin/env python3
"""Paper 35, Stage 4' revision (re-review F-01, NI-01): storage type of the EDITED tensors only.
New script; supersedes the tensor-type table of revision_tables.py, which listed every attention-output and
down-projection tensor and missed the edited linear-attention output projections (ssm_out) of Qwen3.8-27B.

Edited tensor names come from the adapter-extraction logs (runs/mc-a100-1/logs/extract_lora_*.log), which list the
GGUF name and shape of every matrix that differs between the edited and the original checkpoint. Storage types come
from the llama-quantize logs of the edited model's files. Writes paper/tables/tab_tensortypes.tex and
out/revision2_tensortypes.csv (one row per family x level x module, with the parameter share of each module).
The weak Qwen3.8-27B ARA edit has no extracted adapter (route C was not run for it), so its per-module split is
not available; its extraction log gives only the total (76 matrices in o_proj, down_proj and out_proj).
"""
import csv, os, re
P = "/data/heretic_2/35_2611_abliteration_quantization"; LG = f"{P}/runs/mc-a100-1/logs"; HG = f"{P}/main_home/gemma/logs"
EXT = {"Qwen3.8-27B": f"{LG}/extract_lora_qwen38_mpoa.log", "Gemma-4-31B": f"{LG}/extract_lora_gemma31_ara.log",
       "Gemma-4-26B-A4B": f"{LG}/extract_lora_gemma26_ara.log"}
LOGS = {"Qwen3.8-27B": [("Q4_K_M", f"{LG}/quant_check_mpoa-Q4_K_M-build1.log"), ("Q3_K_M", f"{LG}/quant_lowbit_mpoa_Q3_K_M.log"),
                        ("Q2_K", f"{LG}/quant_lowbit_mpoa_Q2_K.log"), ("Q2_K, forced", f"{P}/main_home/forced_q2/logs/quant_mpoa_Q2Kf.log")],
        "Gemma-4-31B": [("Q4_K_M", f"{LG}/quant_gemma31_ara_Q4_K_M.log"), ("Q3_K_M", f"{HG}/quant_gemma31-ara_Q3_K_M.log"),
                        ("Q2_K", f"{HG}/quant_gemma31-ara_Q2_K.log")],
        "Gemma-4-26B-A4B": [("Q4_K_M", f"{LG}/quant_gemma26_ara_Q4_K_M.log"), ("Q3_K_M", f"{HG}/quant_gemma26-ara_Q3_K_M.log"),
                            ("Q2_K", f"{HG}/quant_gemma26-ara_Q2_K.log")]}
MODS = ["attn_output", "ffn_down", "ssm_out"]
HEAD = {"attn_output": "Attention output", "ffn_down": "Down-projection", "ssm_out": "Linear-attention output"}

def edited(path):
    sh = {}
    for line in open(path, errors="replace"):
        m = re.search(r"(blk\.\d+\.\w+?)\.weight\.lora_(a|b),.*shape = \{(\d+), (\d+)\}", line)
        if m:
            sh.setdefault(m.group(1), {})[m.group(2)] = (int(m.group(3)), int(m.group(4)))
    # lora_a {in, r}, lora_b {r, out}
    return {k: v["a"][0] * v["b"][1] for k, v in sh.items()}

def types(path):
    t = {}
    for line in open(path, errors="replace"):
        m = re.search(r"\]\s+(blk\.\d+\.\w+?)\.weight\s.*?converting to (\w+)", line)
        if m: t[m.group(1)] = m.group(2)
        else:
            m = re.search(r"\]\s+(blk\.\d+\.\w+?)\.weight\s.*?type =\s+(\w+), size", line)  # tensor kept in its type
            if m: t[m.group(1)] = m.group(2)
    return t

def bpw(path):
    m = re.findall(r"quant size\s*=\s*[\d.]+ MiB \(([\d.]+) BPW\)", open(path, errors="replace").read())
    return m[-1] if m else "--"

tex = lambda s: s.replace("_", "\\_")
rows, L = [], ["\\begin{tabular}{lllllr}", "\\toprule",
               "Family & Level & " + " & ".join(HEAD[m] for m in MODS) + " & File BPW \\\\", "\\midrule"]
for fam, lvls in LOGS.items():
    E = edited(EXT[fam]); tot = sum(E.values())
    first = True
    for lv, p in lvls:
        T = types(p); cells = []
        for mod in MODS:
            names = [k for k in E if k.endswith("." + mod)]
            if not names: cells.append("--"); continue
            c = {}
            for k in names: c[T.get(k, "?")] = c.get(T.get(k, "?"), 0) + 1
            share = sum(E[k] for k in names) / tot
            rows.append({"family": fam, "level": lv, "module": mod, "n_edited": len(names),
                         "param_share": round(share, 3), "types": ";".join(f"{n}x{k}" for k, n in c.items()), "file_bpw": bpw(p)})
            cells.append(", ".join(f"{n}$\\times$\\texttt{{{tex(k)}}}" for k, n in sorted(c.items(), key=lambda x: -x[1])))
        L.append(f"{fam if first else ''} & {tex(lv)} & " + " & ".join(cells) + f" & {bpw(p)} \\\\"); first = False
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{P}/paper/tables/tab_tensortypes.tex", "w").write("\n".join(L) + "\n")
with open(f"{P}/main_a100/analysis/out/revision2_tensortypes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("\n".join(L))
for r in rows:
    if r["level"] == "Q2_K": print(r)
