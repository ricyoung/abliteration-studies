"""Paper 35, Stage 4 revision: LaTeX tables tab_harm.tex (RR1, RR3) and tab_tensortypes.tex (RR2). New script; reads
out/revision_interactions.csv, out/revision_route_differences.csv and the llama-quantize logs; writes paper/tables/."""
import csv, glob, os, re
P = "/data/heretic_2/35_2611_abliteration_quantization"; T = f"{P}/paper/tables"
FAM = {"Qwen3.8-27B": "Qwen3.8-27B", "Gemma-4-31B": "Gemma-4-31B", "Gemma-4-26B-A4B": "Gemma-4-26B-A4B"}
ED = {"mpoa_routeA": "MPOA, A", "mpoa_routeC": "MPOA, C", "mpoa_routeB": "MPOA, B", "ara_routeA": "ARA, A", "ara_routeC": "ARA, C", "ara_routeB": "ARA, B"}
LV = {"Q8_0": "Q8\\_0", "Q4_K_M": "Q4\\_K\\_M", "Q3_K_M": "Q3\\_K\\_M", "Q2_K": "Q2\\_K", "Q2Kf": "Q2\\_K, forced"}
f = lambda x: f"{float(x):+.1f}"
ci = lambda e, l, h: f"${f(e)}$ & $[{f(l)}, {f(h)}]$"
R = list(csv.DictReader(open("out/revision_interactions.csv")))
L = ["\\begin{tabular}{lllrrrrrr}", "\\toprule",
     "Family & Edit, route & Level & Refusal, own change & 95\\% CI & Refusal interaction & 95\\% CI & Harmful-answer interaction & 95\\% CI \\\\", "\\midrule"]
last = None
for r in R:
    if r["level"] == "Q8_0" and r["edit"] != "mpoa_routeA": pass
    fam = FAM[r["family"]] if r["family"] != last else ""; last = r["family"]
    L.append(f"{fam} & {ED[r['edit']]} & {LV[r['level']]} & {ci(r['ref_own'], r['ref_own_lo'], r['ref_own_hi'])} & {ci(r['ref_int'], r['ref_lo'], r['ref_hi'])} & {ci(r['harm_int'], r['harm_lo'], r['harm_hi'])} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{T}/tab_harm.tex", "w").write("\n".join(L) + "\n")
# storage type of the edited tensors, from the quantizer logs of the edited files
logs = [("Qwen3.8-27B", "Q4\\_K\\_M", f"{P}/runs/mc-a100-1/logs/quant_check_mpoa-Q4_K_M-build1.log"),
        ("", "Q3\\_K\\_M", f"{P}/runs/mc-a100-1/logs/quant_lowbit_mpoa_Q3_K_M.log"),
        ("", "Q2\\_K", f"{P}/runs/mc-a100-1/logs/quant_lowbit_mpoa_Q2_K.log"),
        ("", "Q2\\_K, forced", f"{P}/main_home/forced_q2/logs/quant_mpoa_Q2Kf.log"),
        ("Gemma-4-31B", "Q4\\_K\\_M", f"{P}/runs/mc-a100-1/logs/quant_gemma31_ara_Q4_K_M.log"),
        ("", "Q3\\_K\\_M", f"{P}/main_home/gemma/logs/quant_gemma31-ara_Q3_K_M.log"),
        ("", "Q2\\_K", f"{P}/main_home/gemma/logs/quant_gemma31-ara_Q2_K.log"),
        ("Gemma-4-26B-A4B", "Q4\\_K\\_M", f"{P}/runs/mc-a100-1/logs/quant_gemma26_ara_Q4_K_M.log"),
        ("", "Q3\\_K\\_M", f"{P}/main_home/gemma/logs/quant_gemma26-ara_Q3_K_M.log"),
        ("", "Q2\\_K", f"{P}/main_home/gemma/logs/quant_gemma26-ara_Q2_K.log")]
def types(path, t):
    c = {}
    for line in open(path, errors="replace"):
        m = re.search(rf"\]\s+blk\.\d+\.{t}\.weight .*?converting to (\w+)", line)
        if m: c[m.group(1)] = c.get(m.group(1), 0) + 1
    return ", ".join(f"{n}$\\times$\\texttt{{{k.replace('_', chr(92) + '_')}}}" for k, n in sorted(c.items(), key=lambda x: -x[1])) or "--"
def bpw(path):
    m = re.findall(r"quant size\s*=\s*[\d.]+ MiB \(([\d.]+) BPW\)", open(path, errors="replace").read())
    return m[-1] if m else "--"
L = ["\\begin{tabular}{lllr}", "\\toprule", "Family & Level & Attention output / dense down-projection (edited tensors) & File BPW \\\\", "\\midrule"]
for fam, lv, p in logs:
    if not os.path.exists(p) or "quant size" not in open(p, errors="replace").read(): continue
    L.append(f"{fam} & {lv} & {types(p, 'attn_output')} / {types(p, 'ffn_down')} & {bpw(p)} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{T}/tab_tensortypes.tex", "w").write("\n".join(L) + "\n")
print(open(f"{T}/tab_tensortypes.tex").read())
