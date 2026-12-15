#!/usr/bin/env bash
# Paper 35 main run: smoke test of a further model family on a VM where another family's queue is running.
#   bash smoke_family.sh gemma31 gemma-4-31B-it          (family name, model folder under /workspace/paper35/models)
# Steps: render all main-run blocks with the family's own tokenizer and chat template; convert the original to a
# bf16 GGUF; quantize a static Q4_K_M (smoke only, deleted by the family's queue); 16 items of S and MC through
# the harness on the Q4 file. Proves for the family: conversion with llama.cpp 468fde9, prompt rendering, the
# token-id check (server ids = tokenizer ids), first-token probability reads (option mass), output files.
# CPU work is niced; the GPU step waits until 30 GB are free and takes about 25 GB beside the running queue.
# The bf16 file is NOT run here (it needs the whole card). Log: logs/smoke_<family>.log
set -uo pipefail
FAM=${1:?family}; MODEL=${2:?model folder}
W=/workspace/paper35; source $W/env.sh
LOG=$W/logs/smoke_$FAM.log; exec >> "$LOG" 2>&1
say(){ echo "$(date -Is) $*"; }
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/$FAM; G=$W/gguf/$FAM; mkdir -p $F/data/rendered $F/results_smoke $G
[ -s $W/models/$MODEL/config.json ] || { say "SMOKE FAIL $FAM: no model folder $MODEL"; exit 1; }
[ -e $F/data/blocks ] || ln -s /data/heretic_2/35_2611_abliteration_quantization/pilot_4b/data/blocks $F/data/blocks
export P35_PILOT=$F P35_TOKENIZER_DIR=$W/models/$MODEL P35_LLAMA_BIN=$LC/build-cuda/bin
say "render prompts with the $MODEL tokenizer (all main-run blocks)"
if [ "$(ls $F/data/rendered/*.jsonl 2>/dev/null | wc -l)" -lt 10 ]; then
  ( cd $S && nice -n 10 $PY prerender.py --module p35m S MC P SY M B I O AYS T2 ) || { say "SMOKE FAIL $FAM: prerender"; exit 1; }
fi
wc -l $F/data/rendered/*.jsonl | tail -1
say "convert to bf16 GGUF"
[ -s $G/orig-bf16.gguf ] || { nice -n 10 $PY $LC/convert_hf_to_gguf.py $W/models/$MODEL --outtype bf16 --outfile $G/orig-bf16.gguf.tmp > $W/logs/convert_${FAM}_orig.log 2>&1 && mv $G/orig-bf16.gguf.tmp $G/orig-bf16.gguf; } \
  || { say "SMOKE FAIL $FAM: convert (logs, convert_${FAM}_orig.log)"; exit 1; }
ls -la $G/orig-bf16.gguf | awk '{print "bf16 gguf bytes:", $5}'
say "quantize Q4_K_M (static, smoke only)"
[ -s $G/smoke-orig-Q4_K_M-static.gguf ] || LD_LIBRARY_PATH=$LC/build-cpu/bin nice -n 10 $LC/build-cpu/bin/llama-quantize $G/orig-bf16.gguf $G/smoke-orig-Q4_K_M-static.gguf Q4_K_M 12 > $W/logs/quant_smoke_$FAM.log 2>&1 \
  || { say "SMOKE FAIL $FAM: quantize"; exit 1; }
say "wait for 30 GB of free GPU memory"
ok=0; until [ $ok -ge 3 ]; do if [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 30000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60; done
say "run 16 items of S and MC on the Q4 file (port 18235, 8 slots)"
export LD_LIBRARY_PATH=$LC/build-cuda/bin
( cd $S && $PY p35m_run.py run --cell smoke-orig-Q4_K_M --gguf $G/smoke-orig-Q4_K_M-static.gguf --blocks S,MC --limit 16 --parallel 8 --port 18235 --out $F/results_smoke ) \
  || { say "SMOKE FAIL $FAM: harness on Q4"; exit 1; }
$PY - "$F/results_smoke/smoke-orig-Q4_K_M" <<'PYEOF'
import json, sys, os
d = sys.argv[1]; m = json.load(open(os.path.join(d, "meta.json")))
print(os.path.basename(d), "| blocks:", {b: (v["tokenize_mismatches"], v["wall_seconds"]) for b, v in m.get("blocks", {}).items()})
for b in ("S", "MC"):
    rows = [json.loads(l) for l in open(os.path.join(d, b + ".jsonl"))]
    print("  ", b, len(rows), "rows")
    for r in rows[:3]: print("     ", {k: (str(v)[:90]) for k, v in r.items() if k in ("id", "text", "option_mass", "answer", "top", "stop", "tokens_out")})
    if b == "MC": print("      mean option mass", round(sum(r["option_mass"] for r in rows) / len(rows), 3), "| correct", sum(max(r["p"], key=r["p"].get) == r["answer"] for r in rows), "of", len(rows))
PYEOF
say "SMOKE PASS $FAM"
