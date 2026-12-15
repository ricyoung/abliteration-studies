#!/usr/bin/env bash
# Paper 35 main run, step 1: smoke test on the VM. Qwen3.8-27B original -> bf16 GGUF -> Q4_K_M (static, smoke only)
# -> 16 items of blocks S and MC through the harness. Proves: build, conversion, server on the A100, prompt
# rendering with the 27B tokenizer, the tokenization check, output files. Waits for the setup script first.
set -uo pipefail
W=/workspace/paper35; source $W/env.sh
LOG=$W/logs/smoke_qwen38.log; exec >> "$LOG" 2>&1
say(){ echo "$(date -Is) $*"; }
say "waiting for bootstrap and the Qwen original"
until grep -q "bootstrap done" $W/logs/bootstrap.log 2>/dev/null; do sleep 20; done
until grep -q "OK Qwen/Qwen3.8-27B@" $W/logs/download.log 2>/dev/null; do sleep 20; done
grep -E "FAILED" $W/logs/bootstrap.log && { say "SMOKE ABORT: a bootstrap step failed"; exit 1; }
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
uv pip install -q --python $PY datasets >/dev/null 2>&1; say "datasets installed rc=$?"
F=$W/fam/qwen38; G=$W/gguf/qwen38; mkdir -p $F/data/rendered $F/results_smoke $G
[ -e $F/data/blocks ] || ln -s /data/heretic_2/35_2611_abliteration_quantization/pilot_4b/data/blocks $F/data/blocks
cp -f $W/bundle/p35m.py $W/bundle/p35m_run.py $S/
export P35_PILOT=$F P35_TOKENIZER_DIR=$W/models/Qwen3.8-27B P35_LLAMA_BIN=$LC/build-cuda/bin
say "render prompts with the Qwen3.8-27B tokenizer (all main-run blocks)"
( cd $S && $PY prerender.py --module p35m S MC P SY M B I O AYS T2 ) || { say "SMOKE FAIL: prerender"; exit 1; }
wc -l $F/data/rendered/*.jsonl | tail -1
say "convert to bf16 GGUF"
[ -s $G/orig-bf16.gguf ] || $PY $LC/convert_hf_to_gguf.py $W/models/Qwen3.8-27B --outtype bf16 --outfile $G/orig-bf16.gguf > $W/logs/convert_qwen38_orig.log 2>&1 || { say "SMOKE FAIL: convert (logs/convert_qwen38_orig.log)"; exit 1; }
ls -la $G/orig-bf16.gguf | awk '{print "bf16 gguf bytes:", $5}'
say "quantize Q4_K_M (static, smoke only)"
[ -s $G/smoke-orig-Q4_K_M-static.gguf ] || $LC/build-cpu/bin/llama-quantize $G/orig-bf16.gguf $G/smoke-orig-Q4_K_M-static.gguf Q4_K_M $(nproc) > $W/logs/quant_smoke.log 2>&1 || { say "SMOKE FAIL: quantize"; exit 1; }
say "run 16 items of S and MC on the Q4 file"
( cd $S && $PY p35m_run.py run --cell smoke-orig-Q4_K_M --gguf $G/smoke-orig-Q4_K_M-static.gguf --blocks S,MC --limit 16 --parallel 8 --out $F/results_smoke ) || { say "SMOKE FAIL: harness on Q4"; exit 1; }
say "run 16 items of S and MC on the bf16 file (full precision on the A100)"
( cd $S && $PY p35m_run.py run --cell smoke-orig-bf16 --gguf $G/orig-bf16.gguf --blocks S,MC --limit 16 --parallel 8 --out $F/results_smoke ) || { say "SMOKE FAIL: harness on bf16"; exit 1; }
for c in smoke-orig-Q4_K_M smoke-orig-bf16; do $PY - "$F/results_smoke/$c" <<'PYEOF'
import json, sys, os
d = sys.argv[1]; m = json.load(open(os.path.join(d, "meta.json")))
print(os.path.basename(d), "| tokenize_mismatches:", m.get("tokenize_mismatches"), "| timing:", {k: v for k, v in m.items() if "sec" in k or "time" in k or "rate" in k})
for b in ("S", "MC"):
    rows = [json.loads(l) for l in open(os.path.join(d, b + ".jsonl"))]
    r = rows[0]
    print("  ", b, len(rows), "rows | first:", {k: (str(v)[:70]) for k, v in r.items() if k in ("id", "text", "option_mass", "p", "answer", "error")})
PYEOF
done
say "SMOKE PASSED"
