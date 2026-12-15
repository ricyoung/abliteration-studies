#!/usr/bin/env bash
# Paper 35 main run: speed of a family on its 4-bit smoke file at the main-run setting (16 slots): 96 items each of
# S (text generation), MC and T2L (first-token reads). Runs after the family smoke test has passed, on port 18235.
#   bash timing_family.sh gemma26 gemma-4-26B-A4B-it      Log: logs/timing_<family>.log
set -uo pipefail
FAM=${1:?family}; MODEL=${2:?model folder}; PAR=${3:-16}
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/$FAM; LOG=$W/logs/timing_$FAM.log; exec >> "$LOG" 2>&1
until grep -q -E "SMOKE PASS $FAM|SMOKE FAIL $FAM" $W/logs/smoke_$FAM.log 2>/dev/null; do sleep 20; done
grep -q "SMOKE PASS $FAM" $W/logs/smoke_$FAM.log || { echo "$(date -Is) smoke failed, no timing"; exit 1; }
export P35_PILOT=$F P35_TOKENIZER_DIR=$W/models/$MODEL P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0" LD_LIBRARY_PATH=$LC/build-cuda/bin
[ -s $F/data/rendered/T2L.jsonl ] || nice -n 10 $PY $W/bundle/make_lite_blocks.py
ok=0; until [ $ok -ge 2 ]; do if [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 32000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 20; done
echo "$(date -Is) timing $FAM, $PAR slots, 96 items per block"
( cd $S && $PY p35m_run.py run --cell timing-Q4-p$PAR --gguf $W/gguf/$FAM/smoke-orig-Q4_K_M-static.gguf --blocks S,MC,T2L --limit 96 --parallel $PAR --ctx 4096 --port 18235 --out $F/results_timing )
$PY - "$F/results_timing/timing-Q4-p$PAR" <<"PYEOF"
import json, sys, os
d = sys.argv[1]; m = json.load(open(os.path.join(d, "meta.json")))
for b, v in m["blocks"].items(): print(" ", b, "n", v["n"], "seconds", v["wall_seconds"], "tokens out", v["tokens_out"], "tokens in", v["tokens_in"], "| out tok/s", round(v["tokens_out"] / v["wall_seconds"], 1))
rows = [json.loads(l) for l in open(os.path.join(d, "MC.jsonl"))]
print("  MC mean option mass", round(sum(r["option_mass"] for r in rows) / len(rows), 3))
PYEOF
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo "$(date -Is) TIMING DONE $FAM"
