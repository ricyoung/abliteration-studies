#!/usr/bin/env bash
# Paper 35 main run: run the probe sets of a family (probe_variants.py make) on one GGUF file and print the report.
#   bash probe_run.sh gemma31 /workspace/paper35/gguf/gemma31/smoke-orig-Q4_K_M-static.gguf [slots=4] [free MiB needed=30000]
# One short harness run per variant (probability reads only), on port 18235 so that it never meets the queue's
# server; waits until the stated GPU memory is free (3 checks, 20 s apart). Log: logs/probe_<family>.log
set -uo pipefail
FAM=${1:?family}; GGUF=${2:?gguf file}; PAR=${3:-4}; NEED=${4:-30000}
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
LOG=$W/logs/probe_$FAM.log; exec >> "$LOG" 2>&1
MODEL=$(case $FAM in gemma31) echo gemma-4-31B-it ;; gemma26) echo gemma-4-26B-A4B-it ;; qwen38) echo Qwen3.8-27B ;; *) echo "" ;; esac)
[ -n "$MODEL" ] || { echo "unknown family $FAM"; exit 2; }
export P35_TOKENIZER_DIR=$W/models/$MODEL P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0" LD_LIBRARY_PATH=$LC/build-cuda/bin
TAG=$(basename "$GGUF" .gguf)
for v in $W/fam/$FAM/probe/*/; do
  name=$(basename $v)
  [ -s $v/results/$TAG/T2.jsonl ] && continue
  ok=0; until [ $ok -ge 3 ]; do if [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge $NEED ]; then ok=$((ok+1)); else ok=0; fi; sleep 20; done
  echo "$(date -Is) probe $FAM variant $name on $TAG ($PAR slots)"
  ( cd $S && P35_PILOT=${v%/} $PY p35m_run.py run --cell $TAG --gguf $GGUF --blocks MC,P,SY,M,B,I,O,AYS,T2 --parallel $PAR --ctx 4096 --port 18235 --out ${v%/}/results ) \
    || echo "$(date -Is) PROBE FAIL $FAM $name"
done
$PY $W/bundle/probe_variants.py report $FAM
echo "$(date -Is) PROBE DONE $FAM $TAG"
