#!/usr/bin/env bash
# Paper 35 main run: side jobs for Gemma-4-31B on the VM while the Qwen queue runs a 4-bit cell (GPU half free).
#   bash g31_side.sh 17:45        (argument: UTC time by which the GPU must be free again for the Qwen queue)
# 1. waits for the verdict of the Gemma-4-31B smoke test (logs/smoke_gemma31.log);
# 2. route B rebuild of the published ARA edit with the model loaded in 4-bit (routeB_family.sh ... B), limited so
#    that it ends by the given time: the early check that route B works for ARA on this family;
# 3. rank-50 adapter of the published ARA edit for route C (extract_lora.py, CPU only) and its GGUF form.
# Nothing here touches the Qwen queue or its files. Log: logs/g31_side.log; final line "G31 SIDE DONE".
set -uo pipefail
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
M=$W/models; F=$W/fam/gemma31; LOG=$W/logs/g31_side.log
exec >> "$LOG" 2>&1
say(){ echo "$(date -Is) $*"; }
END=$(date -u -d "${1:?end time in UTC, e.g. 17:45}" +%s)
until grep -q -E "SMOKE PASS|SMOKE FAIL" $W/logs/smoke_gemma31.log; do sleep 30; done
grep -q "SMOKE PASS" $W/logs/smoke_gemma31.log || { say "smoke test failed: side jobs not started"; exit 1; }
left=$(( END - $(date +%s) ))
if [ -s $F/routeB/B_bnb4_vs_published.json ]; then
  say "route B rebuild already compared"
elif [ $left -ge 900 ]; then
  say "route B rebuild for gemma31 (ARA, 4-bit directions), time limit $left s"
  RB_TIMEOUT=$left bash $W/bundle/routeB_family.sh gemma31 google/gemma-4-31B-it gemma-4-31B-it gemma-4-31B-it-ARA-heretic B
  say "route B script rc=$?"
else
  say "route B skipped: only $left s before the Qwen queue needs the card"
fi
mkdir -p $F/lora
if [ ! -s $F/lora/ara_r50.gguf ]; then
  say "rank-50 adapter of the published ARA edit (CPU only)"
  CUDA_VISIBLE_DEVICES= nice -n 10 $PY $S/extract_lora.py --base $M/gemma-4-31B-it --merged $M/gemma-4-31B-it-ARA-heretic \
      --out $F/lora/ara_r50 --rank 50 --base-name google/gemma-4-31B-it > $W/logs/extract_lora_gemma31_ara.log 2>&1 \
    && nice -n 10 $PY $LC/convert_lora_to_gguf.py --base $M/gemma-4-31B-it --outtype f32 --outfile $F/lora/ara_r50.gguf $F/lora/ara_r50 \
      >> $W/logs/extract_lora_gemma31_ara.log 2>&1
  say "adapter rc=$? | $(grep -a 'kept energy' $W/logs/extract_lora_gemma31_ara.log | cut -c1-160)"
fi
say "G31 SIDE DONE"
