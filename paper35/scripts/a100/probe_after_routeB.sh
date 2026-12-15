#!/usr/bin/env bash
# Paper 35: run the Gemma-4-31B answer-format probe once the Gemma route B rebuild has ended, if enough time is left
# before the Qwen queue swap needs the card (the swap stops every llama-server). Argument: latest start time, UTC.
W=/workspace/paper35; LATEST=$(date -u -d "${1:?latest start, UTC}" +%s)
until grep -q -E "routeB gemma31 B_bnb4 DONE|FAIL routeB gemma31" $W/logs/progress.log; do sleep 20; done
if [ "$(date +%s)" -gt "$LATEST" ]; then echo "$(date -Is) PROBE postponed gemma31: route B ended too late" >> $W/logs/probe_gemma31.log; exit 0; fi
bash $W/bundle/probe_run.sh gemma31 $W/gguf/gemma31/smoke-orig-Q4_K_M-static.gguf 8 32000
