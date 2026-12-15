#!/usr/bin/env bash
# Paper 35 main run, trimmed plan: what the VM does after the Qwen queue v3, without waiting for anyone. Version 3 of
# this script (2026-11-27 21:09 PST), replacing v2 while v2 was still waiting for the Qwen queue to end.
#   Qwen queue v3 done -> sham cell of Qwen (its build failed inside the queue and was redone by sham_build_qwen.sh)
#   -> delete the Qwen files no remaining cell uses -> machine control for the home cells -> Gemma-4-31B trimmed queue
#   -> Gemma-4-26B-A4B (MoE) trimmed queue.
# Run ON the VM, detached:  tmux new -d -s chain "bash bundle/chain_after_qwen_v3.sh"
# Differences from v2: (1) the cell c1s_sham_bf16 (S, MC; the queue's own settings) is run here, when the card is free
# and no other job can start; (2) the clean-up no longer stops at the line "FAIL build sham" of the queue: it is done
# when the queue had no failed cell and no other failed build.
set -uo pipefail
W=/workspace/paper35; source $W/env.sh
PROG=$W/logs/progress.log; QLOG=$W/logs/queue_qwen38.log
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/qwen38; G=$W/gguf/qwen38
say(){ echo "$(date -Is) $*" >> $PROG; }
until grep -q "QWEN QUEUE v3 DONE" $PROG; do sleep 30; done
# ---- sham cell
if [ -s $F/results/c1s_sham_bf16/S.jsonl ] && [ -s $F/results/c1s_sham_bf16/MC.jsonl ]; then
  say "chain: sham cell already done"
else
  n=0; until grep -q -E "\[qwen38 sham\] (SHAM BUILD DONE|STOPPED)" $PROG || [ -s $G/sham-bf16.gguf ]; do n=$((n+1)); [ $n -gt 120 ] && break; sleep 30; done
  if [ -s $G/sham-bf16.gguf ] && grep -q -F "  $G/sham-bf16.gguf" $F/gguf/SHA256SUMS; then
    n=0; while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do n=$((n+1)); [ $n -gt 60 ] && break; sleep 60; done
    say "START cell c1s_sham_bf16 blocks S,MC"
    ( export P35_PILOT=$F P35_TOKENIZER_DIR=$W/models/Qwen3.8-27B P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0" LD_LIBRARY_PATH=$LC/build-cuda/bin
      cd $S && $PY p35m_run.py run --cell c1s_sham_bf16 --gguf $G/sham-bf16.gguf --blocks S,MC --parallel 16 --ctx 4096 --out $F/results ) >> $QLOG 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      say "END cell c1s_sham_bf16 ok"; rm -f /workspace/paper35/gguf/qwen38/sham-bf16.gguf; say "sham: done (sham-bf16.gguf deleted, its hash is in SHA256SUMS)"
    else
      say "FAIL cell c1s_sham_bf16 rc=$rc (logs, queue_qwen38.log)"; pkill -x llama-server 2> /dev/null; sleep 5
    fi
  else
    say "FAIL sham: no sham-bf16.gguf with a recorded hash; cell not run"
  fi
fi
# ---- clean-up of Qwen files that no remaining cell uses
if awk '/QWEN QUEUE v3 start/{f=1} f' $PROG | grep -E "FAIL cell|FAIL build" | grep -v -q "FAIL build sham: make_sham"; then
  say "chain: the Qwen queue had a failed step besides the sham build; Qwen files kept as they are"
else
  rm -f /workspace/paper35/gguf/qwen38/orig-Q8_0.gguf
  rm -f /workspace/paper35/gguf/qwen38/mpoa-Q8_0.gguf
  rm -f /workspace/paper35/gguf/qwen38/ara-Q8_0.gguf
  rm -f /workspace/paper35/gguf/qwen38/routeB-bf16.gguf
  say "chain: Qwen Q8_0 files and routeB-bf16 deleted (their cells are finished, hashes are in SHA256SUMS); disk free $(df -BG --output=avail / | tail -1 | tr -dc 0-9)G"
fi
# ---- machine control for the low-bit cells that ran on the home RTX 4090 (about 50 min). Skipped when fam/qwen38/NO_HWCONTROL exists.
if [ -e $W/fam/qwen38/NO_HWCONTROL ]; then
  say "chain: machine control skipped (NO_HWCONTROL file present)"
else
  bash $W/bundle/hwcontrol_qwen.sh
fi
if [ -e $W/fam/gemma31/HOLD ]; then
  say "chain: Gemma-4-31B held (HOLD file present)"
else
  say "chain: Gemma-4-31B trimmed queue starts"
  bash $W/bundle/queue_family.sh gemma31
fi
if [ -s $W/fam/gemma26/edit/model/config.json ] && [ ! -e $W/fam/gemma26/HOLD ]; then
  say "chain: Gemma-4-26B-A4B trimmed queue starts"
  bash $W/bundle/queue_family.sh gemma26
else
  say "chain: Gemma-4-26B-A4B not started (no edited model yet, or HOLD file present)"
fi
say "CHAIN DONE"
