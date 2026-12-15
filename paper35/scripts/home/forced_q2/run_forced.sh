#!/usr/bin/env bash
# Paper 35, revision RR2, home RTX 4090 (user's OK 2026-12-01 ~14:25 PST: "run it for 4 or 6 hours"): the forced-Q2_K
# cells of Qwen3.8-27B. Same harness, prompts, llama.cpp build, slots and context as main_home/lowbit_run_home.sh
# (16 slots, 3072 tokens per slot, host prompt cache off, greedy, reasoning off), blocks S (refusal) and MC (MMLU-Pro):
#   c2_orig_Q2Kf, c4A_mpoa_Q2Kf, c4C_origQ2Kf_lora (orig file + the route C adapter mpoa_r3)
# then the WildGuard pass over these cells (judged/qwen38_forced). Never stops other programs: it waits for memory
# (file + 2,385 MiB + context + 300 + 500 headroom, three checks in a row). Stop: touch forced_q2/STOP (cell boundary).
#   setsid nohup bash run_forced.sh > /dev/null 2>&1 &
set -uo pipefail
P=/data/heretic_2/35_2611_abliteration_quantization; R=$P/main_home; H=$R/qwen38; W=$R/forced_q2; D=$W/gguf; LOG=$W/run.log
SLOTS=16; CTX=3072; HEADROOM=500; BLOCKS=S,MC
PY=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python; S=$P/pilot_4b/scripts
export P35_PILOT=$H P35_TOKENIZER_DIR=$H P35_LLAMA_BIN=/data/heretic_2/llama.cpp/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0"
say(){ echo "$(date -Is) $*" >> $LOG; }
gpu_room(){ local ok=0 n=0 free
  until [ $ok -ge 3 ]; do free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -ge $1 ]; then ok=$((ok+1)); else ok=0; [ $((n % 30)) -eq 0 ] && say "waiting for the card: $free MiB free, $1 needed"; fi
    n=$((n+1)); sleep 20; [ -e $W/STOP ] && return 1; done; return 0; }
cell(){ local todo="" b
  for b in ${BLOCKS//,/ }; do [ -s $W/results/$1/$b.jsonl ] || todo="$todo,$b"; done; todo=${todo#,}; [ -z "$todo" ] && return 0
  until [ -s "$2" ]; do [ -e $W/STOP ] && return 1; sleep 60; done
  gpu_room $(( $(stat -c %s "$2") / 1048576 + 2385 + SLOTS * CTX / 16 + 300 + HEADROOM )) || return 1
  say "START cell $1 blocks $todo; other programs: $(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader | awk -F', ' '{n=$2; sub(/.*\//,"",n); sub(/ .*/,"",n); printf "%s %s; ", n, $1}')"
  ( cd $S && PYTHONPATH=$S $PY $P/main_a100/p35m_run.py run --cell $1 --gguf $2 ${3:+--lora $3} --blocks $todo --parallel $SLOTS --ctx $CTX --out $W/results ) >> $W/run.out 2>&1
  local rc=$?; [ $rc -eq 0 ] && say "END cell $1 ok" || say "FAIL cell $1 rc=$rc"; return $rc; }
say "FORCED Q2_K start; $("$P35_LLAMA_BIN/llama-server" --version 2>&1 | head -1)"
cell c4A_mpoa_Q2Kf $D/mpoa-Q2Kf.gguf ""
cell c2_orig_Q2Kf $D/orig-Q2Kf.gguf ""
cell c4C_origQ2Kf_lora $D/orig-Q2Kf.gguf $H/lora/mpoa_r3.gguf
[ -e $W/STOP ] && { say "stopped"; exit 0; }
say "judge pass"
GPU_UTIL=0.66 JUDGE_SPARE=600 JUDGE_MAXWAIT_DICTATION=7200 RES=$W/results bash $P/main_a100/judge_main.sh qwen38_forced >> $W/run.out 2>&1
say "judge rc=$? ($(tail -1 $P/main_a100/judged/judge_qwen38_forced.log 2>/dev/null | cut -c1-160))"
say "FORCED Q2_K DONE"
