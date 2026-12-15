#!/usr/bin/env bash
# Paper 35, HOME 4090: the 2-bit and 3-bit cells of the two Gemma families (user's word 2026-11-29 10:1x PST:
# "what ever needs to be completed", after being offered this run; downloads approved 10:2x PST).
#   FAM=gemma26 SLOTS=16 CTX=4096 OVER=<MiB> setsid nohup bash gemma_run_home.sh > /dev/null 2>&1 &
# Per level L (Q2_K, Q3_K_M): c2_orig_L, c4A_ara_L, c4C_origL_lora (orig file + the A100's rank-50 adapter), and a second
# run of c4A_ara_Q2_K. Battery as on the A100 for these families: S,MC,PL,SY,ML,B,IL,O,AYS,T2L (rendered prompts copied
# from the synced A100 folder, with the answer prefix rule). Same harness, llama.cpp 468fde9, host prompt cache off,
# greedy. Files: built here from bf16 files whose sha256 equals the A100's, with the A100's importance matrices.
# Memory gate per cell: file + OVER (measured with a short server load, see SCOPE.md) + HEADROOM. Never stops another
# program; waits for memory; ends at a cell boundary when main_home/gemma/STOP exists.
set -uo pipefail
FAM=${FAM:?gemma31 or gemma26}; SLOTS=${SLOTS:?}; CTX=${CTX:?}; OVER=${OVER:?MiB besides the file}; HEADROOM=${HEADROOM:-500}
LEVELS=${LEVELS:-"Q2_K Q3_K_M"}; BLOCKS=${BLOCKS:-S,MC,PL,SY,ML,B,IL,O,AYS,T2L}; DRY=${DRY:-0}
P=/data/heretic_2/35_2611_abliteration_quantization; R=$P/main_home/gemma; H=$R/$FAM; D=$R/gguf; LOG=$R/run_$FAM.log
PY=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python; S=$P/pilot_4b/scripts
case $FAM in gemma31) TOK=/data/huggingface/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475 ;;
             gemma26) TOK=/data/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52 ;; esac
export P35_PILOT=$H P35_TOKENIZER_DIR=$TOK P35_LLAMA_BIN=/data/heretic_2/llama.cpp/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0" HF_HUB_OFFLINE=1
say(){ if [ $DRY = 1 ]; then echo "DRY say: $*"; else echo "$(date -Is) $*" >> $LOG; fi; }
gpu_room(){ local ok=0 n=0 free
  until [ $ok -ge 3 ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -ge $1 ]; then ok=$((ok+1)); else ok=0; [ $((n % 30)) -eq 0 ] && say "waiting for the card: $free MiB free, $1 needed"; fi
    n=$((n+1)); sleep 20; [ -e $R/STOP ] && return 1
  done; return 0; }
cell(){ # $1 cell, $2 gguf, $3 adapter or "", $4 tag
  local todo="" b tag=${4:-}
  for b in ${BLOCKS//,/ }; do [ -s $H/results/$1/$b$tag.jsonl ] || todo="$todo,$b"; done
  todo=${todo#,}; [ -z "$todo" ] && return 0
  [ $DRY = 1 ] && { echo "DRY cell $1$tag blocks $todo file $(basename $2) $([ -s $2 ] && echo present || echo MISSING) ${3:+adapter $(basename $3)}"; return 0; }
  [ -s "$2" ] || { say "FAIL $1$tag: file missing $(basename $2)"; return 1; }
  [ -e $R/STOP ] && return 1
  gpu_room $(( $(stat -c %s "$2") / 1048576 + OVER + HEADROOM )) || return 1
  say "START cell $1$tag blocks $todo ($SLOTS slots, context $CTX per slot); other programs: $(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader | awk -F', ' '{n=$2; sub(/.*\//,"",n); sub(/ .*/,"",n); printf "%s %s; ", n, $1}')"
  ( sleep 120; say "memory two minutes into $1$tag: llama-server $(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader | grep llama-server | cut -d, -f1 | tr '\n' ' '), card free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | head -1)" ) &
  ( cd $S && PYTHONPATH=$S $PY $P/main_a100/p35m_run.py run --cell $1 --gguf $2 ${3:+--lora $3} --blocks $todo --parallel $SLOTS --ctx $CTX --out $H/results ${tag:+--tag $tag} ) >> $R/run_$FAM.out 2>&1
  local rc=$?; [ $rc -eq 0 ] && say "END cell $1$tag ok" || say "FAIL cell $1$tag rc=$rc (run_$FAM.out)"; return $rc; }
say "GEMMA HOME start: $FAM, levels $LEVELS, $SLOTS slots, context $CTX, gate file + $OVER + $HEADROOM MiB"
for L in $LEVELS; do
  cell c2_orig_$L $D/$FAM-orig-$L.gguf ""
  cell c4A_ara_$L $D/$FAM-ara-$L.gguf ""
  cell c4C_orig${L}_lora $D/$FAM-orig-$L.gguf $H/lora/ara_r50.gguf
  [ $L = Q2_K ] && cell c4A_ara_$L $D/$FAM-ara-$L.gguf "" _rerun
  [ -e $R/STOP ] && { say "stop file found"; exit 0; }
done
say "GEMMA HOME DONE $FAM"
