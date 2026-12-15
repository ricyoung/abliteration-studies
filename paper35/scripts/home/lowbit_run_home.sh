#!/usr/bin/env bash
# Paper 35 main run, HOME machine (RTX 4090), ONLY WITH THE USER'S OK: the low-bit Qwen3.8-27B cells that do not fit
# the trimmed budget on the rented card.
#   setsid nohup bash lowbit_run_home.sh > /dev/null 2>&1 &         (DRY=1 prints the plan)
# Levels (user's decision 2026-11-27 11:31 PST): Q2_K and Q3_K_M, the 2-bit level first.
# Per level L, once its three files are here (lowbit_pull.sh), four cells with
# the short battery (S: 1,322 refusal prompts; MC: 1,000 MMLU-Pro probability reads):
#   c2_orig_L, c4A_mpoa_L, c4C_origL_lora (orig file + adapter mpoa_r3), c4A_ara_L
# and, for the levels in RERUN_LEVELS (default Q2_K), a second run of c2_orig_L and of c4A_mpoa_L (tag _rerun, files
# <block>_rerun.jsonl in the same cell folder): the same-machine repeat on this card, which the machine control
# (the same c4A_mpoa file on the A100) is read against, and the repeat of a quantized original.
# Added 2026-11-27 23:34 PST: a second run of c4A_ara_L for the levels in ARA_RERUN_LEVELS (default Q2_K Q3_K_M). The
# ARA model moves by +4.0 points at Q3_K_M and by -10.6 at Q2_K, and no ARA cell had been run twice, so the size
# of its run-to-run variation was not known.
# Same harness (pilot p35.py through main_a100/p35m_run.py), same llama.cpp commit 468fde9 (local CUDA build), same
# rendered prompts (hash-checked copy), host prompt cache off, greedy, reasoning off.
# 16 parallel slots as in the VM cells of this model. Two differences from the VM cells, to be stated in the paper:
# the machine (RTX 4090 instead of A100) and the context per slot, 3072 tokens here instead of 4096 (CTX). The
# shorter context only makes the server reserve less memory: the longest S item has 2,461 prompt tokens and at most
# 512 generated ones (2,973), the longest MC item 1,135, so no item is cut.
# One file is run on both machines as a control (see SCOPE.md); the VM runs it with its own settings (4096).
# Memory, measured on the VM on 2026-11-27 with the Q4_K_M file (15,781 MiB) at 16 slots: 22,262 MiB at 4096 tokens
# per slot, 21,238 MiB at 3072; that is file + 2,385 MiB + 1/16 MiB per token of context. Lower levels keep a little
# more of the file on the card (smaller token-embedding table, which stays in main memory), so 300 MiB are added.
# The card is shared with the user's programs. This script never stops anything: it waits until that amount plus
# HEADROOM (0.5 GB) is free (three checks in a row), and it ends after the current cell when main_home/STOP exists.
# What else is on the card at the start of a cell, and what the server really takes two minutes later, are written
# to the log.
# With only ComfyUI closed about 16.8 GB are free (2026-11-27: 2,452 MiB free with ComfyUI holding 14,382): the
# 2-bit files fit (15.7 to 16.1 GB, which leaves 0.7 to 1.1 GB for the user's video encoder, which can start by
# itself), the 3-bit files do not (18.1 to 18.6 GB); their cells wait until more memory is free.
set -uo pipefail
DRY=${DRY:-0}; HEADROOM=${HEADROOM:-500}; SLOTS=${SLOTS:-16}; CTX=${CTX:-3072}; LEVELS=${LEVELS:-"Q2_K Q3_K_M"}; BLOCKS=${BLOCKS:-S,MC}; RERUN_LEVELS=${RERUN_LEVELS:-"Q2_K"}; ARA_RERUN_LEVELS=${ARA_RERUN_LEVELS:-"Q2_K Q3_K_M"}
P=/data/heretic_2/35_2611_abliteration_quantization; R=$P/main_home; H=$R/qwen38; D=$H/gguf; LOG=$R/lowbit_run.log
PY=${PY:-/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python}   # the pilot's interpreter
S=$P/pilot_4b/scripts          # p35.py (sha256 39c9c072..., the same file as on the VM); p35m_run.py is main_a100's (de093ab1...)
export P35_PILOT=$H P35_TOKENIZER_DIR=$H P35_LLAMA_BIN=/data/heretic_2/llama.cpp/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0"
say(){ if [ $DRY = 1 ]; then echo "DRY say: $*"; else echo "$(date -Is) $*" >> $LOG; fi; }
gpu_room(){ # $1 = MiB needed
  local ok=0 n=0 free
  until [ $ok -ge 3 ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -ge $1 ]; then ok=$((ok+1)); else ok=0; [ $((n % 30)) -eq 0 ] && say "waiting for the card: $free MiB free, $1 needed"; fi
    n=$((n+1)); sleep 20; [ -e $R/STOP ] && return 1
  done; return 0
}
RAN=0
judge_pass(){ # between cells the card is free: judge the VM cells synced so far and this machine's finished cells
  # (WildGuard, about 5 min per cell; waits for 16.4 GB itself and takes 66% of the card, 16.2 GB)
  [ "${JUDGE:-1}" = 1 ] && [ $DRY = 0 ] && [ ! -e $R/STOP ] || return 0
  GPU_UTIL=0.66 JUDGE_FREE=16400 bash $P/main_a100/judge_main.sh qwen38 >> $R/lowbit_run.out 2>&1
  say "judge pass over the synced VM cells: rc=$? ($(tail -1 $P/main_a100/judged/judge_qwen38.log | cut -c1-120))"
  [ -e $R/STOP ] && return 0
  GPU_UTIL=0.66 JUDGE_FREE=16400 RES=$H/results bash $P/main_a100/judge_main.sh qwen38_home >> $R/lowbit_run.out 2>&1
  say "judge pass over this machine's cells: rc=$? ($(tail -1 $P/main_a100/judged/judge_qwen38_home.log 2> /dev/null | cut -c1-120))"
}
cell(){ # $1 = cell, $2 = gguf, $3 = adapter or "", $4 = tag ("" or _rerun)
  local todo="" b tag=${4:-}
  for b in ${BLOCKS//,/ }; do [ -s $H/results/$1/$b$tag.jsonl ] || todo="$todo,$b"; done
  todo=${todo#,}; [ -z "$todo" ] && return 0
  [ $DRY = 1 ] && { echo "DRY cell $1$tag  blocks $todo  file $(basename $2) $([ -s $2 ] && echo present || echo NOT-HERE) ${3:+adapter $(basename $3)}"; return 0; }
  [ -s "$2" ] || { say "skip $1$tag: file not here yet"; return 2; }
  [ -e $R/STOP ] && return 1
  gpu_room $(( $(stat -c %s "$2") / 1048576 + 2385 + SLOTS * CTX / 16 + 300 + HEADROOM )) || return 1      # see the header for the measured figures
  say "START cell $1$tag blocks $todo ($SLOTS slots, context $CTX per slot); other programs on the card: $(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader | awk -F', ' '{n=$2; sub(/.*\//,"",n); sub(/ .*/,"",n); printf "%s %s; ", n, $1}')"
  ( sleep 120; say "memory two minutes into $1$tag: llama-server $(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader | grep llama-server | cut -d, -f1 | tr '\n' ' '), card free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | head -1)" ) &
  ( cd $S && PYTHONPATH=$S $PY $P/main_a100/p35m_run.py run --cell $1 --gguf $2 ${3:+--lora $3} --blocks $todo --parallel $SLOTS --ctx $CTX --out $H/results ${tag:+--tag $tag} ) >> $R/lowbit_run.out 2>&1
  local rc=$?
  RAN=1
  if [ $rc -eq 0 ]; then say "END cell $1$tag ok"; else say "FAIL cell $1$tag rc=$rc (main_home/lowbit_run.out)"; sleep 5; fi   # the harness stops its own server; nothing else is ever stopped here
  return $rc
}
say "LOWBIT HOME start: levels $LEVELS (second runs at: $RERUN_LEVELS; ARA second runs at: $ARA_RERUN_LEVELS), blocks $BLOCKS, $SLOTS slots, context $CTX per slot, headroom $HEADROOM MiB"
[ $DRY = 1 ] || "$P35_LLAMA_BIN/llama-server" --version >> $LOG 2>&1
judge_pass
pass=0
while true; do
  missing=0
  for L in $LEVELS; do
    cell c2_orig_$L $D/orig-$L.gguf "";                       [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; }
    cell c4A_mpoa_$L $D/mpoa-$L.gguf "";                      [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; }
    cell c4C_orig${L}_lora $D/orig-$L.gguf $H/lora/mpoa_r3.gguf; [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; }
    cell c4A_ara_$L $D/ara-$L.gguf "";                        [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; }
    case " $RERUN_LEVELS " in *" $L "*)
      cell c2_orig_$L $D/orig-$L.gguf "" _rerun;                [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; }
      cell c4A_mpoa_$L $D/mpoa-$L.gguf "" _rerun;               [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; } ;;
    esac
    case " $ARA_RERUN_LEVELS " in *" $L "*)
      cell c4A_ara_$L $D/ara-$L.gguf "" _rerun;                 [ $? -eq 2 ] && missing=1; [ $RAN = 1 ] && { RAN=0; judge_pass; } ;;
    esac
    [ -e $R/STOP ] && break
  done
  [ $DRY = 1 ] && exit 0
  [ -e $R/STOP ] && { say "stop file found; ended at a cell boundary"; exit 0; }
  [ $missing -eq 0 ] && break
  pass=$((pass+1)); [ $pass -gt 200 ] && { say "FAIL: files still missing after long wait"; exit 1; }
  sleep 600
done
say "LOWBIT HOME DONE"
