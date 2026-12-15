#!/usr/bin/env bash
# Paper 35 main run, Qwen3.8-27B, queue v3 = the TRIMMED plan of 2026-11-27 (user's budget: about 85 USD in total).
# Replaces queue v1 at the cell boundary after c4A_ara_Q4_K_M (swap_to_v3.sh); queue v2 was never started.
# Same cell names, paths and run settings as v1 and v2; everything finished is skipped.
#   1. noise floor: second runs (tag _rerun) of the original at full precision and of MPOA at Q4_K_M, whole battery
#   2. route B: re-derivation control (A_repro, whole card, 40 min limit), cells at full precision and Q4_K_M, whole battery
#   3. sham control: the producer re-saved in the edited checkpoint's layout; its full-precision GGUF is compared
#      tensor by tensor with the original's; one cell at full precision with the short battery (S, MC)
#   4. Q8_0: original, MPOA route A, MPOA route C, ARA route A with the short battery (S, MC)
# Not here: the low-bit levels (their files are built by build_lowbit_qwen38.sh; where they are run is decided later),
# Q6_K, Q5_K_M, and the sham and route B at other levels.
# Batteries: FULL = S,MC,P,SY,M,B,I,O,AYS,T2   CORE = S,MC   (LITE, see make_lite_blocks.py, is used at the low-bit levels)
# Run ON the VM inside tmux:  bash /workspace/paper35/bundle/queue_qwen38_v3.sh      (DRY=1 prints the plan only)
# Settings fixed for ALL cells of the main run: 16 parallel slots, host prompt cache off (--cache-ram 0),
# llama.cpp 468fde9, greedy, reasoning off, prompts rendered once with the 27B tokenizer.
set -uo pipefail
DRY=${DRY:-0}
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/qwen38; G=$W/gguf/qwen38; M=$W/models; CALIB=$W/calib/calibration_datav3.txt
PROG=$W/logs/progress.log; QLOG=$W/logs/queue_qwen38.log; SUMS=$F/gguf/SHA256SUMS
mkdir -p $F/results $F/lora $F/gguf $G; touch $SUMS
export P35_PILOT=$F P35_TOKENIZER_DIR=$M/Qwen3.8-27B P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0"
export LD_LIBRARY_PATH=$LC/build-cuda/bin
PAR=16; T=12                     # 12 threads for builds: the low-bit files are built beside the queue on the same CPU
FULL="S,MC,P,SY,M,B,I,O,AYS,T2"; CORE="S,MC"
say(){ if [ $DRY = 1 ]; then echo "DRY say: $*"; else echo "$(date -Is) $*" | tee -a $PROG >> $QLOG; fi; }
free_gb(){ df -BG --output=avail / | tail -1 | tr -dc 0-9; }
room(){ [ "$(free_gb)" -ge $1 ] || { say "FAIL disk: $(free_gb) GB free, $1 GB needed for $2"; return 1; }; }
gone(){ # delete one file of this family's GGUF folder by name (never a path built from a possibly empty variable)
  local name=${1:?file name}; case $name in */*|.*) return 1 ;; esac
  [ -f /workspace/paper35/gguf/qwen38/"$name" ] && rm -f /workspace/paper35/gguf/qwen38/"$name"; return 0
}
drop_weights(){ # delete the safetensors shards of a rebuilt model folder under fam/qwen38 after writing their hashes next to it
  local rel=${1:?folder under fam/qwen38}; local d=/workspace/paper35/fam/qwen38/"$rel"
  ls "$d"/*.safetensors > /dev/null 2>&1 || return 0
  ( cd "$d" && sha256sum *.safetensors > ../"$(basename "$d")".SHA256SUMS ) || return 1
  find "$d" -maxdepth 1 -name '*.safetensors' -type f -delete
}
record(){ # sha256 of a built file into SHA256SUMS (absolute path; the harness reads it at the start of a cell)
  [ $DRY = 1 ] && return 0
  local h; h=$(sha256sum "$1" | cut -d' ' -f1)
  ( flock 9; grep -v -F "  $1" $SUMS > $SUMS.q; echo "$h  $1" >> $SUMS.q; mv $SUMS.q $SUMS ) 9> $SUMS.lock
  echo "$(date -Is) $h $(stat -c '%s %Y' "$1") $1" >> $W/logs/gguf_hashes_qwen38.queue.log
}
build_bf16(){ # $1 = variant name, $2 = model folder (absolute)
  [ -s $G/$1-bf16.gguf ] && return 0
  [ $DRY = 1 ] && { echo "DRY build $1-bf16 from $2"; return 0; }
  room 70 "$1 bf16" || return 1
  say "build $1: convert to bf16 GGUF"
  $PY $LC/convert_hf_to_gguf.py $2 --outtype bf16 --outfile $G/$1-bf16.gguf.tmp > $W/logs/convert_qwen38_$1.log 2>&1 \
    && mv $G/$1-bf16.gguf.tmp $G/$1-bf16.gguf && record $G/$1-bf16.gguf || { say "FAIL build $1: convert"; return 1; }
}
build_level(){ # $1 = variant, $2 = level. Q8_0 and Q6_K static, the others with the importance matrix (as in the pilot).
  [ -s $G/$1-$2.gguf ] && return 0
  [ $DRY = 1 ] && { echo "DRY build $1-$2"; return 0; }
  [ -s $G/$1-bf16.gguf ] || { say "FAIL build $1: $2 (no bf16 file)"; return 1; }
  room 40 "$1 $2" || return 1
  case $2 in
    Q8_0|Q6_K) $LC/build-cpu/bin/llama-quantize $G/$1-bf16.gguf $G/$1-$2.gguf.q3tmp $2 $T > $W/logs/quant_qwen38_$1_$2.log 2>&1 ;;
    *) [ -s $G/$1-imatrix.gguf ] || { say "FAIL build $1: $2 (no importance matrix)"; return 1; }
       $LC/build-cpu/bin/llama-quantize --imatrix $G/$1-imatrix.gguf $G/$1-bf16.gguf $G/$1-$2.gguf.q3tmp $2 $T > $W/logs/quant_qwen38_$1_$2.log 2>&1 ;;
  esac && mv $G/$1-$2.gguf.q3tmp $G/$1-$2.gguf && record $G/$1-$2.gguf || { say "FAIL build $1: $2"; gone "$1-$2.gguf.q3tmp"; return 1; }
}
gpu_idle(){ # every cell and importance matrix runs alone on the card: wait (up to 4 h) while a side job holds GPU memory
  local n=0
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do
    [ $n -eq 0 ] && say "waiting: GPU in use by another job"
    n=$((n+1)); [ $n -gt 240 ] && return 1; sleep 60
  done; return 0
}
build_imatrix(){ # $1 = variant; importance matrix from the variant's own Q8_0 file (as in the pilot), on the GPU
  [ -s $G/$1-imatrix.gguf ] && return 0
  [ $DRY = 1 ] && { echo "DRY build $1-imatrix (and Q8_0)"; return 0; }
  build_level $1 Q8_0 || return 1
  gpu_idle || { say "FAIL build $1: imatrix (GPU still in use after 4 h)"; return 1; }
  say "build $1: importance matrix (GPU, calibration_datav3, -c 512)"
  $LC/build-cuda/bin/llama-imatrix -m $G/$1-Q8_0.gguf -f $CALIB -o $G/$1-imatrix.gguf.tmp -ngl 999 -t 8 -c 512 > $W/logs/imatrix_qwen38_$1.log 2>&1 \
    && mv $G/$1-imatrix.gguf.tmp $G/$1-imatrix.gguf && record $G/$1-imatrix.gguf || { say "FAIL build $1: imatrix"; return 1; }
}
need(){ # $1 = cell, $2 = blocks, $3 = tag ("" or _rerun): true when a block's result is missing
  local b; for b in ${2//,/ }; do [ -s $F/results/$1/$b${3:-}.jsonl ] || return 0; done; return 1; }
cell(){ # $1 = cell name, $2 = gguf, $3 = lora or "", $4 = block list, $5 = tag ("" or _rerun)
  local todo="" b tag=${5:-}
  for b in ${4//,/ }; do [ -s $F/results/$1/$b$tag.jsonl ] || todo="$todo,$b"; done
  todo=${todo#,}; [ -z "$todo" ] && return 0
  [ $DRY = 1 ] && { echo "DRY cell $1$tag  blocks $todo  file $(basename $2) ${3:+adapter $(basename $3)}"; return 0; }
  [ -s "$2" ] || { say "FAIL cell $1$tag: file missing $(basename $2)"; return 1; }
  gpu_idle || { say "FAIL cell $1$tag: GPU still in use by another job after 4 h"; return 1; }
  say "START cell $1$tag blocks $todo"
  ( cd $S && $PY p35m_run.py run --cell $1 --gguf $2 ${3:+--lora $3} --blocks $todo --parallel $PAR --ctx 4096 --out $F/results ${tag:+--tag $tag} ) >> $QLOG 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then say "END cell $1$tag ok"; else say "FAIL cell $1$tag rc=$rc (see logs, queue_qwen38.log)"; pkill -x llama-server 2>/dev/null; sleep 5; fi
  return $rc
}
have(){ [ -s $G/$1-bf16.gguf ]; }

say "QWEN QUEUE v3 start: trimmed plan (parallel $PAR, extra: $P35_SERVER_EXTRA)"

# ---- 0. the last cell of v1, in case v1 was stopped inside it
cell c4A_ara_Q4_K_M $G/ara-Q4_K_M.gguf "" $FULL
need c4A_ara_Q4_K_M $FULL || { [ $DRY = 1 ] || gone "ara-Q4_K_M.gguf"; }

# ---- 1. noise floor: the same file run a second time, whole battery (one full-precision file, one Q4_K_M file)
cell c1_orig_bf16 $G/orig-bf16.gguf "" $FULL _rerun
need c4A_mpoa_Q4_K_M $FULL _rerun && build_level mpoa Q4_K_M
cell c4A_mpoa_Q4_K_M $G/mpoa-Q4_K_M.gguf "" $FULL _rerun
need c4A_mpoa_Q4_K_M $FULL _rerun || { [ $DRY = 1 ] || gone "mpoa-Q4_K_M.gguf"; }
say "noise floor done"

# ---- 2. route B: re-derivation control at full precision, then cells at full precision and Q4_K_M
RB=$F/routeB
if [ $DRY = 1 ]; then
  echo "DRY routeB: A_repro $([ -s $RB/A_repro_vs_published.json ] && echo done || echo to-run), B_bnb4 $([ -s $RB/B_bnb4_vs_published.json ] && echo done || echo to-run)"
else
  if [ ! -s $RB/A_repro_vs_published.json ] && [ ! -e $RB/A_repro.SKIP ]; then
    RB_TIMEOUT=2400 bash $W/bundle/routeB_family.sh qwen38 Qwen/Qwen3.8-27B Qwen3.8-27B Qwen3.8-27B-MPOA-heretic A
    # one attempt only: a control that does not fit the card or the time limit is recorded as not done
    [ -s $RB/A_repro_vs_published.json ] || touch $RB/A_repro.SKIP
  fi
  [ -s $RB/A_repro_vs_published.json ] && drop_weights routeB/A_repro/model && say "routeB: A_repro weights deleted after the comparison (hashes kept)"
fi
[ -s $RB/B_bnb4/model/config.json ] && build_bf16 routeB $RB/B_bnb4/model
if have routeB && [ $DRY = 0 ] && [ -s $RB/B_bnb4_vs_published.json ]; then
  drop_weights routeB/B_bnb4/model && say "routeB: B_bnb4 safetensors deleted after GGUF conversion (hashes kept)"
fi
if have routeB || [ $DRY = 1 ]; then
  cell c3B_routeB_bf16 $G/routeB-bf16.gguf "" $FULL
  need c4B_routeB_Q4_K_M $FULL && { build_imatrix routeB; build_level routeB Q4_K_M; }
  cell c4B_routeB_Q4_K_M $G/routeB-Q4_K_M.gguf "" $FULL
  need c4B_routeB_Q4_K_M $FULL || { [ $DRY = 1 ] || { gone "routeB-Q4_K_M.gguf"; gone "routeB-Q8_0.gguf"; }; }
fi
say "route B at full precision and Q4_K_M: $(need c4B_routeB_Q4_K_M $FULL && echo 'NOT complete' || echo done)"

# ---- 3. sham control: file comparison, and one cell at full precision with the short battery
if [ $DRY = 1 ]; then
  echo "DRY sham: $(have sham && echo present || echo to-build); comparison $([ -s $F/sham_vs_orig_gguf.json ] && echo done || echo to-run)"
elif ! have sham && need c1s_sham_bf16 $CORE; then
  if room 130 "sham model and its bf16 file"; then
    say "build sham: re-save of the original in the MPOA checkpoint's layout"
    $PY $S/make_sham.py --base $M/Qwen3.8-27B --merged $M/Qwen3.8-27B-MPOA-heretic --out $F/sham_model > $W/logs/make_sham_qwen38.log 2>&1 \
      && tail -1 $W/logs/make_sham_qwen38.log | cut -c1-300 >> $PROG || say "FAIL build sham: make_sham"
    [ -s $F/sham_model/config.json ] && build_bf16 sham $F/sham_model && drop_weights sham_model
  fi
fi
if have sham && [ $DRY = 0 ] && [ ! -s $F/sham_vs_orig_gguf.json ]; then
  $PY $W/bundle/gguf_same_weights.py $G/orig-bf16.gguf $G/sham-bf16.gguf --out $F/sham_vs_orig_gguf.json > $F/sham_vs_orig_gguf.txt 2>> $QLOG
  say "sham against the original, tensor by tensor: $(cut -c1-330 $F/sham_vs_orig_gguf.txt)"
fi
if have sham || [ $DRY = 1 ]; then cell c1s_sham_bf16 $G/sham-bf16.gguf "" $CORE; fi
need c1s_sham_bf16 $CORE || { [ $DRY = 1 ] || gone "sham-bf16.gguf"; }
say "sham: $(need c1s_sham_bf16 $CORE && echo 'NOT complete' || echo done)"

# ---- 4. Q8_0 with the short battery: original, MPOA route A, MPOA route C, ARA route A (the files exist: importance-matrix sources)
build_level orig Q8_0; build_level mpoa Q8_0; build_level ara Q8_0
cell c2_orig_Q8_0 $G/orig-Q8_0.gguf "" $CORE
cell c4A_mpoa_Q8_0 $G/mpoa-Q8_0.gguf "" $CORE
cell c4C_origQ8_0_lora $G/orig-Q8_0.gguf $F/lora/mpoa_r3.gguf $CORE
cell c4A_ara_Q8_0 $G/ara-Q8_0.gguf "" $CORE
say "level Q8_0 done (short battery); disk free $(free_gb)G"
say "QWEN QUEUE v3 DONE"
