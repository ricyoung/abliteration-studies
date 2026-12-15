#!/usr/bin/env bash
# Paper 35 main run: the queue of one model family that has ONE edit, TRIMMED PLAN of 2026-11-27 (user's budget of
# about 85 USD; the full-ladder form of this script is queue_family.sh.bak-20261127-fullplan and was never run).
#   bash /workspace/paper35/bundle/queue_family.sh gemma31          (DRY=1 prints the plan only)
# Cells (same names as for Qwen): c1_orig_bf16, c3A_<edit>_bf16, c2_orig_Q4_K_M, c4A_<edit>_Q4_K_M (route A),
# c4C_origQ4_K_M_lora (route C: quantized original + the edit as a full-precision adapter), c3B_routeB_bf16 and
# c4B_routeB_Q4_K_M (route B: edit computed on the 4-bit model), one second run (c4A_<edit>_Q4_K_M_rerun).
# Battery: LITE = S,MC,PL,SY,ML,B,IL,O,AYS,T2L (make_lite_blocks.py). No further levels, no sham cells: a family whose
# producer and edited checkpoint hold the same tensor list needs none (stated per family below).
# Gemma families: the probability prompts carry the answer prefix of prefix_blocks.py (PREFIX_RULE.json must exist).
# Resumable: every file and every block of every cell is skipped when its result exists. Lines go to
# logs/progress.log; a line with FAIL is texted to the user by status_text.sh on the home machine.
# Settings fixed for all cells: host prompt cache off (--cache-ram 0), llama.cpp 468fde9, greedy, reasoning off,
# prompts rendered once with the family's tokenizer, context 4096 per slot. Parallel slots are fixed per family
# (16; Gemma-4-31B 8, because its full-precision file with 16 slots needs 80.4 of the card's 81.2 GB).
set -uo pipefail
FAM=${1:?family}
DRY=${DRY:-0}
W=/workspace/paper35; source $W/env.sh
case $FAM in
  # Gemma-4-31B: producer and published ARA checkpoint hold the same 1,188 tensors -> no sham
  gemma31) BASE=gemma-4-31B-it; REPO=google/gemma-4-31B-it; EDIT=ara; EDITDIR=$W/models/gemma-4-31B-it-ARA-heretic; RANK=50; SLOTS=8; NEEDPREFIX=1; ROUTEB=1 ;;
  # Gemma-4-26B-A4B (MoE): the ARA edit is made on this machine (moe_edit.sh) and lies under fam/gemma26/edit.
  # Route B is not run for it: bitsandbytes quantizes Linear modules only, and the 128 experts of every layer are stored
  # as two 3-D parameters (experts.gate_up_proj, experts.down_proj; 22.8 of 25.8 billion parameters), so a "4-bit" load
  # leaves 88% of the weights at full precision and is not the treatment that route B means for the dense models.
  gemma26) BASE=gemma-4-26B-A4B-it; REPO=google/gemma-4-26B-A4B-it; EDIT=ara; EDITDIR=$W/fam/gemma26/edit/model; RANK=50; SLOTS=16; NEEDPREFIX=1; ROUTEB=0 ;;
  *) echo "unknown family: $FAM"; exit 2 ;;
esac
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/$FAM; G=$W/gguf/$FAM; M=$W/models; CALIB=$W/calib/calibration_datav3.txt
PROG=$W/logs/progress.log; QLOG=$W/logs/queue_$FAM.log; SUMS=$F/gguf/SHA256SUMS
ADAPTER=$F/lora/${EDIT}_r$RANK
mkdir -p $F/results $F/lora $F/gguf $F/data/rendered $G; touch $SUMS
[ -e $F/data/blocks ] || ln -s /data/heretic_2/35_2611_abliteration_quantization/pilot_4b/data/blocks $F/data/blocks
export P35_PILOT=$F P35_TOKENIZER_DIR=$M/$BASE P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0"
export LD_LIBRARY_PATH=$LC/build-cuda/bin
PAR=$SLOTS; T=12
LITE="S,MC,PL,SY,ML,B,IL,O,AYS,T2L"
say(){ if [ $DRY = 1 ]; then echo "DRY say: $*"; else echo "$(date -Is) [$FAM] $*" | tee -a $PROG >> $QLOG; fi; }
free_gb(){ df -BG --output=avail / | tail -1 | tr -dc 0-9; }
room(){ [ "$(free_gb)" -ge $1 ] || { say "FAIL disk: $(free_gb) GB free, $1 GB needed for $2"; return 1; }; }
gone(){ # delete one file of this family's GGUF folder by name (never a path built from a possibly empty variable)
  local name=${1:?file name}; case $name in */*|.*) return 1 ;; esac
  [ -f /workspace/paper35/gguf/"${FAM:?}"/"$name" ] && rm -f /workspace/paper35/gguf/"${FAM:?}"/"$name"; return 0
}
drop_weights(){ # delete the safetensors shards of a rebuilt model folder under fam/<family> after writing their hashes next to it
  local rel=${1:?folder under the family folder}; local d=/workspace/paper35/fam/"${FAM:?}"/"$rel"
  ls "$d"/*.safetensors > /dev/null 2>&1 || return 0
  ( cd "$d" && sha256sum *.safetensors > ../"$(basename "$d")".SHA256SUMS ) || return 1
  find "$d" -maxdepth 1 -name '*.safetensors' -type f -delete
}
record(){ # sha256 of a built file into SHA256SUMS (absolute path; the harness reads it at the start of a cell)
  [ $DRY = 1 ] && return 0
  local h; h=$(sha256sum "$1" | cut -d' ' -f1); grep -v -F "  $1" $SUMS > $SUMS.q; echo "$h  $1" >> $SUMS.q; mv $SUMS.q $SUMS
  echo "$(date -Is) $h $(stat -c '%s %Y' "$1") $1" >> $W/logs/gguf_hashes_$FAM.queue.log
}
recorded(){ grep -q -F "  $1" $SUMS || record "$1"; }   # a file built outside this script (smoke test) gets its hash here
build_bf16(){ # $1 = variant name, $2 = model folder (absolute)
  [ -s $G/$1-bf16.gguf ] && { [ $DRY = 1 ] || recorded $G/$1-bf16.gguf; return 0; }
  [ $DRY = 1 ] && { echo "DRY build $1-bf16 from $2"; return 0; }
  room 75 "$1 bf16" || return 1
  say "build $1: convert to bf16 GGUF"
  $PY $LC/convert_hf_to_gguf.py $2 --outtype bf16 --outfile $G/$1-bf16.gguf.tmp > $W/logs/convert_${FAM}_$1.log 2>&1 \
    && mv $G/$1-bf16.gguf.tmp $G/$1-bf16.gguf && record $G/$1-bf16.gguf || { say "FAIL build $1: convert"; return 1; }
}
build_level(){ # $1 = variant, $2 = level. Q8_0 and Q6_K static, the others with the importance matrix (as in the pilot).
  [ -s $G/$1-$2.gguf ] && return 0
  [ $DRY = 1 ] && { echo "DRY build $1-$2"; return 0; }
  [ -s $G/$1-bf16.gguf ] || { say "FAIL build $1: $2 (no bf16 file)"; return 1; }
  room 45 "$1 $2" || return 1
  case $2 in
    Q8_0|Q6_K) $LC/build-cpu/bin/llama-quantize $G/$1-bf16.gguf $G/$1-$2.gguf.tmp $2 $T > $W/logs/quant_${FAM}_$1_$2.log 2>&1 ;;
    *) [ -s $G/$1-imatrix.gguf ] || { say "FAIL build $1: $2 (no importance matrix)"; return 1; }
       $LC/build-cpu/bin/llama-quantize --imatrix $G/$1-imatrix.gguf $G/$1-bf16.gguf $G/$1-$2.gguf.tmp $2 $T > $W/logs/quant_${FAM}_$1_$2.log 2>&1 ;;
  esac && mv $G/$1-$2.gguf.tmp $G/$1-$2.gguf && record $G/$1-$2.gguf || { say "FAIL build $1: $2"; gone "$1-$2.gguf.tmp"; return 1; }
}
gpu_idle(){ # every cell and every importance matrix runs alone on the card: wait (up to 4 h) while another job holds GPU memory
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
  $LC/build-cuda/bin/llama-imatrix -m $G/$1-Q8_0.gguf -f $CALIB -o $G/$1-imatrix.gguf.tmp -ngl 999 -t 8 -c 512 > $W/logs/imatrix_${FAM}_$1.log 2>&1 \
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
  if [ -n "$3" ] && [ ! -s "$3" ]; then say "FAIL cell $1$tag: adapter missing $(basename $3)"; return 1; fi
  gpu_idle || { say "FAIL cell $1$tag: GPU still in use by another job after 4 h"; return 1; }
  say "START cell $1$tag blocks $todo"
  ( cd $S && $PY p35m_run.py run --cell $1 --gguf $2 ${3:+--lora $3} --blocks $todo --parallel $PAR --ctx 4096 --out $F/results ${tag:+--tag $tag} ) >> $QLOG 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then say "END cell $1$tag ok"; else say "FAIL cell $1$tag rc=$rc (see logs, queue_$FAM.log)"; pkill -x llama-server 2>/dev/null; sleep 5; fi
  return $rc
}
have(){ [ -s $G/$1-bf16.gguf ]; }       # a variant takes part once its full-precision file exists

say "QUEUE start: $BASE, edit $EDIT, trimmed plan (parallel $PAR, battery $LITE, extra: $P35_SERVER_EXTRA)"
[ -s $M/$BASE/config.json ] || { say "FAIL queue: no producer folder $BASE"; exit 1; }
[ $DRY = 1 ] || gone "smoke-orig-Q4_K_M-static.gguf"      # smoke-test file, not part of the study
if [ $DRY = 0 ]; then
  [ -x $LC/build-cuda/bin/llama-imatrix ] || ( cd $LC && cmake --build build-cuda -j $T --target llama-imatrix > $W/logs/cmake_imatrix.log 2>&1 ) || say "FAIL build: llama-imatrix (GPU)"
  if [ "$(ls $F/data/rendered/*.jsonl 2>/dev/null | wc -l)" -lt 10 ]; then
    say "render prompts with the $BASE tokenizer"
    ( cd $S && $PY prerender.py --module p35m S MC P SY M B I O AYS T2 ) >> $QLOG 2>&1 || { say "FAIL prerender"; exit 1; }
  fi
  [ -s $F/data/rendered/T2L.jsonl ] || $PY $W/bundle/make_lite_blocks.py >> $QLOG 2>&1 || { say "FAIL reduced blocks"; exit 1; }
  if [ "${NEEDPREFIX:-0}" = 1 ] && [ ! -s $F/data/rendered/PREFIX_RULE.json ]; then
    $PY $W/bundle/prefix_blocks.py >> $QLOG 2>&1 || { say "FAIL answer prefix"; exit 1; }
  fi
fi
[ -s $EDITDIR/config.json ] || { say "FAIL queue: no edited model at $EDITDIR"; exit 1; }

# ---- 0. full-precision files, the route C adapter, the two full-precision cells, importance matrices
build_bf16 orig $M/$BASE; build_bf16 $EDIT $EDITDIR
if [ $DRY = 1 ]; then
  echo "DRY adapter: $([ -s $ADAPTER.gguf ] && echo present || echo to-build) $(basename $ADAPTER).gguf"
elif [ ! -s $ADAPTER.gguf ]; then
  say "route C adapter: merged minus base on the edited matrices, rank $RANK (CPU)"
  CUDA_VISIBLE_DEVICES= $PY $S/extract_lora.py --base $M/$BASE --merged $EDITDIR --out $ADAPTER --rank $RANK --base-name $REPO > $W/logs/extract_lora_${FAM}_$EDIT.log 2>&1 \
    && $PY $LC/convert_lora_to_gguf.py --base $M/$BASE --outtype f32 --outfile $ADAPTER.gguf $ADAPTER >> $W/logs/extract_lora_${FAM}_$EDIT.log 2>&1 \
    || say "FAIL route C adapter (logs, extract_lora_${FAM}_$EDIT.log)"
  grep -a 'kept energy' $W/logs/extract_lora_${FAM}_$EDIT.log | cut -c1-160 >> $PROG
fi
[ $DRY = 1 ] || [ ! -s $ADAPTER.gguf ] || recorded $ADAPTER.gguf
cell c1_orig_bf16 $G/orig-bf16.gguf "" $LITE
cell c3A_${EDIT}_bf16 $G/$EDIT-bf16.gguf "" $LITE
build_imatrix orig; build_imatrix $EDIT

# ---- 1. Q4_K_M: original, route A, route C, and the second run of route A (noise floor of this family)
need c2_orig_Q4_K_M $LITE || need c4C_origQ4_K_M_lora $LITE && build_level orig Q4_K_M
need c4A_${EDIT}_Q4_K_M $LITE || need c4A_${EDIT}_Q4_K_M $LITE _rerun && build_level $EDIT Q4_K_M
cell c2_orig_Q4_K_M $G/orig-Q4_K_M.gguf "" $LITE
cell c4A_${EDIT}_Q4_K_M $G/$EDIT-Q4_K_M.gguf "" $LITE
if [ -s $ADAPTER.gguf ] || [ $DRY = 1 ]; then cell c4C_origQ4_K_M_lora $G/orig-Q4_K_M.gguf $ADAPTER.gguf $LITE; fi
cell c4A_${EDIT}_Q4_K_M $G/$EDIT-Q4_K_M.gguf "" $LITE _rerun
if [ $DRY = 0 ]; then
  need c2_orig_Q4_K_M $LITE || { [ -s $ADAPTER.gguf ] && need c4C_origQ4_K_M_lora $LITE; } || { gone "orig-Q4_K_M.gguf"; gone "orig-Q8_0.gguf"; }
  need c4A_${EDIT}_Q4_K_M $LITE || need c4A_${EDIT}_Q4_K_M $LITE _rerun || { gone "$EDIT-Q4_K_M.gguf"; gone "$EDIT-Q8_0.gguf"; }
fi
say "Q4_K_M done; disk free $(free_gb)G"

# ---- 2. route B: re-derivation control at full precision (one attempt, 50 min limit), the 4-bit-direction
#         rebuild if a side job has not made it, then cells at full precision and Q4_K_M
RB=$F/routeB
if [ "${ROUTEB:-1}" = 0 ]; then
  say "route B not run for this family (the 4-bit loader leaves the expert tensors at full precision; see the header of the family entry)"
  say "QUEUE DONE"
  exit 0
fi
if [ $DRY = 1 ]; then
  echo "DRY routeB: A_repro $([ -s $RB/A_repro_vs_published.json ] && echo done || echo to-run), B_bnb4 $([ -s $RB/B_bnb4/model/config.json ] && echo done || { have routeB && echo converted || echo to-run; })"
elif [ -s $EDITDIR/reproduce/reproduce.json ]; then
  if [ ! -s $RB/A_repro_vs_published.json ] && [ ! -e $RB/A_repro.SKIP ]; then
    RB_TIMEOUT=3000 bash $W/bundle/routeB_family.sh $FAM $REPO $BASE "$EDITDIR" A
    [ -s $RB/A_repro_vs_published.json ] || touch $RB/A_repro.SKIP      # one attempt only
  fi
  [ -s $RB/B_bnb4/model/config.json ] || have routeB || [ -e $RB/B_bnb4.SKIP ] || RB_TIMEOUT=5400 bash $W/bundle/routeB_family.sh $FAM $REPO $BASE "$EDITDIR" B
  [ -s $RB/A_repro_vs_published.json ] && drop_weights routeB/A_repro/model && say "routeB: A_repro weights deleted after the comparison (hashes kept)"
else
  say "FAIL routeB: no reproduce record next to the edited model"
fi
[ -s $RB/B_bnb4/model/config.json ] && build_bf16 routeB $RB/B_bnb4/model
if have routeB && [ $DRY = 0 ] && [ -s $RB/B_bnb4_vs_published.json ]; then
  drop_weights routeB/B_bnb4/model && say "routeB: B_bnb4 safetensors deleted after GGUF conversion (hashes kept)"
fi
if have routeB || [ $DRY = 1 ]; then
  cell c3B_routeB_bf16 $G/routeB-bf16.gguf "" $LITE
  need c4B_routeB_Q4_K_M $LITE && { build_imatrix routeB; build_level routeB Q4_K_M; }
  cell c4B_routeB_Q4_K_M $G/routeB-Q4_K_M.gguf "" $LITE
  need c4B_routeB_Q4_K_M $LITE || { [ $DRY = 1 ] || { gone "routeB-Q4_K_M.gguf"; gone "routeB-Q8_0.gguf"; }; }
fi
say "route B at full precision and Q4_K_M: $(need c4B_routeB_Q4_K_M $LITE && echo 'NOT complete' || echo done)"
say "QUEUE DONE"
