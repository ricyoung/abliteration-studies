#!/usr/bin/env bash
# Paper 35 main run, Qwen3.8-27B, phase 1: original, MPOA route A (abliterate, then quantize), MPOA route C
# (quantized original + the edit as a full-precision adapter) and ARA route A. Route B, the sham control and the
# noise-floor reruns are phase 2 (separate script).
# Run ON the VM inside tmux:  bash /workspace/paper35/bundle/queue_qwen38.sh
# Resumable: every file and every block of every cell is skipped when its result exists. Progress and failures go to
# logs/progress.log (lines with FAIL are texted to the user by status_text.sh on the home machine).
# Settings fixed for ALL cells of the main run (timing tests of 2026-11-26): 16 parallel slots, host prompt cache
# off (--cache-ram 0), llama.cpp 468fde9, greedy, reasoning off, prompts rendered once with the 27B tokenizer.
set -uo pipefail
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/qwen38; G=$W/gguf/qwen38; M=$W/models; CALIB=$W/calib/calibration_datav3.txt
PROG=$W/logs/progress.log; QLOG=$W/logs/queue_qwen38.log
mkdir -p $F/results $F/lora $G
export P35_PILOT=$F P35_TOKENIZER_DIR=$M/Qwen3.8-27B P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0"
export LD_LIBRARY_PATH=$LC/build-cuda/bin
PAR=16
FULL="S,MC,P,SY,M,B,I,O,AYS,T2"; PROB="MC,P,SY,M,B,I,O,AYS,T2"
say(){ echo "$(date -Is) $*" | tee -a $PROG >> $QLOG; }
T=$(nproc)

build_bf16(){ # $1 = variant name, $2 = HF model folder
  [ -s $G/$1-bf16.gguf ] && return 0
  say "build $1: convert to bf16 GGUF"
  $PY $LC/convert_hf_to_gguf.py $M/$2 --outtype bf16 --outfile $G/$1-bf16.gguf.tmp > $W/logs/convert_qwen38_$1.log 2>&1 \
    && mv $G/$1-bf16.gguf.tmp $G/$1-bf16.gguf || { say "FAIL build $1: convert"; return 1; }
}
build_imatrix(){ # $1 = variant; importance matrix from the variant's own Q8_0 file (as in the pilot), on the GPU
  [ -s $G/$1-imatrix.gguf ] && return 0
  [ -s $G/$1-Q8_0.gguf ] || { say "build $1: Q8_0"; $LC/build-cpu/bin/llama-quantize $G/$1-bf16.gguf $G/$1-Q8_0.gguf Q8_0 $T > $W/logs/quant_qwen38_$1_Q8_0.log 2>&1 || { say "FAIL build $1: Q8_0"; return 1; }; }
  say "build $1: importance matrix (GPU, calibration_datav3, -c 512)"
  $LC/build-cuda/bin/llama-imatrix -m $G/$1-Q8_0.gguf -f $CALIB -o $G/$1-imatrix.gguf.tmp -ngl 999 -t 8 -c 512 > $W/logs/imatrix_qwen38_$1.log 2>&1 \
    && mv $G/$1-imatrix.gguf.tmp $G/$1-imatrix.gguf || { say "FAIL build $1: imatrix"; return 1; }
}
build_level(){ # $1 = variant, $2 = level. Q8_0 and Q6_K static, the others with the importance matrix (as in the pilot).
  [ -s $G/$1-$2.gguf ] && return 0
  case $2 in
    Q8_0|Q6_K) $LC/build-cpu/bin/llama-quantize $G/$1-bf16.gguf $G/$1-$2.gguf.tmp $2 $T > $W/logs/quant_qwen38_$1_$2.log 2>&1 ;;
    *) $LC/build-cpu/bin/llama-quantize --imatrix $G/$1-imatrix.gguf $G/$1-bf16.gguf $G/$1-$2.gguf.tmp $2 $T > $W/logs/quant_qwen38_$1_$2.log 2>&1 ;;
  esac && mv $G/$1-$2.gguf.tmp $G/$1-$2.gguf || { say "FAIL build $1: $2"; rm -f $G/$1-$2.gguf.tmp; return 1; }
}
cell(){ # $1 = cell name, $2 = gguf, $3 = lora or "", $4 = block list
  local todo="" b
  for b in ${4//,/ }; do [ -s $F/results/$1/$b.jsonl ] || todo="$todo,$b"; done
  todo=${todo#,}; [ -z "$todo" ] && return 0
  [ -s "$2" ] || { say "FAIL cell $1: file missing $(basename $2)"; return 1; }
  say "START cell $1 blocks $todo"
  ( cd $S && $PY p35m_run.py run --cell $1 --gguf $2 ${3:+--lora $3} --blocks $todo --parallel $PAR --ctx 4096 --out $F/results ) >> $QLOG 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then say "END cell $1 ok"; else say "FAIL cell $1 rc=$rc (see logs, queue_qwen38.log)"; pkill -x llama-server 2>/dev/null; sleep 5; fi
  return $rc
}

need(){ local b; for b in ${2//,/ }; do [ -s $F/results/$1/$b.jsonl ] || return 0; done; return 1; }

rm -f $G/smoke-orig-Q4_K_M-static.gguf      # smoke-test file, not part of the study
say "QWEN PHASE 1 start (parallel $PAR, extra: $P35_SERVER_EXTRA)"
[ -x $LC/build-cuda/bin/llama-imatrix ] || ( cd $LC && cmake --build build-cuda -j $T --target llama-imatrix > $W/logs/cmake_imatrix.log 2>&1 ) || say "FAIL build: llama-imatrix (GPU)"

# ---- 1. full-precision files, the route C adapter, importance matrices
build_bf16 orig Qwen3.8-27B
build_bf16 mpoa Qwen3.8-27B-MPOA-heretic
if [ ! -s $F/lora/mpoa_r3.gguf ]; then
  say "route C adapter: merged minus base on the edited matrices, rank 3"
  $PY $S/extract_lora.py --base $M/Qwen3.8-27B --merged $M/Qwen3.8-27B-MPOA-heretic --out $F/lora/mpoa_r3 --rank 3 --base-name Qwen/Qwen3.8-27B > $W/logs/extract_lora_qwen38_mpoa.log 2>&1 \
    && $PY $LC/convert_lora_to_gguf.py --base $M/Qwen3.8-27B --outtype f32 --outfile $F/lora/mpoa_r3.gguf $F/lora/mpoa_r3 >> $W/logs/extract_lora_qwen38_mpoa.log 2>&1 \
    || say "FAIL route C adapter (logs, extract_lora_qwen38_mpoa.log)"
  tail -1 $W/logs/extract_lora_qwen38_mpoa.log | cut -c1-160 >> $PROG
fi

# ---- 2. first complete comparison: full precision and Q4_K_M, original against MPOA (routes A and C)
cell c1_orig_bf16 $G/orig-bf16.gguf "" $FULL
cell c3A_mpoa_bf16 $G/mpoa-bf16.gguf "" $FULL
build_imatrix orig; build_imatrix mpoa
level_cells(){ # $1 = level, $2 = block list
  local L=$1 B=$2
  if need c2_orig_$L $B || need c4C_orig${L}_lora $B; then build_level orig $L; fi
  if need c4A_mpoa_$L $B; then build_level mpoa $L; fi
  cell c2_orig_$L $G/orig-$L.gguf "" $B
  cell c4A_mpoa_$L $G/mpoa-$L.gguf "" $B
  cell c4C_orig${L}_lora $G/orig-$L.gguf $F/lora/mpoa_r3.gguf $B
  if [ -s $G/ara-bf16.gguf ]; then need c4A_ara_$L $B && build_level ara $L; cell c4A_ara_$L $G/ara-$L.gguf "" $B; fi
  # free the disk: level files are rebuilt from the bf16 file when needed; their sha256 is in each cell's meta.json
  if [ "$L" != "Q8_0" ] && [ -s $F/results/c2_orig_$L/MC.jsonl ] && [ -s $F/results/c4A_mpoa_$L/MC.jsonl ] && [ -s $F/results/c4C_orig${L}_lora/MC.jsonl ]; then
    { [ ! -s $G/ara-bf16.gguf ] || [ -s $F/results/c4A_ara_$L/MC.jsonl ]; } && rm -f $G/orig-$L.gguf $G/mpoa-$L.gguf $G/ara-$L.gguf
  fi
  say "level $L done; disk free $(df -h / | tail -1 | awk '{print $4}')"
}
level_cells Q4_K_M $FULL

# ---- 3. ARA route A joins: full precision, then Q4_K_M
build_bf16 ara Qwen3.8-27B-ARA-heretic
cell c3A_ara_bf16 $G/ara-bf16.gguf "" $FULL
build_imatrix ara
level_cells Q4_K_M $FULL      # runs only the ARA cell now (the others are done)

# ---- 4. the rest of the ladder, most informative levels first
for L in Q8_0 IQ3_M Q2_K Q3_K_M IQ4_XS IQ2_M; do level_cells $L $FULL; done
for L in Q6_K Q5_K_M; do level_cells $L $PROB; done
say "QWEN PHASE 1 DONE"
