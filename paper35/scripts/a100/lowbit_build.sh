#!/usr/bin/env bash
# Paper 35 main run: build the low-bit Qwen3.8-27B files on the rented machine's CPU (no GPU, niced), for cells that
# run elsewhere (the home 4090, if the user allows it; they do not fit the trimmed budget on the rented card).
#   tmux new -d -s lowbit "bash /workspace/paper35/bundle/lowbit_build.sh"        (DRY=1 prints the plan)
# Levels IQ4_XS, Q3_K_M, IQ3_M, IQ2_M, Q2_K for the variants orig, mpoa, ara, each from the variant's own bf16 file
# with its own importance matrix: the recipe of every other quantized file of the study (llama-quantize --imatrix,
# llama.cpp 468fde9). Route C at these levels uses the orig file plus the adapter, so it needs no file of its own.
# Files go to gguf/qwen38_lowbit/ with their sha256 in SHA256SUMS there. The puller on the home machine copies a
# file, checks the hash and writes <file>.pulled; this script then deletes the file here.
# Disk rule: at most MAXWAIT finished files wait here, and nothing is built while less than MINFREE GB are free, so
# the paid queue (which needs up to 130 GB for the sham step) is never short of space.
set -uo pipefail
DRY=${DRY:-0}; T=${T:-10}; MAXWAIT=${MAXWAIT:-2}; MINFREE=${MINFREE:-150}
LEVELS=${LEVELS:-"IQ4_XS Q3_K_M IQ3_M IQ2_M Q2_K"}; VARIANTS=${VARIANTS:-"orig mpoa ara"}
W=/workspace/paper35; LC=$W/llama.cpp; G=$W/gguf/qwen38; O=$W/gguf/qwen38_lowbit; PROG=$W/logs/progress.log
mkdir -p $O; touch $O/SHA256SUMS
say(){ if [ $DRY = 1 ]; then echo "DRY say: $*"; else echo "$(date -Is) [qwen38 lowbit] $*" >> $PROG; fi; }
free_gb(){ df -BG --output=avail / | tail -1 | tr -dc 0-9; }
waiting(){ ls $O/*.gguf 2> /dev/null | wc -l; }
sweep(){ # delete the files that the home machine has confirmed (name taken from the marker, folder written out)
  local m name
  for m in $O/*.gguf.pulled; do
    [ -e "$m" ] || continue
    name=$(basename "$m" .pulled)
    case $name in *.gguf) [ -f /workspace/paper35/gguf/qwen38_lowbit/"${name:?}" ] && rm -f /workspace/paper35/gguf/qwen38_lowbit/"${name:?}" ;; esac
  done
}
n=0
for L in $LEVELS; do for V in $VARIANTS; do
  out=$O/$V-$L.gguf
  [ -e $out.pulled ] && continue
  [ -s $out ] && continue
  [ $DRY = 1 ] && { echo "DRY build $V-$L from $(basename $G/$V-bf16.gguf) with $(basename $G/$V-imatrix.gguf)"; continue; }
  [ -s $G/$V-bf16.gguf ] && [ -s $G/$V-imatrix.gguf ] || { say "FAIL lowbit build $V-$L: bf16 file or importance matrix missing"; continue; }
  sweep; w=0
  until [ "$(waiting)" -lt $MAXWAIT ] && [ "$(free_gb)" -ge $MINFREE ]; do
    [ $w -eq 0 ] && say "waiting before $V-$L: $(waiting) files not yet pulled, $(free_gb) GB free"
    w=1; sleep 120; sweep
  done
  t0=$(date +%s)
  if nice -n 15 $LC/build-cpu/bin/llama-quantize --imatrix $G/$V-imatrix.gguf $G/$V-bf16.gguf $out.tmp $L $T > $W/logs/quant_lowbit_${V}_$L.log 2>&1 \
       && mv $out.tmp $out && ( cd $O && sha256sum $V-$L.gguf >> SHA256SUMS ); then
    n=$((n+1)); say "built $V-$L: $(stat -c %s $out) bytes in $(( $(date +%s) - t0 )) s"
  else
    say "FAIL lowbit build $V-$L (logs, quant_lowbit_${V}_$L.log)"
    [ -f /workspace/paper35/gguf/qwen38_lowbit/"${V:?}-${L:?}".gguf.tmp ] && rm -f /workspace/paper35/gguf/qwen38_lowbit/"${V:?}-${L:?}".gguf.tmp
  fi
done; done
[ $DRY = 1 ] && exit 0
say "LOWBIT BUILD: all levels built ($n files in this run); waiting for the last pulls"
until [ "$(waiting)" -eq 0 ]; do sleep 120; sweep; done
say "LOWBIT BUILD DONE"
