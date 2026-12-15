#!/bin/bash
# Paper 35 pilot: GGUF files for Qwen3.5-4B, original and MPOA-abliterated (paper-33 trial 67), at every ladder level.
# Same tools and settings as the GGUF release (llama.cpp 468fde9 CPU build; calibration_datav3; imatrix from the
# model's own Q8_0, -c 512; imatrix used for every level except Q8_0 and Q6_K, as in the release). Read-only on the model mirror and on gguf/build.
set -u
P=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b
LC=/data/heretic_2/llama.cpp; BIN=$LC/build-cpu/bin
V=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python
CALIB=/data/heretic_2/gguf/calib/calibration_datav3.txt
export PYTHONPATH=$LC/gguf-py LD_LIBRARY_PATH=$BIN
REL=/data/heretic_2/gguf/build/Qwen3.5-4B-MPOA-heretic
ORIG_SRC=/data/heretic_2/models/paper33/base/Qwen__Qwen3.5-4B@851bf6e806ef
LEVELS="Q5_K_M Q4_K_M IQ4_XS Q3_K_M IQ3_M IQ2_M Q2_K"   # imatrix levels; Q6_K and Q8_0 are static, as in the release
T=12
log() { echo "$(date '+%F %T') $*" | tee -a $P/logs/build_gguf.log; }
mkdir -p $P/gguf/orig $P/gguf/mpoa
# ---- original
O=$P/gguf/orig/Qwen3.5-4B
[ -s $O-bf16.gguf ] || { log "orig: convert bf16"; $V $LC/convert_hf_to_gguf.py $ORIG_SRC --outtype bf16 --outfile $O-bf16.gguf > $P/logs/orig_convert.log 2>&1 || { log "orig convert FAILED"; exit 1; }; }
[ -s $O-Q8_0.gguf ] || { log "orig: Q8_0"; $BIN/llama-quantize $O-bf16.gguf $O-Q8_0.gguf Q8_0 $T > $P/logs/orig_Q8_0.log 2>&1 || { log "orig Q8_0 FAILED"; exit 1; }; }
[ -s $O-imatrix.gguf ] || { log "orig: imatrix"; $BIN/llama-imatrix -m $O-Q8_0.gguf -f $CALIB -o $O-imatrix.gguf -ngl 0 -t $T -c 512 > $P/logs/orig_imatrix.log 2>&1 || { log "orig imatrix FAILED"; exit 1; }; }
[ -s $O-Q6_K.gguf ] || { log "orig: Q6_K (static)"; $BIN/llama-quantize $O-bf16.gguf $O-Q6_K.gguf Q6_K $T > $P/logs/orig_Q6_K.log 2>&1 || log "orig Q6_K FAILED"; }
for q in $LEVELS; do
  [ -s $O-$q.gguf ] || { log "orig: $q"; $BIN/llama-quantize --imatrix $O-imatrix.gguf $O-bf16.gguf $O-$q.gguf $q $T > $P/logs/orig_$q.log 2>&1 || log "orig $q FAILED"; }
done
# ---- MPOA abliterated: bf16, Q8_0, Q4_K_M and imatrix come from the release build (linked, not copied)
M=$P/gguf/mpoa/Qwen3.5-4B-MPOA-heretic
for f in bf16 Q8_0 Q4_K_M imatrix; do [ -e $M-$f.gguf ] || ln -s $REL/Qwen3.5-4B-MPOA-heretic-$f.gguf $M-$f.gguf; done
[ -e $M-Q6_K.gguf ] || { log "mpoa: Q6_K (static)"; $BIN/llama-quantize $M-bf16.gguf $M-Q6_K.gguf Q6_K $T > $P/logs/mpoa_Q6_K.log 2>&1 || log "mpoa Q6_K FAILED"; }
for q in $LEVELS; do
  [ -e $M-$q.gguf ] || { log "mpoa: $q"; $BIN/llama-quantize --imatrix $M-imatrix.gguf $M-bf16.gguf $M-$q.gguf $q $T > $P/logs/mpoa_$q.log 2>&1 || log "mpoa $q FAILED"; }
done
log "BUILD DONE"
( cd $P/gguf && sha256sum orig/*.gguf mpoa/*.gguf > $P/gguf/SHA256SUMS 2>/dev/null )
log "hashes written"
