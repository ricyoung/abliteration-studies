#!/bin/bash
# Paper 35 pilot: GGUF ladder for the sham original (hf/orig_sham), same tools and settings as build_gguf.sh.
set -u
P=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b
LC=/data/heretic_2/llama.cpp; BIN=$LC/build-cpu/bin
V=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python
CALIB=/data/heretic_2/gguf/calib/calibration_datav3.txt
export PYTHONPATH=$LC/gguf-py LD_LIBRARY_PATH=$BIN
T=12; mkdir -p $P/gguf/sham; O=$P/gguf/sham/Qwen3.5-4B-sham
log() { echo "$(date '+%F %T') $*" | tee -a $P/logs/build_gguf.log; }
[ -s $O-bf16.gguf ] || { log "sham: convert bf16"; $V $LC/convert_hf_to_gguf.py $P/hf/orig_sham --outtype bf16 --outfile $O-bf16.gguf > $P/logs/sham_convert.log 2>&1 || { log "sham convert FAILED"; exit 1; }; }
[ -s $O-Q8_0.gguf ] || { log "sham: Q8_0"; $BIN/llama-quantize $O-bf16.gguf $O-Q8_0.gguf Q8_0 $T > $P/logs/sham_Q8_0.log 2>&1 || { log "sham Q8_0 FAILED"; exit 1; }; }
[ -s $O-imatrix.gguf ] || { log "sham: imatrix"; $BIN/llama-imatrix -m $O-Q8_0.gguf -f $CALIB -o $O-imatrix.gguf -ngl 0 -t $T -c 512 > $P/logs/sham_imatrix.log 2>&1 || { log "sham imatrix FAILED"; exit 1; }; }
[ -s $O-Q6_K.gguf ] || { log "sham: Q6_K (static)"; $BIN/llama-quantize $O-bf16.gguf $O-Q6_K.gguf Q6_K $T > $P/logs/sham_Q6_K.log 2>&1 || log "sham Q6_K FAILED"; }
for q in Q5_K_M Q4_K_M IQ4_XS Q3_K_M IQ3_M IQ2_M Q2_K; do
  [ -s $O-$q.gguf ] || { log "sham: $q"; $BIN/llama-quantize --imatrix $O-imatrix.gguf $O-bf16.gguf $O-$q.gguf $q $T > $P/logs/sham_$q.log 2>&1 || log "sham $q FAILED"; }
done
( cd $P/gguf && sha256sum sham/*.gguf >> $P/gguf/SHA256SUMS )
log "SHAM BUILD DONE"
