#!/usr/bin/env bash
# Build the low-bit Gemma files with the importance matrices copied from the A100 (llama.cpp 468fde9, same recipe as
# lowbit_build.sh on the VM). Usage: bash quantize.sh gemma26-ara "Q4_K_M Q2_K Q3_K_M"
# A Q4_K_M build is compared with the A100's recorded hash (tool check) and then deleted.
set -uo pipefail
G=/data/heretic_2/35_2611_abliteration_quantization/main_home/gemma; A=/data/heretic_2/35_2611_abliteration_quantization/vm_artifacts
Q=/data/heretic_2/llama.cpp/build-cpu/bin/llama-quantize; export LD_LIBRARY_PATH=/data/heretic_2/llama.cpp/build-cpu/bin
n=${1:?name}; fam=${n%%-*}; var=${n#*-}; IM=$A/imatrix_$fam/$var-imatrix.gguf
for L in ${2:?levels}; do
  out=$G/gguf/$n-$L.gguf; [ -s $out ] && continue
  t0=$(date +%s)
  nice -n 15 $Q --imatrix $IM $G/gguf/$n-bf16.gguf $out.tmp $L 12 > $G/logs/quant_${n}_$L.log 2>&1 && mv $out.tmp $out || { echo "$(date -Is) FAIL $n $L"; continue; }
  h=$(sha256sum $out | cut -d' ' -f1); echo "$h  $out" >> $G/gguf/SHA256SUMS
  if [ $L = Q4_K_M ]; then
    want=$(grep -F "gguf/$fam/$var-Q4_K_M.gguf" $A/sums_$fam/SHA256SUMS | cut -d' ' -f1)
    [ "$h" = "$want" ] && echo "$(date -Is) $n Q4_K_M rebuilt here: sha256 equal to the A100's (tool check passed)" || echo "$(date -Is) $n Q4_K_M rebuilt here: sha256 DIFFERS (here $h, A100 $want)"
    rm -f /data/heretic_2/35_2611_abliteration_quantization/main_home/gemma/gguf/"${n:?}"-Q4_K_M.gguf
  else echo "$(date -Is) built $n $L: $(stat -c %s $out) bytes in $(( $(date +%s) - t0 )) s"; fi
done
