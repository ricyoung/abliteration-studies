#!/usr/bin/env bash
# Paper 35 main run: is llama-quantize deterministic on the VM? The Q4_K_M files of the original and MPOA were deleted
# after their cells (2026-11-27) before a hash had been recorded. Build the original's Q4_K_M twice and MPOA's once from
# the same bf16 files and importance matrices, compare hashes and sizes with the sizes in the cells' meta.json.
# CPU only, niced. Run ON the VM. Output: logs/quant_determinism.log. The rebuilt files are deleted at the end.
set -uo pipefail
W=/workspace/paper35; LC=$W/llama.cpp; G=$W/gguf/qwen38; T=$W/gguf/qwen38_check; L=$W/logs/quant_determinism.log
export LD_LIBRARY_PATH=$LC/build-cpu/bin
mkdir -p $T
build(){ nice -n 10 $LC/build-cpu/bin/llama-quantize --imatrix $G/$1-imatrix.gguf $G/$1-bf16.gguf $T/$2.gguf Q4_K_M 12 > $W/logs/quant_check_$2.log 2>&1 \
  && echo "$(date -Is) $2 bytes=$(stat -c %s $T/$2.gguf) sha256=$(sha256sum $T/$2.gguf | cut -d' ' -f1)" >> $L || echo "$(date -Is) FAILED $2" >> $L; }
echo "$(date -Is) start (llama-quantize, 12 threads, same bf16 and importance-matrix files as the queue)" >> $L
build orig orig-Q4_K_M-build1; build orig orig-Q4_K_M-build2; build mpoa mpoa-Q4_K_M-build1
for c in c2_orig_Q4_K_M c4A_mpoa_Q4_K_M; do echo "meta $c gguf_bytes=$(python3 -c "import json;print(json.load(open('$W/fam/qwen38/results/$c/meta.json'))['gguf_bytes'])")" >> $L; done
echo "inputs: $(cd $G && sha256sum orig-imatrix.gguf mpoa-imatrix.gguf | tr '\n' ' ')" >> $L
rm -rf $T; echo "$(date -Is) done, rebuilt files deleted" >> $L
