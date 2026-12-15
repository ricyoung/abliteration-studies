#!/usr/bin/env bash
# Paper 35, revision RR2: Q2_K files of Qwen3.8-27B in which the tensors the edits change (attn_output, ffn_down) are
# stored as q2_K instead of the q3_K that llama.cpp's Q2_K recipe chooses for them ("Q2Kf" = forced). Everything else as
# in the study: llama.cpp 468fde9, each variant's own bf16 file and own importance matrix (copied from the A100), 12
# threads. Usage: bash build.sh "mpoa orig". CPU only, niced. The orig bf16 file is converted here from Qwen/Qwen3.8-27B
# at 1d4bf0f under the folder name the A100 used, and its sha256 is compared with the A100's record.
set -uo pipefail
P=/data/heretic_2/35_2611_abliteration_quantization; W=$P/main_home/forced_q2; A=$P/vm_artifacts; LC=/data/heretic_2/llama.cpp
PY=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python
Q=$LC/build-cpu/bin/llama-quantize; export LD_LIBRARY_PATH=$LC/build-cpu/bin PYTHONPATH=$LC/gguf-py HF_HUB_OFFLINE=1
for v in ${1:?variants}; do
  bf=$W/gguf/$v-bf16.gguf
  if [ $v = orig ] && [ ! -s $bf ]; then
    mkdir -p $W/named; ln -sfn /data/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 $W/named/Qwen3.8-27B
    nice -n 10 ionice -c3 $PY $LC/convert_hf_to_gguf.py $W/named/Qwen3.8-27B --outtype bf16 --outfile $bf.tmp > $W/logs/convert_orig.log 2>&1 && mv $bf.tmp $bf || { echo "$(date -Is) FAIL convert orig"; exit 1; }
    got=$(sha256sum $bf | cut -d' ' -f1); want=$(grep -F "gguf/qwen38/orig-bf16.gguf" $A/sums_qwen38/SHA256SUMS | cut -d' ' -f1)
    [ "$got" = "$want" ] && echo "$(date -Is) orig-bf16: sha256 equal to the A100's ($got)" || echo "$(date -Is) orig-bf16: sha256 DIFFERS: here $got, A100 $want"
  fi
  out=$W/gguf/$v-Q2Kf.gguf; [ -s $out ] && continue
  t0=$(date +%s)
  nice -n 15 $Q --imatrix $A/imatrix_qwen38/$v-imatrix.gguf --tensor-type attn_output=q2_K --tensor-type ffn_down=q2_K \
    $bf $out.tmp Q2_K 12 > $W/logs/quant_${v}_Q2Kf.log 2>&1 && mv $out.tmp $out || { echo "$(date -Is) FAIL quant $v"; continue; }
  echo "$(sha256sum $out | cut -d' ' -f1)  $out" >> $W/gguf/SHA256SUMS
  echo "$(date -Is) built $v-Q2Kf: $(stat -c %s $out) bytes in $(( $(date +%s) - t0 )) s; tensor types: $(grep -oE 'converting to [a-z0-9_]+' $W/logs/quant_${v}_Q2Kf.log | sort | uniq -c | tr '\n' ';')"
done
