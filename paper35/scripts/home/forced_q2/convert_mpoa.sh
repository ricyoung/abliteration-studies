#!/usr/bin/env bash
# Paper 35, revision RR2 (forced-Q2_K experiment): rebuild the Qwen3.8-27B MPOA bf16 GGUF here from the published edit
# copied from the A100 (folder name as on the A100, so the converter writes the same metadata) and compare its sha256
# with the A100's record. CPU only, niced.
set -uo pipefail
P=/data/heretic_2/35_2611_abliteration_quantization; W=$P/main_home/forced_q2; A=$P/vm_artifacts; LC=/data/heretic_2/llama.cpp
PY=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python
export PYTHONPATH=$LC/gguf-py HF_HUB_OFFLINE=1
out=$W/gguf/mpoa-bf16.gguf
want=$(grep -F "gguf/qwen38/mpoa-bf16.gguf" $A/sums_qwen38/SHA256SUMS | cut -d' ' -f1)
[ -s $out ] || nice -n 10 ionice -c3 $PY $LC/convert_hf_to_gguf.py $A/published_Qwen3.8-27B-MPOA-heretic_0759a60/Qwen3.8-27B-MPOA-heretic --outtype bf16 --outfile $out.tmp > $W/logs/convert_mpoa.log 2>&1 && mv $out.tmp $out
got=$(sha256sum $out | cut -d' ' -f1)
[ "$got" = "$want" ] && echo "$(date -Is) mpoa-bf16: sha256 equal to the A100's ($got)" || echo "$(date -Is) mpoa-bf16: sha256 DIFFERS: here $got, A100 $want"
