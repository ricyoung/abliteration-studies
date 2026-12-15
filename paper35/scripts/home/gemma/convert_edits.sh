#!/usr/bin/env bash
# Convert the two edited Gemma models (copied from the A100) to bf16 GGUF with llama.cpp 468fde9 and compare each
# file's sha256 with the hash the A100 recorded (vm_artifacts/sums_*). CPU only, niced.
set -uo pipefail
G=/data/heretic_2/35_2611_abliteration_quantization/main_home/gemma; A=/data/heretic_2/35_2611_abliteration_quantization/vm_artifacts
PY=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python; LC=/data/heretic_2/llama.cpp
export PYTHONPATH=$LC/gguf-py HF_HUB_OFFLINE=1
conv(){ # $1 = name, $2 = model folder, $3 = family, $4 = name on the A100
  local out=$G/gguf/$1-bf16.gguf want got
  want=$(grep -F "gguf/$3/$4-bf16.gguf" $A/sums_$3/SHA256SUMS | cut -d' ' -f1)
  [ -s $out ] || nice -n 10 $PY $LC/convert_hf_to_gguf.py $2 --outtype bf16 --outfile $out.tmp > $G/logs/convert_$1.log 2>&1 && mv $out.tmp $out
  got=$(sha256sum $out | cut -d' ' -f1)
  [ "$got" = "$want" ] && echo "$(date -Is) $1: sha256 equal to the A100's ($got)" || echo "$(date -Is) $1: sha256 DIFFERS: here $got, A100 $want"
}
case ${1:-edits} in
  edits) conv gemma31-ara $A/published_gemma-4-31B-it-ARA-heretic_3a64722/gemma-4-31B-it-ARA-heretic gemma31 ara
         conv gemma26-ara $A/gemma26_ara_edit/model gemma26 ara ;;
  orig)  conv gemma31-orig $G/named/gemma-4-31B-it gemma31 orig
         conv gemma26-orig $G/named/gemma-4-26B-A4B-it gemma26 orig ;;
esac
