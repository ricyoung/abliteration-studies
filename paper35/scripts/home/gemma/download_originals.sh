#!/usr/bin/env bash
# Paper 35, home machine: download the two original Gemma models at the revisions the A100 used (user's yes,
# 2026-11-29 10:2x PST). hf download into the shared HF cache; log in this folder.
set -uo pipefail
L=/data/heretic_2/35_2611_abliteration_quantization/main_home/gemma/download.log
export HF_HOME=/data/huggingface HF_HUB_ENABLE_HF_TRANSFER=0
for spec in "google/gemma-4-31B-it 842da3794eaa0b77d5f08bae87a17459d91ff475" "google/gemma-4-26B-A4B-it 4d7ae4984b7db7de8f8457170b3f1a419ee76d52"; do
  set -- $spec
  echo "$(date -Is) start $1 at $2" >> $L
  hf download $1 --revision $2 >> $L 2>&1 && echo "$(date -Is) done $1 ($(du -shL /data/huggingface/hub/models--${1/\//--}/snapshots | cut -f1))" >> $L || echo "$(date -Is) FAIL $1" >> $L
done
echo "$(date -Is) DOWNLOADS DONE" >> $L
