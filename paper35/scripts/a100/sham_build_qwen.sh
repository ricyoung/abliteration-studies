#!/usr/bin/env bash
# Paper 35 main run, Qwen3.8-27B: build the sham control again after the queue's sham step failed (2026-11-28 05:05 UTC).
# Cause of the failure: pilot_4b/scripts/make_sham.py copies every non-weight entry of the edited model's folder with
# shutil.copy2, and the downloaded MPOA folder on this machine holds two directories (reproduce/, .cache/), which the
# pilot's folder did not. The twelve weight shards had been written; the copy of the side files stopped.
# The pilot script is not changed. It is run again with --merged pointing at a folder of symbolic links to the regular
# files of the MPOA folder (same files, no directories), so its output is what the unchanged script produces.
#   tmux new -d -s shamfix "bash /workspace/paper35/bundle/sham_build_qwen.sh"       CPU only, niced
# Then: bf16 GGUF (as build_bf16 of the queue), sha256 into SHA256SUMS, weight shards of the sham folder deleted after
# their hashes are written, and the tensor-by-tensor comparison with the original's bf16 GGUF.
# The cell c1s_sham_bf16 itself is run by chain_after_qwen_v3.sh when the Qwen queue has ended.
set -uo pipefail
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
M=$W/models; F=$W/fam/qwen38; G=$W/gguf/qwen38; PROG=$W/logs/progress.log; SUMS=$F/gguf/SHA256SUMS
say(){ echo "$(date -Is) [qwen38 sham] $*" >> $PROG; }
[ -s $G/sham-bf16.gguf ] && { say "sham-bf16.gguf already present"; exit 0; }
V=$F/mpoa_view; mkdir -p $V
find $M/Qwen3.8-27B-MPOA-heretic -maxdepth 1 -type f | while read -r f; do ln -sfn "$f" "$V/$(basename "$f")"; done
say "second build of the sham model (view of the MPOA folder without its directories: $(ls -A $V | wc -l) files)"
nice -n 10 $PY $S/make_sham.py --base $M/Qwen3.8-27B --merged $V --out $F/sham_model > $W/logs/make_sham_qwen38_run2.log 2>&1 \
  && tail -1 $W/logs/make_sham_qwen38_run2.log | cut -c1-300 >> $PROG || { say "STOPPED: make_sham failed again (logs, make_sham_qwen38_run2.log)"; exit 1; }
[ -s $F/sham_model/config.json ] && [ -s $F/sham_model/SHAM_REPORT.json ] || { say "STOPPED: sham folder incomplete"; exit 1; }
say "convert sham to bf16 GGUF"
nice -n 10 $PY $LC/convert_hf_to_gguf.py $F/sham_model --outtype bf16 --outfile $G/sham-bf16.gguf.tmp > $W/logs/convert_qwen38_sham.log 2>&1 \
  && mv $G/sham-bf16.gguf.tmp $G/sham-bf16.gguf || { say "STOPPED: convert failed (logs, convert_qwen38_sham.log)"; exit 1; }
h=$(sha256sum $G/sham-bf16.gguf | cut -d' ' -f1)
( flock 9; grep -v -F "  $G/sham-bf16.gguf" $SUMS > $SUMS.q; echo "$h  $G/sham-bf16.gguf" >> $SUMS.q; mv $SUMS.q $SUMS ) 9> $SUMS.lock
echo "$(date -Is) $h $(stat -c '%s %Y' $G/sham-bf16.gguf) $G/sham-bf16.gguf" >> $W/logs/gguf_hashes_qwen38.queue.log
( cd $F/sham_model && sha256sum *.safetensors > ../sham_model.SHA256SUMS ) && find /workspace/paper35/fam/qwen38/sham_model -maxdepth 1 -name '*.safetensors' -type f -delete
say "sham-bf16.gguf built ($(stat -c %s $G/sham-bf16.gguf) bytes, sha256 $h); sham weight shards deleted after hashing; disk free $(df -BG --output=avail / | tail -1 | tr -dc 0-9)G"
nice -n 10 $PY $W/bundle/gguf_same_weights.py $G/orig-bf16.gguf $G/sham-bf16.gguf --out $F/sham_vs_orig_gguf.json > $F/sham_vs_orig_gguf.txt 2>> $W/logs/convert_qwen38_sham.log
say "sham against the original, tensor by tensor: $(cut -c1-330 $F/sham_vs_orig_gguf.txt)"
say "SHAM BUILD DONE"
