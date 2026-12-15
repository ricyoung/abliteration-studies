#!/usr/bin/env bash
# Paper 35 main run: record the sha256 of every GGUF file of a family while it exists (level files are deleted after
# their cells). Read-only on the model files; does not touch the queue. Run ON the VM, detached:
#   nohup bash hash_sidecar.sh qwen38 > /dev/null 2>&1 &
# Writes  logs/gguf_hashes_<fam>.log   time, sha256, bytes, mtime, path   (the provenance record)
#         fam/<fam>/gguf/SHA256SUMS    "sha256  /absolute/path"           (read by the harness into each meta.json)
# Why: the harness takes the hash from that SHA256SUMS file, which did not exist on the VM, so the first five cells
# (2026-11-26/27) have gguf_sha256 = null in meta.json. Stop with: touch logs/hash_sidecar_<fam>.STOP
FAM=${1:?family}; W=/workspace/paper35; G=$W/gguf/$FAM; F=$W/fam/$FAM
LOG=$W/logs/gguf_hashes_$FAM.log; SUMS=$F/gguf/SHA256SUMS; SEEN=$W/logs/gguf_hashes_$FAM.seen
mkdir -p $F/gguf; touch $LOG $SUMS $SEEN
while [ ! -f $W/logs/hash_sidecar_$FAM.STOP ]; do
  for f in $G/*.gguf $F/lora/*.gguf; do
    [ -s "$f" ] || continue
    key="$f $(stat -c '%s %Y' "$f" 2>/dev/null)" || continue
    grep -qxF "$key" $SEEN && continue
    [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 20 ] && continue       # still being written or just moved
    h=$(nice -n 10 sha256sum "$f" 2>/dev/null | cut -d' ' -f1); [ -n "$h" ] || continue
    [ "$f $(stat -c '%s %Y' "$f" 2>/dev/null)" = "$key" ] || continue     # changed or deleted while hashing
    echo "$(date -Is) $h $(stat -c '%s %Y' "$f") $f" >> $LOG
    grep -v -F "  $f" $SUMS > $SUMS.new; echo "$h  $f" >> $SUMS.new; mv $SUMS.new $SUMS
    echo "$key" >> $SEEN
  done
  sleep 30
done
