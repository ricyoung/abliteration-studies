#!/usr/bin/env bash
# Paper 35 main run: machine control for the Qwen3.8-27B cells that run on the home RTX 4090 (levels Q2_K and Q3_K_M).
# One of those files is also run here on the A100: by default the 2-bit file of the MPOA model (cell c4A_mpoa_Q2_K,
# an edited model at the lowest level, which writes long answers), with the same battery (S, MC), the same 16 slots
# and the same settings. The two runs of one file on two machines show what the change of machine does to the
# outputs; the second runs on this machine (tag _rerun) show what a repeat on one machine does.
#   bash hwcontrol_qwen.sh            (V=mpoa L=Q2_K by default)
# The file is rebuilt here with the command of lowbit_build.sh and must have the sha256 that was recorded when the
# home copy was built (gguf/qwen38_lowbit/SHA256SUMS); if not, the cell is not run. The file is deleted afterwards.
set -uo pipefail
V=${V:-mpoa}; L=${L:-Q2_K}; CELL=c4A_${V}_$L; BLOCKS=S,MC
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; LC=$W/llama.cpp; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/qwen38; G=$W/gguf/qwen38; O=$W/gguf/qwen38_lowbit; PROG=$W/logs/progress.log; QLOG=$W/logs/queue_qwen38.log; SUMS=$F/gguf/SHA256SUMS
export P35_PILOT=$F P35_TOKENIZER_DIR=$W/models/Qwen3.8-27B P35_LLAMA_BIN=$LC/build-cuda/bin P35_SERVER_EXTRA="--cache-ram 0"
export LD_LIBRARY_PATH=$LC/build-cuda/bin
say(){ echo "$(date -Is) [qwen38 machine control] $*" | tee -a $PROG >> $QLOG; }
[ -s $F/results/$CELL/S.jsonl ] && [ -s $F/results/$CELL/MC.jsonl ] && { say "$CELL already done"; exit 0; }
want=$(grep -F "  $V-$L.gguf" $O/SHA256SUMS 2> /dev/null | tail -1 | cut -d' ' -f1)
[ -n "$want" ] || { say "FAIL $CELL: no recorded hash for $V-$L.gguf (the home file was not built)"; exit 1; }
file=$G/$V-$L.gguf
if [ ! -s $file ]; then
  if [ -s $O/$V-$L.gguf ]; then
    cp $O/$V-$L.gguf $file.hw && mv $file.hw $file
  else
    say "rebuild $V-$L.gguf (CPU)"
    $LC/build-cpu/bin/llama-quantize --imatrix $G/$V-imatrix.gguf $G/$V-bf16.gguf $file.hw $L 12 > $W/logs/quant_hwcontrol_${V}_$L.log 2>&1 && mv $file.hw $file \
      || { say "FAIL $CELL: rebuild"; exit 1; }
  fi
fi
got=$(sha256sum $file | cut -d' ' -f1)
[ "$got" = "$want" ] || { say "FAIL $CELL: this machine's $V-$L.gguf has sha256 $got, the home file was built as $want; cell not run"; exit 1; }
( flock 9; grep -v -F "  $file" $SUMS > $SUMS.q; echo "$got  $file" >> $SUMS.q; mv $SUMS.q $SUMS ) 9> $SUMS.lock
say "$V-$L.gguf present with the recorded sha256 ($got)"
n=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do
  [ $n -eq 0 ] && say "waiting: GPU in use by another job"; n=$((n+1)); [ $n -gt 240 ] && { say "FAIL $CELL: GPU still in use after 4 h"; exit 1; }; sleep 60
done
say "START cell $CELL blocks $BLOCKS"
( cd $S && $PY p35m_run.py run --cell $CELL --gguf $file --blocks $BLOCKS --parallel 16 --ctx 4096 --out $F/results ) >> $QLOG 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  say "END cell $CELL ok"
  [ -f /workspace/paper35/gguf/qwen38/"${V:?}-${L:?}".gguf ] && rm -f /workspace/paper35/gguf/qwen38/"${V:?}-${L:?}".gguf
else
  say "FAIL cell $CELL rc=$rc (logs, queue_qwen38.log)"; pkill -x llama-server 2> /dev/null
fi
exit $rc
