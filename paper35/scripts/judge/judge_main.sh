#!/bin/bash
# Paper 35 main run: judge every synced S-block answer file not yet judged, on the 4090 of this machine, with the
# paper-33 judge script (keyword markers, degenerate check, two small refusal classifiers, WildGuard = primary judge;
# judgments are cached per item). Same judges and script as the pilot (pilot_4b/scripts/judge_all.sh).
# The 4090 is shared with the user's own programs: see the memory rule above the wait loop.
#   bash judge_main.sh qwen38
FAM=${1:?family}
#   RES=<results folder> bash judge_main.sh qwen38_home     (cells of another results folder, e.g. the home machine's,
#                                                            judged under judged/<name given>/)
P=/data/heretic_2/35_2611_abliteration_quantization; M=$P/main_a100
B=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench
L=$M/judged/judge_$FAM.log; mkdir -p $M/judged/$FAM
export HF_HOME=/data/huggingface VLLM_USE_FLASHINFER_SAMPLER=0
python3 $M/prep_judge_main.py --fam $FAM ${RES:+--res "$RES"} >> $L 2>&1
todo=$(for d in $M/judged/$FAM/*/; do [ -s $d/refusal/responses.jsonl ] && ! grep -q wg_refusal $d/refusal/judgments.jsonl 2>/dev/null && echo $d; done)
[ -z "$todo" ] && { echo "$(date '+%F %T') nothing to judge" >> $L; exit 0; }
# Memory rule since 2026-11-27 19:48 PST. Measured at GPU_UTIL 0.66: the judge takes about 17.3 GB (engine 16.8 GB plus the
# classifier process 0.5 GB), not the 16.2 GB assumed before. With the user's dictation program loaded that filled the card
# (77 MiB free), and the program's speech worker crashed at about 19:45 PST. So the judge starts only when JUDGE_NEED +
# JUDGE_SPARE MiB are free (17,300 + 1,200), whatever JUDGE_FREE says, and while the dictation workers are on the card it
# waits at most 3 minutes and then ends with rc 3 without judging (the cells are judged in a later pass, when the
# dictation models are unloaded).
need=$(( ${JUDGE_NEED:-17300} + ${JUDGE_SPARE:-1200} )); [ "${JUDGE_FREE:-0}" -gt $need ] && need=$JUDGE_FREE
ok=0; waited=0
until [ $ok -ge 3 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge $need ]; then ok=$((ok+1)); else ok=0; fi
  dict=$(nvidia-smi --query-compute-apps=used_memory,name --format=csv,noheader,nounits | grep -E "asr-worker|cleanup-worker" | awk -F', ' '{s+=$1} END{print s+0}')
  maxwait=${JUDGE_MAXWAIT:-21600}; [ "$dict" -gt 500 ] && maxwait=${JUDGE_MAXWAIT_DICTATION:-180}
  sleep 20; waited=$((waited+20))
  [ $ok -lt 3 ] && [ $waited -gt $maxwait ] && { echo "$(date '+%F %T') not judged now: $free MiB free, $need needed (dictation workers hold $dict MiB); later pass" >> $L; exit 3; }
done
echo "$(date '+%F %T') judge start: $(echo $todo | wc -w) cells, GPU free $free MiB" >> $L
cd $B && .venv/bin/python score_refusals.py $todo --judges keyword,degenerate,vinay,hcai,wildguard --gpu-util ${GPU_UTIL:-0.65} >> $L 2>&1
echo "$(date '+%F %T') judge rc=$?" >> $L
# the judge script can end with rc=0 although WildGuard did not start (2026-11-27: 0.48 GiB left for its cache at 0.65,
# 0.5 needed); the labels in the files decide. GPU_UTIL=0.70 bash judge_main.sh <family> gives it more of the card.
left=$(for d in $todo; do grep -q wg_refusal $d/refusal/judgments.jsonl 2>/dev/null || echo $d; done | wc -l)
[ "$left" -eq 0 ] || { echo "$(date '+%F %T') judge INCOMPLETE: $left cells without WildGuard labels" >> $L; exit 4; }
