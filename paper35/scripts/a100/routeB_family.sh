#!/usr/bin/env bash
# Paper 35 main run: route B with matched parameters for any family (generic form of routeB_qwen38.sh).
#   bash routeB_family.sh <family> <producer repo id> <producer folder> <published edited folder> B|A
#   e.g. bash routeB_family.sh gemma31 google/gemma-4-31B-it gemma-4-31B-it gemma-4-31B-it-ARA-heretic B
#   B  rebuild from the published reproduce.json with the model loaded in 4-bit (bitsandbytes NF4): the edit is
#      computed on the 4-bit model and merged into the full-precision weights; then compare with the published model.
#   A  re-derivation control: the same record rebuilt at full precision on this machine (needs the whole card).
# The network is switched off for Heretic and the record is patched to model_action = save: nothing can be uploaded.
# Resumable. Lines go to logs/progress.log; a line with FAIL is texted to the user.
# RB_TIMEOUT (seconds, default 28800) limits one rebuild; rc=124 in the FAIL line means the limit was reached.
set -uo pipefail
FAM=${1:?family}; REPO=${2:?producer repo id}; BASEDIR=${3:?producer folder}; PUBDIR=${4:?published edited folder}; MODE=${5:?B or A}
W=/workspace/paper35; source $W/env.sh
PY=$W/venv/bin/python; H=$W/heretic_env/venv/bin; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
F=$W/fam/$FAM; M=$W/models; R=$F/routeB; PROG=$W/logs/progress.log; L=$W/logs/routeB_$FAM.log
BASE=$M/$BASEDIR; case $PUBDIR in /*) PUB=$PUBDIR ;; *) PUB=$M/$PUBDIR ;; esac      # edited model: folder under models/ or an absolute path
say(){ echo "$(date -Is) $*" | tee -a $PROG >> $L; }
mkdir -p $R
[ -s $R/B_bnb4/reproduce.json ] || $PY $W/bundle/routeB_patch_main.py --src $PUB/reproduce/reproduce.json --model $REPO --out $R >> $L 2>&1 || { say "FAIL routeB $FAM: patch of the reproduce record"; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
wait_gpu(){ local ok=0; until [ $ok -ge 3 ]; do if [ "$(free_mib)" -ge $1 ]; then ok=$((ok+1)); else ok=0; fi; sleep 60; done; }
rebuild(){ # $1 = A_repro | B_bnb4, $2 = free GPU memory required (MiB)
  local name=$1
  [ -s $R/$name/model/config.json ] && return 0
  grep -q '"model_action": "save"' $R/$name/reproduce.json || { say "FAIL routeB $FAM $name: reproduce.json is not set to save"; return 1; }
  wait_gpu $2
  say "routeB $FAM START rebuild $name (GPU free $(free_mib) MiB)"
  ( cd $R/$name && timeout ${RB_TIMEOUT:-28800} $H/heretic --reproduce $R/$name/reproduce.json --ignore-mismatches true --model-action save \
      --export-strategy MERGE --save-directory $R/$name/model > output.log 2>&1 < /dev/null )
  local rc=$?
  grep -a -i -E 'hash|refusals|KL divergence' $R/$name/output.log | tail -8 | cut -c1-200 >> $L
  if [ -s $R/$name/model/config.json ]; then say "routeB $FAM END rebuild $name rc=$rc"; else say "FAIL routeB $FAM rebuild $name rc=$rc (logs, routeB folder, output.log)"; return 1; fi
}
compare(){ # $1 = name
  [ -s $R/$1_vs_published.json ] || $PY $S/compare_tensors.py $PUB $R/$1/model --out $R/$1_vs_published.json >> $L 2>&1
  [ -s $R/$1_edit_vs_published.json ] || $PY $S/edit_difference.py $BASE $PUB $R/$1/model $R/$1_edit_vs_published.json >> $L 2>&1
  $PY - >> $PROG 2>> $L <<PY
import json
c = json.load(open("$R/$1_vs_published.json")); keys = {k: v for k, v in c.items() if not isinstance(v, list)}
print("routeB $FAM $1 against the published model:", json.dumps(keys)[:300])
try:
    e = json.load(open("$R/$1_edit_vs_published.json")); print("routeB $FAM $1 edit against the published edit:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "rows"})[:400])
except Exception as x: print("routeB $FAM $1: no edited tensor differs from the published model (", type(x).__name__, ")")
PY
}
case $MODE in
  B) rebuild B_bnb4 45000 && compare B_bnb4 && say "routeB $FAM B_bnb4 DONE" ;;
  A) rebuild A_repro 78000 && compare A_repro && say "routeB $FAM A_repro DONE" ;;
  *) echo "mode must be B or A"; exit 2 ;;
esac
