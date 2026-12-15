#!/usr/bin/env bash
# Paper 35 main run: make the abliterated Gemma-4-26B-A4B (mixture of experts) on the rented machine, because no
# published abliteration of this model exists. Method of Paper 33, unchanged: Heretic 2.0 (same source as the published
# edits), modifier ARA, configs/core_ara.toml (100 trials, 30 startup trials; copy: p33_core_ara.toml), seed 1, then the
# selection rule of Paper 33 (p33_select_trial.py: among complete trials with KL divergence <= 0.1 the one with the
# fewest refusals; ties: lower KL, then lower trial index) and a merged export of the selected trial.
#   bash moe_edit.sh search [limit s]    the search (starts or continues the study in fam/gemma26/edit/search)
#   bash moe_edit.sh select              selection and merged export into fam/gemma26/edit/model, tensor comparison
#   bash moe_edit.sh all [limit s]       search, then select if the search finished
# What Heretic edits on this model (checked on CPU 2026-11-27): self_attn.o_proj and mlp.down_proj (the dense block)
# of each layer. The 128 experts of a layer are two 3-D parameters (experts.gate_up_proj, experts.down_proj), are not
# Linear modules, and are not edited. This is stated in the paper wherever the MoE edit is described.
# Runs alone on the card (the cell queue waits while GPU memory is in use). The network is off for Heretic and the
# action is "save": nothing can be uploaded. Lines go to logs/progress.log; a line with FAIL is texted to the user.
set -uo pipefail
MODE=${1:?search, select or all}; LIMIT=${2:-10800}
W=/workspace/paper35; source $W/env.sh
H=$W/heretic_env/venv/bin; PY=$W/venv/bin/python; S=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b/scripts
REPO=google/gemma-4-26B-A4B-it; BASE=$W/models/gemma-4-26B-A4B-it
E=$W/fam/gemma26/edit; R=$E/search; PROG=$W/logs/progress.log; L=$W/logs/moe_edit.log
say(){ echo "$(date -Is) [gemma26] $*" | tee -a $PROG >> $L; }
stamp(){ while IFS= read -r line; do printf '%s %s\n' "$(date -u +%T)" "$line"; done; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p $R

hold_start(){ # keep 2 GB of the card in use for the whole run, so that the cell queue (which waits while GPU memory is in use) starts no cell in a gap
  touch $E/.hold
  $H/python - $E/.hold > /dev/null 2>&1 <<'PY' &
import os, sys, time, torch
x = torch.empty(2 << 30, dtype=torch.uint8, device="cuda")
t0 = time.time()
while os.path.exists(sys.argv[1]) and time.time() - t0 < 5 * 3600:
    time.sleep(5)
PY
  local n=0; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1900 ] || [ $n -gt 60 ]; do sleep 2; n=$((n+1)); done
}
hold_stop(){ rm -f /workspace/paper35/fam/gemma26/edit/.hold; }
trap hold_stop EXIT

search(){
  cd $R || return 1
  [ -s config.toml ] || cp $W/bundle/p33_core_ara.toml config.toml
  local action=restart; ls checkpoints/*.jsonl > /dev/null 2>&1 && action=continue
  { echo "cmd: heretic --model $REPO --seed 1 --checkpoint-action $action (p33_core_ara.toml)"; echo "start: $(date -Is)"; echo "host: $(hostname)"; } >> meta.txt
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 15 >> gpu.csv 2>&1 &
  local mon=$!
  say "edit search START ($action; time limit $LIMIT s)"
  local t0; t0=$(date +%s)
  timeout $LIMIT $H/heretic --model $REPO --seed 1 --checkpoint-action $action --trial-index 0 --model-action save \
      --export-strategy ADAPTER --save-directory ./adapter_t0 < /dev/null 2>&1 | stamp >> output.log
  local rc=${PIPESTATUS[0]}
  kill $mon 2> /dev/null
  { echo "end: $(date -Is)"; echo "exit_code: $rc"; echo "wall_seconds: $(( $(date +%s) - t0 ))";
    echo "peak_vram_mib: $(awk -F', ' 'NR>1{gsub(/ MiB/,"",$3); if($3+0>m)m=$3+0} END{print m}' gpu.csv)"; } >> meta.txt
  if [ $rc -eq 0 ]; then say "edit search END rc=0 ($(( $(date +%s) - t0 )) s)"; else say "FAIL edit search rc=$rc after $(( $(date +%s) - t0 )) s (rc 124 = time limit; the study can be continued)"; fi
  return $rc
}

select_export(){
  cd $R || return 1
  [ -s $E/model/config.json ] && { say "edit export: model already present"; return 0; }
  $H/python $W/bundle/p33_select_trial.py $R --kl-max 0.1 > selection.txt 2>&1 || { say "FAIL edit select (search folder, selection.txt)"; return 1; }
  local jname p t fin desc
  jname=$(basename "$(ls checkpoints/*.jsonl | head -1)")
  read -r p t fin desc < <($H/python - <<PY
import json
r = json.load(open("$R/selection.json")); s = r.get("selected")
fin = 1 if (r.get("finished") or r.get("n_trials_complete", 0) >= 100) else 0
d = "refusals=%s,KL=%.4f,complete=%s" % (s["refusals_display"], s["kl"], r.get("n_trials_complete")) if s else "none,complete=%s" % r.get("n_trials_complete")
print(s["pareto_position"] if s else -1, s["trial_index"] if s else -1, fin, d)
PY
)
  [ "$fin" = 1 ] || { say "FAIL edit select: the search is not finished ($desc)"; return 1; }
  [ "$p" -ge 0 ] || { say "FAIL edit select: no complete trial with KL <= 0.1 ($desc; selection.txt)"; return 1; }
  say "edit select: trial $t (position $p of the sorted front), $desc"
  local X=$R/reexport_t$t
  mkdir -p $X/checkpoints && cp config.toml $X/config.toml && cp checkpoints/"$jname" $X/checkpoints/"$jname" || return 1
  $H/python $W/bundle/p33_select_trial.py --patch-journal $X/checkpoints/"$jname" --trial-index $p --expect-trial $t >> selection.txt 2>&1 || { say "FAIL edit select: journal patch"; return 1; }
  ( cd $X && $H/heretic --model $REPO --checkpoint-action continue --trial-index $p --model-action save --export-strategy MERGE \
      --save-directory $E/model < /dev/null 2>&1 | stamp > reexport.log )
  [ -s $E/model/config.json ] || { say "FAIL edit export (search folder, reexport_t$t, reexport.log)"; return 1; }
  cp selection.json $E/selection.json
  CUDA_VISIBLE_DEVICES= $PY $S/compare_tensors.py $BASE $E/model --out $E/edit_vs_producer.json >> $L 2>&1
  say "edit export END: $($PY -c "
import json; c = json.load(open('$E/edit_vs_producer.json'))
print({k: c[k] for k in ('tensors_a', 'tensors_b', 'identical', 'different', 'only_a', 'only_b')})" 2>&1 | tail -1); disk free $(df -BG --output=avail / | tail -1 | tr -dc 0-9)G"
}

hold_start
case $MODE in
  search) search ;;
  select) select_export ;;
  all)    search && select_export ;;
  *) echo "mode must be search, select or all"; exit 2 ;;
esac
rc=$?
hold_stop
exit $rc
