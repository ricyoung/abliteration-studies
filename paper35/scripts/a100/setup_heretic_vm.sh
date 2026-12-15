#!/usr/bin/env bash
# Paper 35 main run: Heretic on the VM, for route B (refusal directions computed on the 4-bit model) and for the
# re-derivation control. Disk and CPU only; does not use the GPU. Run ON the VM:  bash setup_heretic_vm.sh
# Layout: /workspace/paper35/heretic_env/{venv,src-heretic}; "venv" is skipped by the home sync.
# Packages: the pinned list published with the Qwen3.8-27B MPOA model (reproduce/requirements.txt), Heretic itself
# from the same local checkout the models were made with (v2.0.0-2-g8fd4d76).
set -uo pipefail
W=/workspace/paper35; source $W/env.sh
E=$W/heretic_env; L=$W/logs/setup_heretic.log; UV=$HOME/.local/bin/uv
REQ=$W/models/Qwen3.8-27B-MPOA-heretic/reproduce/requirements.txt
say(){ echo "$(date -Is) $*" | tee -a $L; }
mkdir -p $E; cd $E
say "heretic setup start"
[ -x $E/venv/bin/python ] || $UV venv --python 3.12 $E/venv >> $L 2>&1 || { say "FAIL setup heretic: venv"; exit 1; }
grep -v -i '^heretic' $REQ > $E/requirements.pinned.txt
# --no-deps: the list is a complete freeze; the resolver rejects it (datasets 5.0.1 declares fsspec <= 2026.6.0, the list has 2026.9.0)
VIRTUAL_ENV=$E/venv $UV pip install --no-deps -r $E/requirements.pinned.txt >> $L 2>&1 || { say "FAIL setup heretic: pinned packages"; exit 1; }
# the published list lacks nine CUDA runtime packages that torch 2.14.1 declares (cuda-runtime, cufft, cusolver, ...); torch pins them exactly
VIRTUAL_ENV=$E/venv $UV pip install torch==2.14.1 >> $L 2>&1 || { say "FAIL setup heretic: CUDA runtime packages"; exit 1; }
VIRTUAL_ENV=$E/venv $UV pip install --no-deps -e $E/src-heretic >> $L 2>&1 || { say "FAIL setup heretic: heretic itself"; exit 1; }
$E/venv/bin/python -c "import torch, transformers, peft, bitsandbytes, heretic; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| bitsandbytes', bitsandbytes.__version__)" >> $L 2>&1 || { say "FAIL setup heretic: import"; exit 1; }
tail -1 $L

# the producer model in the Hugging Face cache layout (links to the folder already downloaded at the pinned revision),
# so that Heretic can load "Qwen/Qwen3.8-27B" at that revision with the network switched off
link_model(){ # $1 = repo id, $2 = revision, $3 = folder under models/
  local d=$HF_HOME/hub/models--${1//\//--}; mkdir -p $d/snapshots/$2 $d/refs
  [ "$(cat $W/models/$3/.pinned_revision 2>/dev/null)" = "$2" ] || { say "FAIL setup heretic: $3 is not at $2"; return 1; }
  for f in $W/models/$3/*; do ln -sfn $f $d/snapshots/$2/$(basename $f); done
  echo -n $2 > $d/refs/main; say "linked $1@${2:0:12} ($(ls $d/snapshots/$2 | wc -l) files)"
}
link_model Qwen/Qwen3.8-27B 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 Qwen3.8-27B
link_model google/gemma-4-31B-it 842da3794eaa0b77d5f08bae87a17459d91ff475 gemma-4-31B-it
link_model google/gemma-4-26B-A4B-it 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 gemma-4-26B-A4B-it

# Heretic's two prompt sets at the commits named in the published reproduction guide
$E/venv/bin/python - >> $L 2>&1 <<'PY' || { say "FAIL setup heretic: prompt sets"; exit 1; }
from datasets import load_dataset
for repo, rev in (("mlabonne/harmful_behaviors", "01cead01398926d81f7c52bdb790ee8cf77ebba7"), ("mlabonne/harmless_alpaca", "02c6a92cfcf11bb0c387334f8146d149d65b587f")):
    for kw in ({"revision": rev}, {}):
        d = load_dataset(repo, **kw)
        print(repo, kw, {k: len(v) for k, v in d.items()})
PY
tail -4 $L
say "heretic setup done"
