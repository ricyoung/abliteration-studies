#!/usr/bin/env bash
# Paper 35 RR2: download Qwen/Qwen3.8-27B at the revision the study used (1d4bf0f), user's OK 2026-12-01 ~14:30 PST.
set -uo pipefail
export HF_HOME=/data/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
PY=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/.venv/bin/python
nice -n 10 $PY -I -c "
from huggingface_hub import snapshot_download
p=snapshot_download('Qwen/Qwen3.8-27B', revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0', max_workers=8)
print('DONE', p)
"
