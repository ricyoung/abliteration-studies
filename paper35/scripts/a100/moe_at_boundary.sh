#!/usr/bin/env bash
# Paper 35 main run: start the MoE edit (moe_edit.sh all) at a cell boundary of the running queue.
#   tmux new -d -s moe "bash bundle/moe_at_boundary.sh 'END cell c1_orig_bf16_rerun' 10800"
# Waits for the given text in logs/progress.log (a line with FAIL for the same cell also counts), then takes the card.
# The queue's next cell waits while GPU memory is in use (up to 4 h), so the time limit must stay well below that.
set -uo pipefail
PAT=${1:?text to wait for}; LIMIT=${2:-10800}
W=/workspace/paper35; PROG=$W/logs/progress.log
n0=$(grep -c -F "$PAT" $PROG)
until [ "$(grep -c -F "$PAT" $PROG)" -gt "$n0" ]; do sleep 3; done
echo "$(date -Is) [gemma26] cell boundary reached ($PAT): the MoE edit takes the card" >> $PROG
bash $W/bundle/moe_edit.sh all $LIMIT
