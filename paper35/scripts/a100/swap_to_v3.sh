#!/usr/bin/env bash
# Paper 35 main run: replace the running queue (queue_qwen38.sh, v1) by queue_qwen38_v3.sh at a cell boundary.
# Waits for the end of the cell c4A_ara_Q4_K_M (the last cell v1 and v2 have in the same place), then stops the tmux
# session "queue", stops the llama-server v1 has just started for its next cell (at most one minute of work is lost;
# v2 runs that cell later), and starts v2 in a new tmux session "queue". Nothing finished is touched: v2 skips every
# block whose result file exists. Run ON the VM, detached:  tmux new -d -s swap "bash bundle/swap_to_v3.sh"
set -uo pipefail
W=/workspace/paper35; PROG=$W/logs/progress.log
say(){ echo "$(date -Is) $*" >> $PROG; }
bash -n $W/bundle/queue_qwen38_v3.sh || { say "FAIL swap: queue v3 has a syntax error, v1 keeps running"; exit 1; }
until grep -q -E "(END|FAIL) cell c4A_ara_Q4_K_M" $PROG; do sleep 10; done
if grep -q "QWEN QUEUE v3 start" $PROG; then exit 0; fi
tmux kill-session -t queue 2> /dev/null
sleep 2
pkill -x llama-server 2> /dev/null; pkill -x llama-quantize 2> /dev/null; pkill -x llama-imatrix 2> /dev/null
for i in $(seq 1 30); do pgrep -x llama-server > /dev/null || break; sleep 2; done
pgrep -x llama-server > /dev/null && pkill -9 -x llama-server
# a level file v1 was writing when it was stopped is incomplete: remove such temporary files only
find /workspace/paper35/gguf/qwen38 -maxdepth 1 -name '*.gguf.tmp' -type f -delete
# an unfinished cell folder of v1's next cell holds no block results yet; v2 writes into the same folder
say "queue v1 stopped at the cell boundary after c4A_ara_Q4_K_M; queue v3 starts"
tmux new-session -d -s queue "bash $W/bundle/queue_qwen38_v3.sh"
sleep 20
tmux has-session -t queue 2> /dev/null || say "FAIL swap: queue v3 is not running"
