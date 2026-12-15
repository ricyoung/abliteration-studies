#!/bin/bash
# Paper 35 pilot: judge every S-block answer file not yet judged (paper-33 judge script; judgments are cached per item).
# WildGuard is the primary judge. HarmBench-13B and Qwen3Guard-8B do not fit beside the other programs on the 4090.
P=/data/heretic_2/35_2611_abliteration_quantization/pilot_4b
B=/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench
export HF_HOME=/data/huggingface VLLM_USE_FLASHINFER_SAMPLER=0
python3 $P/scripts/prep_judge.py >> $P/logs/judge_all.log 2>&1
cd $B && .venv/bin/python score_refusals.py $P/judged/* --judges keyword,degenerate,vinay,hcai,wildguard --gpu-util 0.74 >> $P/logs/judge_all.log 2>&1
echo "$(date '+%F %T') judge rc=$?" >> $P/logs/judge_all.log
python3 $P/scripts/analyze_refusal1.py > $P/results/analysis/pilot_refusal_latest.txt 2>&1
