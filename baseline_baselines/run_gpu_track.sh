#!/bin/bash
cd /c/Users/hp/v106-level-forecast/baseline_baselines
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for model in transformer informer; do
  for seed in 0 1 2 3; do
    echo "=== START $model s$seed $(date +%H:%M:%S) [GPU track] ===" >> logs/queue.log
    python -I run_baseline.py --model $model --seed $seed --out results \
      > logs/${model}_s${seed}.log 2>&1 \
      && echo "=== DONE  $model s$seed $(date +%H:%M:%S) ===" >> logs/queue.log \
      || echo "=== FAIL  $model s$seed $(date +%H:%M:%S) ===" >> logs/queue.log
  done
done
echo "=== GPU TRACK ALL DONE $(date) ===" >> logs/queue.log
