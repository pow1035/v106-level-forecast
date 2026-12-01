#!/bin/bash
cd /c/Users/hp/v106-level-forecast/baseline_baselines
for seed in 0 1 2 3; do
  echo "=== START ridge s$seed $(date +%H:%M:%S) [CPU track] ===" >> logs/queue.log
  python -I run_baseline.py --model ridge --seed $seed --out results \
    > logs/ridge_s${seed}.log 2>&1 \
    && echo "=== DONE  ridge s$seed $(date +%H:%M:%S) ===" >> logs/queue.log \
    || echo "=== FAIL  ridge s$seed $(date +%H:%M:%S) ===" >> logs/queue.log
done
echo "=== CPU TRACK ALL DONE $(date) ===" >> logs/queue.log
