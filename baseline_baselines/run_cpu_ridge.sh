#!/bin/bash
# Ridge ×4 种子: 纯CPU, 与GPU轨道并行; 限制BLAS线程避免挤占GPU轨道
cd /c/Users/hp/v106-level-forecast/baseline_baselines
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for seed in 0 1 2 3; do
  echo "=== START --model ridge --seed $seed $(date +%H:%M:%S) [cpu-ridge] ===" >> logs/queue.log
  python -I run_baseline.py --model ridge --seed $seed --tag ridge_tuned_s$seed --out results \
    > logs/ridge_s${seed}.log 2>&1 \
    && echo "=== DONE  --model ridge --seed $seed $(date +%H:%M:%S) [cpu-ridge] ===" >> logs/queue.log \
    || echo "=== FAIL  --model ridge --seed $seed $(date +%H:%M:%S) [cpu-ridge] ===" >> logs/queue.log
done
echo "=== RIDGE ALL DONE $(date) ===" >> logs/queue.log
