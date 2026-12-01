#!/bin/bash
# V106 baseline 正式跑批: 7 模型 × 4 种子 (0/1/2/3), 顺序执行
# 小模型先行, transformer/informer 压轴; 单个失败不阻塞后续
cd /c/Users/hp/v106-level-forecast/baseline_baselines
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results
for model in dlinear lstm itransformer patchtst ridge transformer informer; do
  for seed in 0 1 2 3; do
    echo "=== START $model s$seed $(date +%H:%M:%S) ===" >> logs/queue.log
    python -I run_baseline.py --model $model --seed $seed --out results \
      > logs/${model}_s${seed}.log 2>&1 \
      && echo "=== DONE  $model s$seed $(date +%H:%M:%S) ===" >> logs/queue.log \
      || echo "=== FAIL  $model s$seed $(date +%H:%M:%S) ===" >> logs/queue.log
  done
done
echo "=== ALL DONE $(date) ===" >> logs/queue.log
