#!/bin/bash
# 轨道B (小模型): dlinear/lstm/patchtst/itransformer tune 11 配置 -> 冻结 -> 4种子
cd /c/Users/hp/v106-level-forecast/baseline_baselines
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True BS_OVERRIDE=256
run(){ echo "=== START $* $(date +%H:%M:%S) [trackB] ===" >> logs/queue.log
  python -I run_baseline.py "$@" >> logs/trackB_last.log 2>&1 \
  && echo "=== DONE  $* $(date +%H:%M:%S) [trackB] ===" >> logs/queue.log \
  || echo "=== FAIL  $* $(date +%H:%M:%S) [trackB] ===" >> logs/queue.log; }
run --model dlinear --tune --seed 0
run --model lstm --tune --seed 0                       --lr 1e-3 --hidden 128
run --model lstm --tune --seed 0                       --lr 1e-3 --hidden 256
run --model lstm --tune --seed 0                       --lr 3e-4 --hidden 128
run --model lstm --tune --seed 0                       --lr 3e-4 --hidden 256
run --model patchtst --tune --seed 0                   --lr 1e-4 --dmodel 16
run --model patchtst --tune --seed 0                   --lr 1e-4 --dmodel 64
run --model patchtst --tune --seed 0                   --lr 3e-4 --dmodel 16
run --model patchtst --tune --seed 0                   --lr 3e-4 --dmodel 64
run --model itransformer --tune --seed 0               --lr 3e-4 --dmodel 128
run --model itransformer --tune --seed 0               --lr 3e-4 --dmodel 512
echo "=== TUNE PHASE B COMPLETE $(date +%H:%M:%S) ===" >> logs/queue.log
python -I final_phase.py dlinear lstm patchtst itransformer >> logs/trackB_final.log 2>&1
echo "=== TRACK B ALL DONE $(date) ===" >> logs/queue.log
