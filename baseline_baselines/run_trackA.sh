#!/bin/bash
# 轨道A (大模型): transformer/informer tune 4 配置 -> 冻结 -> 4种子 (独占GPU, bs256省显存)
cd /c/Users/hp/v106-level-forecast/baseline_baselines
export VRAM_FRAC=0.70
run(){ echo "=== START $* $(date +%H:%M:%S) [trackA] ===" >> logs/queue.log
  python -I run_baseline.py "$@" >> logs/trackA_last.log 2>&1 \
  && echo "=== DONE  $* $(date +%H:%M:%S) [trackA] ===" >> logs/queue.log \
  || echo "=== FAIL  $* $(date +%H:%M:%S) [trackA] ===" >> logs/queue.log; }

run --model transformer --tune --seed 0
run --model transformer --tune --seed 0 --lr 3e-4
run --model informer   --tune --seed 0
run --model informer   --tune --seed 0 --lr 3e-4
echo "=== TUNE PHASE A COMPLETE $(date +%H:%M:%S) ===" >> logs/queue.log
python -I final_phase.py transformer informer >> logs/trackA_final.log 2>&1
echo "=== TRACK A ALL DONE $(date) ===" >> logs/queue.log
EOF
bash -n run_trackA.sh && echo "syntax ok"