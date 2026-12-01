#!/bin/bash
# 轨道A (大模型): transformer/informer tune 4 配置 -> 冻结 -> 4种子 (独占GPU)
# 开头先补跑 B轨 WDDM 冲突时 OOM 失败的 lstm h256/lr1e-3 tune 点, 并用完整网格重选 lstm
cd /c/Users/hp/v106-level-forecast/baseline_baselines
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run(){ echo "=== START $* $(date +%H:%M:%S) [trackA] ===" >> logs/queue.log
  python -I run_baseline.py "$@" >> logs/trackA_last.log 2>&1 \
  && echo "=== DONE  $* $(date +%H:%M:%S) [trackA] ===" >> logs/queue.log \
  || echo "=== FAIL  $* $(date +%H:%M:%S) [trackA] ===" >> logs/queue.log; }

run --model lstm --tune --seed 0 --lr 1e-3 --hidden 256
python -I final_phase.py lstm >> logs/trackA_final.log 2>&1

run --model transformer --tune --seed 0
run --model transformer --tune --seed 0 --lr 3e-4
run --model informer   --tune --seed 0
run --model informer   --tune --seed 0 --lr 3e-4
echo "=== TUNE PHASE A COMPLETE $(date +%H:%M:%S) ===" >> logs/queue.log
python -I final_phase.py transformer informer >> logs/trackA_final.log 2>&1
echo "=== TRACK A ALL DONE $(date) ===" >> logs/queue.log
EOF
bash -n run_trackA.sh && echo "syntax ok"