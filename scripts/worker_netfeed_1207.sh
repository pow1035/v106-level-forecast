#!/bin/bash
# 净进料物理臂执行器(1207): 参数 TAG SEED [额外env k=v...] — env全参数化(事故律: 禁复用他臂worker)
set -u
TAG=$1; SEED=$2; shift 2
PY=/Users/c/V106_venv/bin/python
TR=/Users/c/v106_github/scripts/v106_itf_netfeed.py
DATA=/Users/c/v106_github/data/run5b_data.npz
TEACHER=/Users/c/v106_github/baseline_baselines/r729r_born.npz
OUT="/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1"
if [ -f "$OUT/itrfeat_${TAG}_结果.json" ]; then echo "=== $TAG 已存在,跳过 ==="; exit 0; fi
echo "=== $TAG start $(date '+%m-%d %H:%M:%S') ==="
env FLOOR=1 HQRY=2 NETFEED=1 SEED="$SEED" DEV=mps DATA="$DATA" TEACHER_NPZ="$TEACHER" OUTDIR="$OUT" TAG="$TAG" "$@" "$PY" -I "$TR"
echo "=== $TAG exit=$? end $(date '+%H:%M:%S') ==="
