#!/bin/bash
# valonly_pool_1207.sh: 16成员VALONLY前向串行(臂F前置, MPS单进程)
PY=/Users/c/V106_venv/bin/python
OUT="/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1"
run(){ TAG=$1; shift
  if [ -f "$OUT/valpred_${TAG}.npz" ]; then echo "skip $TAG"; return; fi
  env FLOOR=1 HQRY=2 VALONLY=1 TAG="$TAG" DEV=mps DATA=/Users/c/v106_github/data/run5b_data.npz TEACHER_NPZ=/Users/c/v106_github/baseline_baselines/r729r_born.npz OUTDIR="$OUT" "$@" "$PY" -I /Users/c/v106_github/scripts/v106_itf_tokmech.py 2>&1 | grep -E "VALONLY|Error|Traceback" | head -2
}
for i in 1 2 3 4 5 6 7; do run itfhq_s$i; done
for i in 0 1 2; do run itfnoenc_s$i NOENC=1; done
for i in 0 1 2; do run itfsplit3_s$i FTSPLIT=3; done
for i in 0 1 2; do run itfdrvaux_s$i DRVAUX=1; done
echo "=== VALONLY pool done ==="
