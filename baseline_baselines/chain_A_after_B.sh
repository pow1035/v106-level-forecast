#!/bin/bash
cd /c/Users/hp/v106-level-forecast/baseline_baselines
until grep -q "TRACK B ALL DONE" logs/queue.log 2>/dev/null; do sleep 60; done
bash run_trackA.sh > /dev/null 2>&1 &
