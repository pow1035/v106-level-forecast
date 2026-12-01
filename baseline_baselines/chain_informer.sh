#!/bin/bash
cd /c/Users/hp/v106-level-forecast/baseline_baselines
count(){ powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -match 'run_baseline|final_phase|trackA2' } | Measure-Object).Count" 2>/dev/null | tr -d '\r'; }
while true; do
  n=$(count); if [ "$n" = "0" ]; then break; fi
  sleep 120
done
echo "=== [chain] GPU idle, launching informer phase $(date +%H:%M:%S) ===" >> logs/queue.log
python -I trackA2_informer.py >> logs/supervisor_out.log 2>&1
echo "=== [chain] informer phase done, filling transformer s0/s1 $(date +%H:%M:%S) ===" >> logs/queue.log
python -I final_phase.py transformer >> logs/trackA_final.log 2>&1
echo "=== [chain] ALL COMPLETE $(date +%H:%M:%S) ===" >> logs/queue.log
