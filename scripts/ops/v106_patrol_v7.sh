#!/bin/bash
# V106 patrol v7.1 (第二棒 11/30 21:5x 全量重写): v6基础 + caffeinate自动续期 + swap压力 + 电池供电告警
# 背景: 17:36休眠→MPS绞锁事故; str.replace静默失败教训→本文件用Write全量重写(雷#11)
LOG=/tmp/v106_patrol_v7.log
count_mps() { local n=0 pid
  for pid in $(pgrep -f "bin/python -I /tmp/v106" 2>/dev/null); do
    ps -o ucomm= -p "$pid" 2>/dev/null | grep -qi python || continue  # v7.2: 只认真python进程(排除命令文本含模式串的bash/zsh包装壳, 其env可能继承DEV=mps)
    ps -E -p "$pid" 2>/dev/null | grep -q "DEV=mps" && n=$((n+1))
  done
  echo $n; }
count_py() { ps aux | awk -v pat="$1" 'index($0, pat) && $11 ~ /python/ {n++} END{print n+0}'; }
echo "PATROL_V71_START $(date '+%F %H:%M:%S')" >> $LOG
while true; do
  sleep 300
  NOW=$(date '+%F %H:%M:%S')
  # 0a) caffeinate 自动续期(65min窗口, 5min巡检=永不落地)
  if ! pgrep -q caffeinate; then
    nohup caffeinate -is -t 3900 >/dev/null 2>&1 & disown
    echo "ACTION[$NOW]: caffeinate 缺失→已自动拉起(-t 3900)" >> $LOG
  fi
  # 0b) 电池供电告警(AC之外一律报)
  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    echo "ANOMALY[$NOW]: 电池供电! 请插回AC(合盖休眠caffeinate防不住)" >> $LOG
  fi
  # 0c) swap 压力(awk取MB整数, 阈值9216MB)
  SW_MB=$(sysctl -n vm.swapusage | awk -F'used = ' '{split($2,a,"M"); printf "%d", a[1]+0}')
  if [ -n "$SW_MB" ] && [ "$SW_MB" -gt 9216 ] 2>/dev/null; then
    echo "ANOMALY[$NOW]: swap used=${SW_MB}MB >9216MB—内存压力绞锁风险" >> $LOG
  fi
  # 1) MPS 单训练红线
  TOTAL=$(( $(count_mps) + $(count_py "tsfm/venv/bin/python") ))
  if [ "$TOTAL" -ge 2 ]; then
    echo "ANOMALY[$NOW]: MPS并发=$TOTAL (红线=1)" >> $LOG
    for pid in $(pgrep -f "bin/python -I /tmp/v106|tsfm/venv/bin/python" 2>/dev/null); do
      echo "  pid=$pid $(ps -o command= -p $pid 2>/dev/null | head -c 90) DEV=[$(ps -E -p $pid 2>/dev/null | grep -o 'DEV=[a-z]*')]" >> $LOG
    done
  fi
  # 2) Traceback / 挂起(主链+q28+q29+q_final+q31; 挂起判据>25min无新行)
  for LF in /tmp/v106_master_1129.log /tmp/v106_q28_1129.log /tmp/v106_q29_1129.log /tmp/v106_q_final_1130.log /tmp/v106_q31_1129.log /tmp/v106_qm_1130.log /tmp/v106_s2full_1130.log; do
    [ -f "$LF" ] || continue
    grep -q "收工" "$LF" && continue
    if tail -60 "$LF" | grep -q "Traceback"; then
      echo "ANOMALY[$NOW]: Traceback in $LF" >> $LOG; tail -20 "$LF" >> $LOG
    fi
    M=$(( $(date +%s) - $(stat -f %m "$LF") ))
    if [ "$M" -gt 1500 ]; then
      ALIVE=0
      for pat in "loopformer_v2.py" "loopformer_v3.py" "trl_moe_v1.py" "trl_moe_v2.py" "it_feat.py" "dlinear.py"; do
        ALIVE=$((ALIVE + $(count_py "$pat")))
      done
      ALIVE=$((ALIVE + $(count_py "tsfm/venv/bin/python")))
      if [ "$ALIVE" -ge 1 ]; then
        echo "ANOMALY[$NOW]: $LF 已 ${M}s 无新行但训练进程存活(=$ALIVE)—疑似挂起/休眠" >> $LOG
        echo "  处置提示: 若确认MPS绞锁→核PID杀训练python, 顺序链自动前进, ckpt走MODEPRED=test回收" >> $LOG
        tail -4 "$LF" >> $LOG
      fi
    fi
  done
  # 3) 全链完成(q_final链的最终收工标记=主链日志"主链收工"; q28/q29各自标记)
  grep -q "主链收工" /tmp/v106_master_1129.log 2>/dev/null && grep -q "q28收工" /tmp/v106_q28_1129.log 2>/dev/null && grep -q "q29收工" /tmp/v106_q29_1129.log 2>/dev/null && grep -q "q30收工" /tmp/v106_q30_1130.log 2>/dev/null && { echo "CHAIN_ALL_DONE[$NOW]" >> $LOG; exit 0; }
done
