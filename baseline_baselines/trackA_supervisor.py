# -*- coding: utf-8 -*-
"""轨道A 监督器: transformer/informer tune 4 配置 -> 冻结 -> 4 种子。
只跑一次; 自持锁防止双开; 子进程用 VRAM_FRAC 环境变量。
用法: python -I trackA_supervisor.py
"""
import os
import subprocess
import sys
import time
import io

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(HERE, 'logs', 'queue.log')
LAST = os.path.join(HERE, 'logs', 'trackA_last.log')
LOCK = os.path.join(HERE, 'logs', 'trackA.lock')


def log(msg):
    with io.open(QUEUE, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def run(args):
    tag = ' '.join(args)
    log(f'=== START {tag} {time.strftime("%H:%M:%S")} [trackA] ===')
    env = dict(os.environ, VRAM_FRAC='0.78')
    with io.open(LAST, 'a', encoding='utf-8', errors='replace') as lf:
        r = subprocess.run(['python', '-I'] + args, cwd=HERE, env=env,
                           stdout=lf, stderr=subprocess.STDOUT)
    status = 'DONE ' if r.returncode == 0 else 'FAIL '
    log(f'=== {status} {tag} {time.strftime("%H:%M:%S")} [trackA] ===')


def main():
    if os.path.exists(LOCK):
        print('lock exists, abort', flush=True)
        sys.exit(0)
    io.open(LOCK, 'w').write(str(os.getpid()))
    try:
        run(['run_baseline.py', '--model', 'transformer', '--tune', '--seed', '0'])
        run(['run_baseline.py', '--model', 'transformer', '--tune', '--seed', '0', '--lr', '3e-4'])
        run(['run_baseline.py', '--model', 'informer', '--tune', '--seed', '0'])
        run(['run_baseline.py', '--model', 'informer', '--tune', '--seed', '0', '--lr', '3e-4'])
        log(f'=== TUNE PHASE A COMPLETE {time.strftime("%H:%M:%S")} ===')
        log(f'=== START final_phase transformer informer {time.strftime("%H:%M:%S")} [trackA] ===')
        with io.open(os.path.join(HERE, 'logs', 'trackA_final.log'), 'a', encoding='utf-8', errors='replace') as lf:
            subprocess.run(['python', '-I', 'final_phase.py', 'transformer', 'informer'],
                           cwd=HERE, stdout=lf, stderr=subprocess.STDOUT)
        log(f'=== TRACK A ALL DONE {time.strftime("%Y-%m-%d %H:%M:%S")} ===')
    finally:
        try:
            os.remove(LOCK)
        except OSError:
            pass


if __name__ == '__main__':
    main()
