# -*- coding: utf-8 -*-
"""收尾监督器: 等 transformer s0 评测落盘 -> informer tune×2 (bs64) -> informer 4种子
-> transformer 补 s1/s2/s3 (bs128, s0 幂等跳过)。
用法: python -I final_supervisor.py
"""
import os
import subprocess
import sys
import time
import io

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(HERE, 'logs', 'queue.log')
LAST = os.path.join(HERE, 'logs', 'trackA_last.log')
LOCK = os.path.join(HERE, 'logs', 'final.lock')
S0 = os.path.join(HERE, 'results', 'transformer_tuned_s0_结果.json')


def log(msg):
    with io.open(QUEUE, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def run(args):
    tag = ' '.join(args)
    log(f'=== START {tag} {time.strftime("%H:%M:%S")} [final] ===')
    env = dict(os.environ, VRAM_FRAC='0.62')
    with io.open(LAST, 'a', encoding='utf-8', errors='replace') as lf:
        r = subprocess.run(['python', '-I'] + args, cwd=HERE, env=env,
                           stdout=lf, stderr=subprocess.STDOUT)
    status = 'DONE ' if r.returncode == 0 else 'FAIL '
    log(f'=== {status} {tag} {time.strftime("%H:%M:%S")} [final] ===')


def main():
    if os.path.exists(LOCK):
        print('lock exists, abort', flush=True)
        sys.exit(0)
    io.open(LOCK, 'w').write(str(os.getpid()))
    try:
        # 1) 等 s0 评测落盘 (若 20 分钟后仍未落盘, 继续往下走, 之后幂等补跑)
        t0 = time.time()
        while not os.path.exists(S0) and time.time() - t0 < 1200:
            time.sleep(30)
        log(f'=== [final] s0 present={os.path.exists(S0)}, 开始 informer 阶段 {time.strftime("%H:%M:%S")} ===')
        # 2) informer tune (bs64)
        run(['run_baseline.py', '--model', 'informer', '--tune', '--seed', '0'])
        run(['run_baseline.py', '--model', 'informer', '--tune', '--seed', '0', '--lr', '3e-4'])
        # 3) informer 4 种子
        log(f'=== [final] 冻结 informer {time.strftime("%H:%M:%S")} ===')
        with io.open(os.path.join(HERE, 'logs', 'trackA_final.log'), 'a', encoding='utf-8', errors='replace') as lf:
            subprocess.run(['python', '-I', 'final_phase.py', 'informer'],
                           cwd=HERE, env=dict(os.environ, VRAM_FRAC='0.62'),
                           stdout=lf, stderr=subprocess.STDOUT)
        # 4) transformer 补种子 (bs128, 幂等跳过已完成)
        log(f'=== [final] 补 transformer 种子 {time.strftime("%H:%M:%S")} ===')
        with io.open(os.path.join(HERE, 'logs', 'trackA_final.log'), 'a', encoding='utf-8', errors='replace') as lf:
            subprocess.run(['python', '-I', 'final_phase.py', 'transformer'],
                           cwd=HERE, env=dict(os.environ, VRAM_FRAC='0.62'),
                           stdout=lf, stderr=subprocess.STDOUT)
        log(f'=== [final] TRACKFINAL ALL DONE {time.strftime("%Y-%m-%d %H:%M:%S")} ===')
    finally:
        try:
            os.remove(LOCK)
        except OSError:
            pass


if __name__ == '__main__':
    main()
