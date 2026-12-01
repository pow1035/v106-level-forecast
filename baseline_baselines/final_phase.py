# -*- coding: utf-8 -*-
"""冻结阶段编排: 读 results/tune/ 的 val 结果 → 每模型选 val 最优配置 →
seed0 复用 tune ckpt 只评 test; seeds 1-3 用冻结配置训练+评 test。
选择只看 best_val_mean_dy30_R2, test 数字不参与任何决策 (v2 规则)。

幂等: 若 results/{model}_tuned_s{k}_结果.json 已存在且 config.grid_key 与所选配置一致,
直接跳过 (避免 trackA 的 lstm 补跑后重复训练 trackB 已完成的 4 种子)。

用法: python -I final_phase.py transformer informer
"""
import io
import json
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def select(model):
    best = (-9.0, None, None)
    for f in glob.glob(os.path.join(HERE, 'results', 'tune', f'{model}_tune_*_结果.json')):
        d = json.load(io.open(f, encoding='utf-8'))
        if not d.get('tune_run'):
            continue
        v = d.get('best_val_mean_dy30_R2', -9.0)
        if v > best[0]:
            best = (v, d['config']['grid_key'], f)
    return best


def already_done(model, key, seed):
    f = os.path.join(HERE, 'results', f'{model}_tuned_s{seed}_结果.json')
    if not os.path.exists(f):
        return False
    try:
        d = json.load(io.open(f, encoding='utf-8'))
        return d.get('config', {}).get('grid_key') == key
    except Exception:
        return False


def grid_to_args(key):
    args = []
    for part in key.split('_'):
        if part.startswith('lr'):
            args += ['--lr', part[2:]]
        elif part.startswith('h'):
            args += ['--hidden', part[1:]]
        elif part.startswith('dm'):
            args += ['--dmodel', part[2:]]
    return args


def main():
    models = sys.argv[1:]
    for model in models:
        v, key, f = select(model)
        if key is None:
            print(f'[SELECT] {model}: 无 tune 结果, 跳过', flush=True)
            continue
        print(f'[SELECT] {model}: grid={key} val={v:.4f} (from {os.path.basename(f)})', flush=True)
        args = grid_to_args(key)
        ckpt = os.path.join(HERE, 'results', 'tune', f'{model}_tune_{key}_s0_best.pt')
        plan = [(0, ['--final-from-tune', ckpt] if os.path.exists(ckpt) else []),
                (1, []), (2, []), (3, [])]
        for s, extra in plan:
            if already_done(model, key, s):
                print(f'[SKIP] {model} s{s}: 已有同配置结果', flush=True)
                continue
            cmd = (['python', '-I', 'run_baseline.py', '--model', model] + args +
                   ['--seed', str(s), '--tag', f'{model}_tuned_s{s}', '--patience', '6'] + extra)
            print('[RUN]', ' '.join(cmd), flush=True)
            r = subprocess.run(cmd, cwd=HERE)
            print(f'[{"OK" if r.returncode == 0 else "FAIL"}] {model} s{s}', flush=True)
    print(f'FINAL PHASE DONE {models}', flush=True)


if __name__ == '__main__':
    main()
