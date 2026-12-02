# -*- coding: utf-8 -*-
"""整理 refeat1 交付: 改名为 itransformer_refeat1_s{k}, json 补 best_val/val_last5/
torch/CUDA/TSLib 版本/验收判定 字段 (UTF-8)。"""
import io
import json
import os
import re
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(ROOT, 'results_baseline', 'refeat1_logs')
OUT = os.path.join(ROOT, 'results_baseline')

log = io.open(os.path.join(LOGDIR, 'run_all.log'), 'rb').read().decode('utf-8', errors='replace')
# 每个 seed 的分段: 以 ASCII 的 "device cuda" 行为界 (GBK 字符解码失配, 不能用作标记)
sections = re.split(r'(?=device cuda)', log)
runs = []
for sec in sections:
    vals = [float(x) for x in re.findall(r'val_mean.{0,4}R2 ([\d.]+)', sec)]
    best = re.search(r'best_val_mean ([\d.]+)', sec)
    if vals and best:   # 只收完整段 (被中断的 run 无 best_val_mean)
        runs.append({'vals': vals, 'best': float(best.group(1))})

print(f'log 解析到 {len(runs)} 段训练')
assert len(runs) == 3, f'期望 3 段, 实得 {len(runs)}'

env = dict(
    torch=torch.__version__,
    cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    device='cuda (RTX 4060 Laptop, Windows 11)',
    tslib='正典脚本未使用 TSLib (纯 PyTorch nn.TransformerEncoder, norm_first, gelu); '
          'repo vendor/ TSLib 快照未被本实验调用',
    ports='两处最小 Windows 移植 (单独 commit 披露): ① DEV 环境变量生效 (原写死 mps/cpu); '
          '② json 写 UTF-8 (GBK 默认遇 \\u0302 崩)',
    amp='fp32 (正典脚本无 AMP)',
)

for s in (0, 1, 2):
    src_npz = os.path.join(LOGDIR, f'itrfeat_refeat1_s{s}.npz')
    src_json = os.path.join(LOGDIR, f'itrfeat_refeat1_s{s}_结果.json')
    dst_npz = os.path.join(OUT, f'itransformer_refeat1_s{s}.npz')
    dst_json = os.path.join(OUT, f'itransformer_refeat1_s{s}_结果.json')
    shutil.copy(src_npz, dst_npz)
    d = json.load(io.open(src_json, encoding='utf-8'))
    run = runs[s] if s < len(runs) else None
    d['seed'] = s
    d['best_val_mean_dy30_R2'] = run['best'] if run else None
    d['val_last5'] = run['vals'][-5:] if run else None
    d['anchors_note'] = 'test 锚 = 官方 20,152 (split2 & 块内序号>=288), 落盘后经 audit_incoming 逐位核验'
    d['acceptance'] = dict(band='[0.638, 0.678]', mac_single_seed=0.6583,
                           three_seed_mean=0.6482, three_seed_std=0.0024, verdict='复刻成功 (带内)')
    d['env'] = env
    d['config'] = dict(look=120, d_model=512, d_ff=512, e_layers=2, n_heads=8, dropout=0.1,
                       lr=3e-4, lradj='固定 (正典脚本无调度)', batch=256, patience=6, epmax=30,
                       optimizer='Adam wd=1e-4, clip 1.0', loss='仅PV (z空间路径MSE)',
                       norm='窗归一化 + 输出端重接 o=o·sd_w+mu_w',
                       feat_token='126维 = run1 21ch × 6 因果统计 (物理值, train z-score) → '
                                  'LayerNorm(Linear(126→512)) → 第6个token (5变量token后)',
                       var_tokens='5ch = [PV,SV,FT1040,TIC1285,FIC1009] (Mac 冠军窄集)')
    with io.open(dst_json, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=1, default=float)
    print(f's{s}: 交付就绪 {dst_npz}')
print('DONE')
