# -*- coding: utf-8 -*-
"""任务单追加: d512 正典配置基线 — 7ch 与 11ch 各 3 种子, 检验"配置代差"假设。

配置 (任务单冻结项): LOOK=120, d_model=512, e_layers=2, lr=3e-4, batch=256, PAT=6, EPMAX=30,
仅PV损失, 窗归一化(vendored iT 内置)+输出端重接(内置), val 早停, lr 固定(正典脚本无调度)。
d_ff=512 对齐正典脚本 ITF(FF=512) (TSLib ETT 官方 d512 配 d_ff2048 — 差异在 json 披露)。
优化器: harness AdamW wd=1e-4 (正典脚本 Adam wd=1e-4 — 差异披露)。
模型 = vendored TSLib iTransformer (与 ladder 同一实现, 便于归因)。

判据 (任务单原文): 11ch+d512 显著高于 0.57 → 整条 ladder 被 d128 压着的证据成立,
全部判决需在正典配置下重审。预注册: 3 种子均值 − 对应 d128 臂均值 >= +0.01 即视为"显著高于"。

交付: results_baseline/itransformer_{7ch,11ch}_d512_s{k}.npz/json。
用法: python -I run_it_d512_canon.py <7ch|11ch> [seeds...]  (默认 0 1 2)
"""
import glob
import io
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common          # noqa: E402
import harness         # noqa: E402
from vendor.tslib_models.iTransformer import Model as T_iTransformer  # noqa: E402
from run_it_mech11 import (BASE_CHANNELS, DERIVED, SEEDS_PRIMARY, PRE_REG_DELTA,  # noqa: E402
                           make_cfg, pred_it, r2_of)

OUT = os.path.join(common.ROOT, 'results_baseline')


def d512_cfg(enc_in):
    ns = make_cfg(enc_in)
    ns.d_model = 512
    ns.d_ff = 512           # 对齐正典脚本 ITF FF=512 (TSLib ETT 官方为 2048, 差异披露)
    return ns


@torch.no_grad()
def infer_val(model, d, which):
    model.eval()
    X = torch.from_numpy(d['X' + which]).cuda()
    M = torch.from_numpy(d['M' + which]).cuda()
    outs = []
    for k in range(0, len(X), 512):
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            o = pred_it(model, X[k:k + 512], M[k:k + 512], None)
        outs.append(o.float().cpu().numpy())
    pz = np.concatenate(outs, 0)
    lvl = pz.astype(np.float64) * d['sd_pv'] + d['mu_pv']
    a = d['a' + ('val' if which == 'va' else 'st')]
    return (lvl - d['pv'][a][:, None]).mean(1), a


def run_arm(arm, seeds):
    tag_prefix = f'itransformer_{arm}_d512'
    if arm == '7ch':
        d = common.prepare(with_time=True)
        enc_in = len(BASE_CHANNELS)
        chan_note = '7ch 窄集 (与首批同)'
    else:
        from run_it_mech11 import build_data
        d, dval, meta, run_ = build_data()
        enc_in = len(BASE_CHANNELS) + len(DERIVED)
        chan_note = '11ch = 7 + 4 机理通道 (与 mech11 同数据, dPV 不含)'
    mtte = d['mtte']
    for k in seeds:
        t0 = time.time()
        tag = f'{tag_prefix}_s{k}'
        model = T_iTransformer(d512_cfg(enc_in))
        cfg_meta = dict(
            lr=3e-4, lradj='fixed', patience=6, epmax=30,
            d_model=512, d_ff=512, e_layers=2, n_heads=8, bs=256, wd=1e-4,
            look=common.LOOK, hor=common.HOR,
            loss_mode='mse_on_pv_zspace_path30 (仅PV)',
            norm='包内 mu/sd (train-only) + vendored iT builtin 逐窗归一化(无条件)+输出端重接',
            channels=(list(BASE_CHANNELS) if arm == '7ch' else list(BASE_CHANNELS) + list(DERIVED)),
            channels_note=chan_note,
            optimizer='AdamW wd=1e-4 (正典脚本为 Adam wd=1e-4 — 差异披露)',
            d_ff_note='d_ff=512 对齐正典脚本 ITF(FF=512); TSLib ETT 官方 d512 配 d_ff=2048',
            provenance=('任务单1202 追加: d512/lr3e-4 正典配置首次在 Windows 出现, 检验配置代差假设; '
                        '除容量/lr/bs/PAT 外与 ladder 各臂同实现(vendored iT)+同数据'),
        )
        res, mpt, best_state = harness.train_and_eval(
            f'itransformer {arm} d512 canon s{k}', model, d, k,
            device='cuda', lr=3e-4, bs=256, epmax=30, patience=6,
            lradj='fixed', wd=1e-4, uses_marks=True, uses_decoder=False, pred_fn=pred_it,
            cfg_meta=cfg_meta,
        )
        model.load_state_dict(best_state)
        model_m = model
        # val mp (与其它臂一致的交付字段)
        Xva = torch.from_numpy(d['Xva']).cuda()
        Mva = torch.from_numpy(d['Mva']).cuda()
        outs = []
        with torch.no_grad():
            for kk in range(0, len(Xva), 512):
                with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
                    o = pred_it(model_m, Xva[kk:kk + 512], Mva[kk:kk + 512], None)
                outs.append(o.float().cpu().numpy())
        pzv = np.concatenate(outs, 0)
        lvlv = pzv.astype(np.float64) * d['sd_pv'] + d['mu_pv']
        mp_va = (lvlv - d['pv'][d['aval']][:, None]).mean(1)
        res['tag'] = tag
        res['seed'] = int(k)
        res['total_seconds'] = round(time.time() - t0, 1)
        mp32 = np.asarray(mpt, dtype=np.float32)
        res['mean_dy30_R2_mp32'] = r2_of(mp32.astype(np.float64), mtte)
        with io.open(os.path.join(OUT, f'{tag}_结果.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        np.savez_compressed(os.path.join(OUT, f'{tag}.npz'),
                            pred=mp32,
                            anchors=d['atst'].astype(np.int64),
                            block=d['run'][d['atst']].astype(np.int32),
                            val_pred=mp_va.astype(np.float32),
                            val_anchors=np.asarray(d['aval'], dtype=np.int64))
        print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
              f'val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]} '
              f'({res["total_seconds"]}s)', flush=True)
        d = None  # harness 已释放 host 数组, 下一 seed 重建


def main():
    arm = sys.argv[1] if sys.argv[1] in ('7ch', '11ch') else None
    if arm is None:
        print('用法: python -I run_it_d512_canon.py <7ch|11ch> [seeds...]'); sys.exit(1)
    seeds = [int(x) for x in sys.argv[2:]] or [0, 1, 2]
    os.makedirs(OUT, exist_ok=True)
    run_arm(arm, seeds)


if __name__ == '__main__':
    main()
