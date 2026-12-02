# -*- coding: utf-8 -*-
"""诊断实验(非正式基线): 给官方 Transformer 套上逐窗口归一化,
验证"缺锚定机制"(非表达力)是否是种子方差的根因。

归一化块逐行照抄 vendor/tslib_models/iTransformer.py L51-66 (Non-stationary 式),
产品落 results/diag/, 不进正式表。
用法: python -I diag_revin_transformer.py <seed>
"""
import io
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common          # noqa: E402
import harness         # noqa: E402
import run_baseline as R  # noqa: E402

OUT = os.path.join(HERE, 'results', 'diag')


class RevinWrap(nn.Module):
    """与 vendored iTransformer 相同: 输入按窗口逐通道标准化, 输出按窗口统计反标准化。"""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        x_dec = (x_dec - means) / stdev
        dec_out = self.base(x_enc, x_mark_enc, x_dec, x_mark_dec)
        dec_out = dec_out * stdev[:, 0:1, :].repeat(1, dec_out.shape[1], 1)
        dec_out = dec_out + means[:, 0:1, :].repeat(1, dec_out.shape[1], 1)
        return dec_out


def main(seed):
    os.makedirs(OUT, exist_ok=True)
    d = common.prepare(with_time=True)
    c = R.CFG['transformer']
    tag = f'transformer_revin_diag_s{seed}'
    t0 = time.time()
    model = RevinWrap(R.build_model('transformer'))
    cfg_meta = dict(
        lr=c['lr'], lradj='fixed', patience=6, epmax=30,
        d_model=c['d_model'], d_ff=c['d_ff'], hidden=None,
        loss_mode='mse_on_pv_zspace_path30', amp='bf16-autocast',
        norm='global_z(train_mu_sd) + per-window instance norm (DIAG, copied from vendored iTransformer)',
        grid_key=f"lr{c['lr']:g}",
        diag_note='DIAGNOSTIC ONLY: not an official baseline; tests per-window anchoring vs seed variance',
    )
    res, mpt, _ = harness.train_and_eval(
        f'transformer+revin lr{c["lr"]:g}', model, d, seed,
        device='cuda', lr=c['lr'], bs=c['bs'], epmax=30, patience=6,
        lradj='fixed', uses_marks=True, uses_decoder=True,
        pred_fn=R.pred_transformer, cfg_meta=cfg_meta,
    )
    res['tag'] = tag
    res['total_seconds'] = round(time.time() - t0, 1)
    res['channels'] = common.CHANNELS
    res['look'] = common.LOOK
    res['hor'] = common.HOR
    with open(os.path.join(OUT, f'{tag}_结果.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(OUT, f'{tag}.npz'),
                        anchors=d['atst'], mp=np.asarray(mpt, dtype=np.float32),
                        block=d['run'][d['atst']].astype(np.int32))
    print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
          f'val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]} '
          f'({res["total_seconds"]}s)', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
