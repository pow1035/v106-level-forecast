# -*- coding: utf-8 -*-
"""运行单个 baseline: python run_baseline.py --model dlinear --seed 0

模型代码: vendor/tslib_models/*.py == TSLib 官方实现 (逐字拷贝, 仅改 import)
          LSTM: torch.nn.LSTM (PyTorch 官方模块) + 与其余模型相同的训练外壳
          Ridge: sklearn.linear_model.Ridge
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common            # noqa: E402
import harness           # noqa: E402

from vendor.tslib_models import DLinear as T_DLinear
from vendor.tslib_models import Transformer as T_Transformer
from vendor.tslib_models import Informer as T_Informer
from vendor.tslib_models import iTransformer as T_iTransformer
from vendor.tslib_models import PatchTST as T_PatchTST


# ---------------------------------------------------------------- 各模型官方配置
# 来源: TSLib scripts/long_term_forecast/**, LTSF-Linear scripts, 各论文默认
CFG = {
    # TSLib DLinear (cure-lab/LTSF-Linear 官方默认: lr 1e-3 / d_model 不适用 / moving_avg 25)
    'dlinear': dict(lr=1e-3, d_model=512, d_ff=512, e_layers=2, n_heads=8,
                    dropout=0.1, moving_avg=25, individual=False, lradj='type1', bs=1024),
    # TSLib Transformer (ETTh 官方脚本: e_layers 2, d_model 512, d_ff 2048, n_heads 8, lr 1e-4)
    'transformer': dict(lr=1e-4, d_model=512, d_ff=2048, e_layers=2, n_heads=8,
                        dropout=0.1, lradj='type1', bs=512),
    # TSLib Informer (ETTh 官方: e_layers 2, d_model 512, d_ff 2048, n_heads 8, lr 1e-4, distil=True)
    'informer': dict(lr=1e-4, d_model=512, d_ff=2048, e_layers=2, n_heads=8,
                     dropout=0.1, lradj='type1', bs=512),
    # TSLib iTransformer (官方 ETT 脚本: d_model 128, d_ff 128, e_layers 2, n_heads 8, lr 1e-4)
    'itransformer': dict(lr=1e-4, d_model=128, d_ff=128, e_layers=2, n_heads=8,
                         dropout=0.1, lradj='type1', bs=512),
    # TSLib PatchTST (ETTh 官方: e_layers 1-3, d_model 16, n_heads 4-8, patch16 stride8, lr 1e-4)
    'patchtst': dict(lr=1e-4, d_model=16, d_ff=128, e_layers=3, n_heads=4,
                     dropout=0.1, lradj='type1', bs=512, patch_len=16, stride=8),
    # LSTM: torch.nn.LSTM 原生 (2 层, hidden 256) —— 无官方完整实现, 用主流合理配置
    'lstm': dict(lr=1e-3, hidden=256, e_layers=2, dropout=0.1, lradj='type1', bs=512),
}

DEC_MODELS = {'transformer', 'informer'}
MARK_MODELS = {'transformer', 'informer', 'itransformer', 'patchtst'}


def make_cfg(name):
    c = CFG[name]
    ns = Namespace(
        task_name='long_term_forecast', seq_len=common.LOOK, pred_len=common.HOR,
        label_len=common.LABEL_LEN, enc_in=len(common.CHANNELS), dec_in=len(common.CHANNELS),
        c_out=len(common.CHANNELS), factor=1, embed='timeF',
        freq='t',   # TSLib freq_map['t']=5 维 = [minute,hour,dayofweek,dayofmonth,dayofyear]
        activation='gelu', output_attention=False, use_norm=0, distil=True,
        moving_avg=c.get('moving_avg', 25), individual=c.get('individual', False),
        d_layers=1,   # TSLib 官方脚本默认 d_layers=1
    )
    for k in ('d_model', 'd_ff', 'e_layers', 'n_heads', 'dropout'):
        if k in c:
            setattr(ns, k, c[k])
    return ns


# ---------------------------------------------------------------- 前向适配
def pred_dlinear(model, X, M, D):
    # TSLib DLinear 输出 [B, pred_len, C]，取 PV 通道
    return model(X, None, None, None)[:, :, common.PV_IDX]


def pred_transformer(model, X, M, D, label_len=common.LABEL_LEN):
    B = X.shape[0]
    dec_in = torch.zeros(B, label_len + common.HOR, X.shape[2], device=X.device, dtype=X.dtype)
    dec_in[:, :label_len] = X[:, -label_len:]
    o = model(X, M, dec_in, D)
    return o[:, -common.HOR:, common.PV_IDX]


def pred_informer(model, X, M, D, label_len=common.LABEL_LEN):
    return pred_transformer(model, X, M, D, label_len)


def pred_itransformer(model, X, M, D):
    # iTransformer 官方 forward: enc_embedding(x_enc, x_mark_enc)，x_mark 沿变量维拼接。
    # 本仓库按官方行为传入时间特征 (模型内 Linear(seq_len + n_mark, d_model))。
    return model(X, M, None, None)[:, :, common.PV_IDX]


def pred_patchtst(model, X, M, D):
    return model(X, None, None, None)[:, :, common.PV_IDX]


PRED_FN = {
    'dlinear': pred_dlinear,
    'transformer': pred_transformer,
    'informer': pred_informer,
    'itransformer': pred_itransformer,
    'patchtst': pred_patchtst,
}


# ---------------------------------------------------------------- LSTM (PyTorch 原生)
class LSTMBaseline(nn.Module):
    """torch.nn.LSTM 原生层 + 线性头。无第三方完整实现，故用 PyTorch 官方模块组装。"""

    def __init__(self, c_in, hidden, layers, dropout, hor):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, hor)

    def forward(self, x, m=None, d=None):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


def pred_lstm(model, X, M, D):
    return model(X)


# ---------------------------------------------------------------- Ridge
def run_ridge(d, seed, alpha_grid=(0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)):
    """sklearn Ridge, 等价为对偶形式需要 solver='svd'|'cholesky'。
    7×120=840 维 < 108,586 样本, 用 primal cholesky (lsqr 会慢 10x)。
    先标准化特征 (train 统计) 再解, alpha 在 val 上选。"""
    from sklearn.linear_model import Ridge
    Xtr = d['Xtr'].reshape(len(d['Xtr']), -1).astype(np.float32)
    Xva = d['Xva'].reshape(len(d['Xva']), -1).astype(np.float32)
    Xte = d['Xte'].reshape(len(d['Xte']), -1).astype(np.float32)
    zmu = Xtr.mean(0); zsd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - zmu) / zsd; Xva = (Xva - zmu) / zsd; Xte = (Xte - zmu) / zsd
    mt_tr, mt_va = d['mttr'], d['mtva']
    best = (-9e9, None, None)
    for a in alpha_grid:
        r = Ridge(alpha=a, solver='cholesky', tol=1e-4).fit(Xtr, mt_tr)
        v = harness.r2(r.predict(Xva), mt_va)
        if v > best[0]:
            best = (v, a, r)
    v, a, r = best
    mpt = r.predict(Xte)
    # Ridge 无随机性: 4 个种子结果相同（如实标注）
    mpva = r.predict(Xva)
    return dict(
        model=f'Ridge(sklearn, alpha={a}, 7ch×120 flatten)', seed=int(seed), n=len(d['atst']),
        mean_dy30_R2=harness.r2(mpt, d['mtte']),
        dy30_RMSE=harness.rmse(mpt, d['mtte']),
        dy30_MAE=float(np.abs(mpt - d['mtte']).mean()),
        best_val_mean_dy30_R2=float(v), best_ep=-1, alpha=float(a),
        note='Ridge 为确定性闭式解，同数据下 4 个种子输出完全相同 (std=0)',
        history=[],
    ), mpt, mpva, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(CFG) + ['ridge'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epmax', type=int, default=30)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--tag', default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or f'{args.model}_s{args.seed}'
    t0 = time.time()
    d = common.prepare()

    if args.model == 'ridge':
        res, mpt, mpva, val_r2 = run_ridge(d, args.seed)
        val_pred = mpva
    else:
        cfg = make_cfg(args.model)
        if args.model == 'lstm':
            c = CFG['lstm']
            model = LSTMBaseline(len(common.CHANNELS), c['hidden'], c['e_layers'], c['dropout'], common.HOR)
            res, mpt, _ = harness.train_and_eval(
                f'LSTM(torch.nn.LSTM {c["hidden"]}×{c["e_layers"]}, 7ch)', model, d, args.seed,
                device=args.device, lr=c['lr'], bs=c['bs'], epmax=args.epmax,
                patience=args.patience, lradj=c['lradj'], pred_fn=pred_lstm,
            )
        else:
            MOD = {'dlinear': (T_DLinear.Model, pred_dlinear),
                   'transformer': (T_Transformer.Model, pred_transformer),
                   'informer': (T_Informer.Model, pred_informer),
                   'itransformer': (T_iTransformer.Model, pred_itransformer),
                   'patchtst': (T_PatchTST.Model, pred_patchtst)}[args.model]
            cls, fn = MOD
            model = cls(cfg, patch_len=CFG['patchtst']['patch_len'],
                        stride=CFG['patchtst']['stride']) if args.model == 'patchtst' else cls(cfg)
            kw = dict(uses_marks=args.model in MARK_MODELS,
                      uses_decoder=args.model in DEC_MODELS, pred_fn=fn)
            res, mpt, _ = harness.train_and_eval(
                f'{args.model}(TSLib official)', model, d, args.seed,
                device=args.device, lr=CFG[args.model]['lr'], bs=CFG[args.model]['bs'],
                epmax=args.epmax, patience=args.patience, lradj=CFG[args.model]['lradj'], **kw,
            )

    res['tag'] = tag
    res['total_seconds'] = round(time.time() - t0, 1)
    res['channels'] = common.CHANNELS
    res['look'] = common.LOOK
    res['hor'] = common.HOR

    jp = os.path.join(args.out, f'{tag}_结果.json')
    with open(jp, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(args.out, f'{tag}.npz'),
                        anchors=d['atst'], mp=mpt.astype(np.float32),
                        block=d['run'][d['atst']].astype(np.int32))
    print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
          f'val={res["best_val_mean_dy30_R2"]:.4f} ({res["total_seconds"]}s)', flush=True)


if __name__ == '__main__':
    main()
