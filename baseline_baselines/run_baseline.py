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


# ---------------------------------------------------------------- 各模型配置
# v2 调参规则 (Mac 审计站转发, 用户已拍板): 架构官方原样, lr 固定不衰减(禁 type1 折半), patience 6
# 网格 (val 上选优, tune seed0; 冻结后 4 种子 test 各评一次):
#   transformer/informer: lr {1e-4, 3e-4}              (TSLib 官方 ETTh 配置不动)
#   itransformer: (Mac 配置 d512, lr3e-4) vs (TSLib 官方 d128, lr3e-4)
#   patchtst: d_model {16,64} × lr {1e-4,3e-4}         (n_heads 对应 4/8)
#   lstm: lr {1e-3,3e-4} × hidden {128,256}            (torch nn.LSTM, 2 层)
#   dlinear: lr 1e-3 固定, moving_avg 25               (Mac 已知好参, 仅去掉 type1)
#   ridge: 确定性闭式解, 无可调
CFG = {
    'dlinear': dict(lr=1e-3, d_model=512, d_ff=512, e_layers=2, n_heads=8,
                    dropout=0.1, moving_avg=25, individual=False, lradj='fixed', bs=1024),
    'transformer': dict(lr=1e-4, d_model=512, d_ff=2048, e_layers=2, n_heads=8,
                        dropout=0.1, lradj='fixed', bs=512),
    'informer': dict(lr=1e-4, d_model=512, d_ff=2048, e_layers=2, n_heads=8,
                     dropout=0.1, lradj='fixed', bs=512),
    'itransformer': dict(lr=3e-4, d_model=128, d_ff=128, e_layers=2, n_heads=8,
                         dropout=0.1, lradj='fixed', bs=512),
    'patchtst': dict(lr=1e-4, d_model=16, d_ff=128, e_layers=3, n_heads=4,
                     dropout=0.1, lradj='fixed', bs=512, patch_len=16, stride=8),
    'lstm': dict(lr=1e-3, hidden=256, e_layers=2, dropout=0.1, lradj='fixed', bs=512),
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
    """sklearn Ridge (solver='cholesky')。批量 alpha 一次 fit:
    sklearn 对 alpha 数组只算一次 Gram 矩阵再解全部方程 —— 与逐 alpha 单独 fit
    数学同解 (同一正规方程 (X^T X + aI) w = X^T y), 仅节省重复分解的时间。
    先标准化特征 (train 统计) 再解, alpha 在 val 上选。"""
    from sklearn.linear_model import Ridge
    Xtr = d['Xtr'].reshape(len(d['Xtr']), -1).astype(np.float32)
    Xva = d['Xva'].reshape(len(d['Xva']), -1).astype(np.float32)
    Xte = d['Xte'].reshape(len(d['Xte']), -1).astype(np.float32)
    zmu = Xtr.mean(0); zsd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - zmu) / zsd; Xva = (Xva - zmu) / zsd; Xte = (Xte - zmu) / zsd
    mt_tr, mt_va = d['mttr'], d['mtva']
    # sklearn 批量 alpha 需要多目标形状: 同一目标复制 n_alphas 列 (每列对应一个 alpha),
    # Gram 只算一次; 每列解 = 对该 alpha 的标准 Ridge 解 (正规方程同解)
    K = len(alpha_grid)
    mt_tr_K = np.repeat(np.asarray(mt_tr)[:, None], K, 1)
    r = Ridge(alpha=np.asarray(alpha_grid, dtype=np.float64), solver='cholesky',
              tol=1e-4).fit(Xtr, mt_tr_K)
    # coef_: (n_alphas, n_features); intercept_: (n_alphas,)
    vals = [harness.r2(Xva @ c + b, mt_va) for c, b in zip(r.coef_, r.intercept_)]
    k = int(np.argmax(vals))
    a = float(alpha_grid[k])
    mpt = Xte @ r.coef_[k] + r.intercept_[k]
    mpva = Xva @ r.coef_[k] + r.intercept_[k]
    v = float(vals[k])
    # Ridge 无随机性: 4 个种子结果相同（如实标注）
    return dict(
        model=f'Ridge(sklearn cholesky batch-alpha, alpha={a}, 7ch×120 flatten)', seed=int(seed), n=len(d['atst']),
        mean_dy30_R2=harness.r2(mpt, d['mtte']),
        dy30_RMSE=harness.rmse(mpt, d['mtte']),
        dy30_MAE=float(np.abs(mpt - d['mtte']).mean()),
        best_val_mean_dy30_R2=v, best_ep=-1, alpha=a,
        note='Ridge 为确定性闭式解，同数据下 4 个种子输出完全相同 (std=0); 批量alpha=与逐alpha同解',
        history=[],
    ), mpt, mpva, v


def build_model(name):
    """按 CFG (+v2 规则) 构建模型实例。"""
    cfg = make_cfg(name)
    if name == 'lstm':
        c = CFG['lstm']
        return LSTMBaseline(len(common.CHANNELS), c['hidden'], c['e_layers'], c['dropout'], common.HOR)
    MOD = {'dlinear': T_DLinear, 'transformer': T_Transformer, 'informer': T_Informer,
           'itransformer': T_iTransformer, 'patchtst': T_PatchTST}[name]
    if name == 'patchtst':
        return MOD.Model(cfg, patch_len=CFG['patchtst']['patch_len'], stride=CFG['patchtst']['stride'])
    return MOD.Model(cfg)


def pred_fn_of(name):
    return {'dlinear': pred_dlinear, 'transformer': pred_transformer, 'informer': pred_informer,
            'itransformer': pred_itransformer, 'patchtst': pred_patchtst, 'lstm': pred_lstm}[name]


def eval_test_only(model, d, name, seed, res_base):
    """从已训好的模型直接评 test 一次 (冻结配置 seed0 复用 tune ckpt 时用)。"""
    import harness as H
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(dev).eval()
    Xte = torch.from_numpy(d['Xte']).to(dev)
    Mte = torch.from_numpy(d['Mte']).to(dev) if name in MARK_MODELS else None
    Dte = torch.from_numpy(d['Mte_dec']).to(dev) if name in DEC_MODELS else None
    fn = pred_fn_of(name)
    outs = []
    with torch.no_grad():
        for k in range(0, len(Xte), 4096):
            with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
                outs.append(fn(model, Xte[k:k+4096],
                               Mte[k:k+4096] if Mte is not None else None,
                               Dte[k:k+4096] if Dte is not None else None).float().cpu().numpy())
    pz = np.concatenate(outs, 0)
    lvl = pz.astype(np.float64) * d['sd_pv'] + d['mu_pv']
    mpt = (lvl - d['pv'][d['atst']][:, None]).mean(1)
    res = dict(res_base)
    res.update(mean_dy30_R2=H.r2(mpt, d['mtte']), dy30_RMSE=H.rmse(mpt, d['mtte']),
               dy30_MAE=float(np.abs(mpt - d['mtte']).mean()), n=len(d['atst']),
               test_eval='single (frozen config, ckpt from tune seed0)')
    return res, mpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(CFG) + ['ridge'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epmax', type=int, default=30)
    ap.add_argument('--patience', type=int, default=6)   # v2 规则: 4→6
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--tag', default=None)
    ap.add_argument('--tune', action='store_true',
                    help='调参模式: 只看 val (test 零接触), 存最优 ckpt, 产物落 <out>/tune/')
    ap.add_argument('--lr', type=float, default=None, help='网格覆盖 lr')
    ap.add_argument('--hidden', type=int, default=None, help='网格覆盖 lstm hidden')
    ap.add_argument('--dmodel', type=int, default=None, help='网格覆盖 d_model (patchtst/itransformer)')
    ap.add_argument('--final-from-tune', default=None,
                    help='冻结模式: seed0 直接用 tune ckpt 评 test (路径), 不重训')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or f'{args.model}_s{args.seed}'
    t0 = time.time()
    d = common.prepare(with_time=args.model != 'ridge')

    # ---- 网格覆盖 (先改 CFG 再 build) ----
    c = CFG.get(args.model, {})
    if os.environ.get('BS_OVERRIDE'):          # 双轨并行时的显存保险: 小模型降 bs
        c['bs'] = int(os.environ['BS_OVERRIDE'])
    if args.lr is not None:
        c['lr'] = args.lr
    if args.hidden is not None:
        c['hidden'] = args.hidden
    if args.dmodel is not None:
        c['d_model'] = args.dmodel
        if args.model == 'patchtst':
            c['n_heads'] = 8 if args.dmodel >= 64 else 4   # d_ff 保持官方 128 不动
        else:
            c['d_ff'] = args.dmodel                        # itransformer: Mac 配置 d_model=d_ff

    grid_key = (f"lr{c.get('lr',0):g}" + (f"_h{c['hidden']}" if 'hidden' in c else '')
                + (f"_dm{c.get('d_model')}" if args.model in ('patchtst', 'itransformer') else ''))
    cfg_meta = dict(
        lr=c.get('lr'), lradj=c.get('lradj', 'fixed'), patience=args.patience, epmax=args.epmax,
        d_model=c.get('d_model'), d_ff=c.get('d_ff'), hidden=c.get('hidden'),
        loss_mode='mse_on_pv_zspace_path30', amp='bf16-autocast',
        norm=('global_z(train_mu_sd) + builtin_instance_norm' if args.model in ('itransformer', 'patchtst')
              else 'global_z(train_mu_sd)'),
        grid_key=grid_key,
    )

    if args.model == 'ridge':
        res, mpt, mpva, val_r2 = run_ridge(d, args.seed)
    elif args.tune:
        # 调参: test 零接触; ckpt 存 tune 目录供冻结后复用
        tout = os.path.join(args.out, 'tune')
        os.makedirs(tout, exist_ok=True)
        ttag = f'{args.model}_tune_{grid_key}_s{args.seed}'
        cfg_meta['tune_provenance'] = f'tune run: grid={grid_key}, seed{args.seed}, val-only (test untouched)'
        model = build_model(args.model)
        res, _, _ = harness.train_and_eval(
            f'{args.model} {grid_key}', model, d, args.seed,
            device=args.device, lr=c['lr'], bs=c['bs'], epmax=args.epmax,
            patience=args.patience, lradj=c['lradj'],
            uses_marks=args.model in MARK_MODELS, uses_decoder=args.model in DEC_MODELS,
            pred_fn=pred_fn_of(args.model),
            save_best=os.path.join(tout, f'{ttag}_best.pt'), skip_test=True, cfg_meta=cfg_meta,
        )
        res['tag'] = ttag
        res['total_seconds'] = round(time.time() - t0, 1)
        jp = os.path.join(tout, f'{ttag}_结果.json')
        with open(jp, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f'[TUNE {ttag}] val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]} '
              f'({res["total_seconds"]}s)', flush=True)
        return
    else:
        cfg_meta['tune_provenance'] = (f'frozen: grid={grid_key} val-selected on tune seed0'
                                       + ('; seed0 ckpt reused' if args.final_from_tune else '')
                                       + '; test single-eval')
        if args.final_from_tune:
            sd = torch.load(args.final_from_tune, map_location='cpu')
            model = build_model(args.model)
            model.load_state_dict(sd['state_dict'])
            res_base = dict(model=f'{args.model} {grid_key}', seed=int(args.seed),
                            best_val_mean_dy30_R2=float(sd.get('val_R2', float('nan'))),
                            best_ep=int(sd.get('best_ep', -1)), train_seconds=0.0,
                            config=cfg_meta, channels=common.CHANNELS, look=common.LOOK, hor=common.HOR,
                            seed_reuse_note='seed0 = tune 阶段已训练的最优权重, 直接评 test (同一次训练, test 只评这一次)')
            res, mpt = eval_test_only(model, d, args.model, args.seed, res_base)
        else:
            model = build_model(args.model)
            res, mpt, _ = harness.train_and_eval(
                f'{args.model} {grid_key}', model, d, args.seed,
                device=args.device, lr=c['lr'], bs=c['bs'], epmax=args.epmax,
                patience=args.patience, lradj=c['lradj'],
                uses_marks=args.model in MARK_MODELS, uses_decoder=args.model in DEC_MODELS,
                pred_fn=pred_fn_of(args.model), cfg_meta=cfg_meta,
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
