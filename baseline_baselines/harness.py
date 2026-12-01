# -*- coding: utf-8 -*-
"""V106 baseline 统一训练/评测外壳 (Windows 正式版)

设计要点
--------
* 模型网络代码一律来自 vendor/ (TSLib 官方实现原样拷贝, 仅改 import 路径), 不修改任何网络结构。
* 本文件只做：数据上卡 → 训练循环 → 早停 → 官方 20,152 锚评测。
* 所有 baseline 共用同一 loss / 同一早停口径 / 同一评测函数, 保证横向可比。

判决口径: mean_dy30_R2 = R²(mp, mt), mp = mean_{h}(pred_level[τ+h] - PV[τ])
"""
import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn

HOR = 30
LOOK = 120


def setup_determinism(seed):
    """种子固定初始化/打乱顺序；允许 cuDNN 自选最快算法 (benchmark=True)。

    说明: 严格位级可复现需 cudnn.deterministic=True, 实测使 Conv1d 反向慢 ~6x
    (0.65s vs 0.11s), 对 7 模型×4 种子的总时长不可接受。协议 (HANDOFF §2) 本身
    已声明 CUDA 下同种子不保证逐位复现, 数字以同协议重跑为准, 故此处取速度。
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def enable_speed():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')


def r2(p, t):
    p = np.asarray(p, np.float64); t = np.asarray(t, np.float64)
    return float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def rmse(p, t):
    p = np.asarray(p, np.float64); t = np.asarray(t, np.float64)
    return float(np.sqrt(((p - t) ** 2).mean()))


def train_and_eval(
    name, model, d, seed, device='cuda', lr=1e-3, wd=1e-4, bs=2048,
    epmax=30, patience=4, lradj='type1', amp=True,
    uses_marks=False, uses_decoder=False, pred_fn=None,
    extra=None,
    save_best=None, skip_test=False, cfg_meta=None,
):
    """统一训练+评测。

    pred_fn(model, X, M, M_dec) -> z 空间 PV 水平路径 [B,30]
    save_best: 若给定, 训练结束把 val 最优 ckpt 存到该路径 (tune 模式用, 供冻结后免重训评 test)
    skip_test: True 时只算 val (调参阶段: 每个配置只看 val, test 零接触)
    cfg_meta:  写入 json 的 config 块 (lr/lradj/d_model/loss_mode/norm/amp/tune_provenance)
    """
    setup_determinism(seed)
    enable_speed()
    dev = torch.device(device if torch.cuda.is_available() else 'cpu')
    # WDDM: GPU 显存按 ~2x 计入系统提交内存, 必须限制显存来避免换页
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('VRAM_FRAC', '0.62')))
    model = model.to(dev)

    Xtr = torch.from_numpy(d['Xtr']).to(dev)
    Ytr = torch.from_numpy(d['Ytr_z']).to(dev)
    Xva = torch.from_numpy(d['Xva']).to(dev)
    Xte = torch.from_numpy(d['Xte']).to(dev)
    Mtr = torch.from_numpy(d['Mtr']).to(dev) if uses_marks else None
    Mva = torch.from_numpy(d['Mva']).to(dev) if uses_marks else None
    Mte = torch.from_numpy(d['Mte']).to(dev) if uses_marks else None
    Dtr = torch.from_numpy(d['Mtr_dec']).to(dev) if uses_decoder else None
    Dva = torch.from_numpy(d['Mva_dec']).to(dev) if uses_decoder else None
    Dte = torch.from_numpy(d['Mte_dec']).to(dev) if uses_decoder else None

    # 释放 host 端大数组 (已拷到 GPU); Windows WDDM 下主机内存同样紧张
    for _k in ('Xtr', 'Ytr', 'Xva', 'Xte', 'Mtr', 'Mva', 'Mte', 'Mtr_dec', 'Mva_dec', 'Mte_dec',
               'Ytr_z', 'Yva_z', 'Yte_z', 'Z'):
        if _k in d:
            d[_k] = None
    import gc as _gc; _gc.collect()

    ntr = len(Xtr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler('cuda', enabled=False)   # bf16 不需要 loss scaling

    mu_pv, sd_pv = d['mu_pv'], d['sd_pv']
    pv = d['pv']
    atrn, aval, atst = d['atrn'], d['aval'], d['atst']

    def lr_at(epoch):
        if lradj == 'type1':
            return lr * (0.5 ** (epoch - 1))
        if lradj == 'type3':
            return lr if epoch < 3 else lr * (0.9 ** (epoch - 3))
        return lr

    _chunk = int(os.environ.get('INFER_BS', '512'))   # informer 的 ProbAttention K_sample 随 batch 爆炸, 设 64
    @torch.no_grad()
    def infer(X, M, D):
        model.eval()
        outs = []
        for k in range(0, len(X), _chunk):
            xb = X[k:k + _chunk]
            mb = M[k:k + _chunk] if M is not None else None
            db = D[k:k + _chunk] if D is not None else None
            with torch.amp.autocast('cuda', enabled=amp, dtype=torch.bfloat16):
                o = pred_fn(model, xb, mb, db)
            outs.append(o.float().cpu().numpy())
        return np.concatenate(outs, 0)

    def mp_of(pz, anchors):
        lvl = pz.astype(np.float64) * sd_pv + mu_pv
        return (lvl - pv[anchors][:, None]).mean(1)

    best = (-9e9, None, -1)
    bad = 0
    hist = []
    t0 = time.time()
    for ep in range(1, epmax + 1):
        te = time.time()
        model.train()
        perm = torch.randperm(ntr, device=dev)
        tot = 0.0
        nb = 0
        for k in range(0, ntr, bs):
            sel = perm[k:k + bs]
            xb = Xtr[sel]
            yb = Ytr[sel]
            mb = Mtr[sel] if Mtr is not None else None
            db = Dtr[sel] if Dtr is not None else None
            with torch.amp.autocast('cuda', enabled=amp, dtype=torch.bfloat16):
                o = pred_fn(model, xb, mb, db)
                loss = ((o - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(sel)
            nb += 1
        ov = infer(Xva, Mva, Dva)
        mp = mp_of(ov, aval)
        v = r2(mp, d['mtva'])
        star = ''
        if v > best[0]:
            best = (v, copy.deepcopy({k_: t_.detach() for k_, t_ in model.state_dict().items()}), ep)
            bad = 0
            star = ' ★'
        else:
            bad += 1
        hist.append({'ep': ep, 'train_mse_z': round(tot / ntr, 6), 'val_mean_dy30_R2': round(v, 4)})
        print(f'ep{ep} train_mse={tot/ntr:.6f} val_R2={v:.4f}{star} ({time.time()-te:.1f}s) '
              f'vram={torch.cuda.max_memory_allocated()/1e9:.1f}G', flush=True)
        if bad >= patience:
            print('early stop', flush=True)
            break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        nl = lr_at(ep + 1)
        for g in opt.param_groups:
            g['lr'] = nl

    if best[1] is None:
        best = (float('nan'), {k_: t_.detach() for k_, t_ in model.state_dict().items()}, -1)
    model.load_state_dict(best[1])
    if save_best:
        torch.save({'state_dict': best[1], 'val_R2': float(best[0]), 'best_ep': int(best[2]),
                    'seed': int(seed)}, save_best)

    if skip_test:
        # 调参模式: test 零接触, 只留 val 轨迹
        res = dict(
            model=name, seed=int(seed), n=0,
            mean_dy30_R2=None, dy30_RMSE=None, dy30_MAE=None,
            best_val_mean_dy30_R2=float(best[0]), best_ep=int(best[2]),
            train_seconds=round(time.time() - t0, 1), history=hist,
            test_skipped=True, tune_run=True,
        )
        if cfg_meta:
            res['config'] = cfg_meta
        if extra:
            res.update(extra)
        return res, None, best[1]

    mpt = mp_of(infer(Xte, Mte, Dte), atst)
    res = dict(
        model=name, seed=int(seed), n=len(atst),
        mean_dy30_R2=r2(mpt, d['mtte']),
        dy30_RMSE=rmse(mpt, d['mtte']),
        dy30_MAE=float(np.abs(mpt - d['mtte']).mean()),
        best_val_mean_dy30_R2=float(best[0]),
        best_ep=int(best[2]),
        train_seconds=round(time.time() - t0, 1),
        history=hist,
    )
    if cfg_meta:
        res['config'] = cfg_meta
    if extra:
        res.update(extra)
    return res, mpt, best[1]
