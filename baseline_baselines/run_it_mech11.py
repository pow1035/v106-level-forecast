# -*- coding: utf-8 -*-
"""任务单 1202: iTransformer + 机理通道消融 (7→11 通道)。

唯一变量 = 输入通道 7→11, 追加 4 条因果机理列 (逐分钟预计算, train 段 z-score):
  1. dev   = PV - SV
  2. u     = ΔPV × chord(h);  ΔPV 首分钟(run 内)取 0;  h = clip(PV,.5,100)/100*2.3;  chord = 2√(h(2.3-h))
  3. devI9  = dev 的 9 分钟 run 内滚动均值 (run 首窗口收缩窗均值)
  4. devI18 = dev 的 18 分钟 run 内滚动均值 (同上)

其余全部冻结 = 首批 7ch iT 配置 (commit 97dae0a, 审计 0.5229±0.0061):
  lr 1e-4 / lradj type1 / d_model 128 / d_ff 128 / e_layers 2 / n_heads 8 / bs 512 /
  patience 4 / epmax 30 / wd 1e-4 / LOOK 120 / HOR 30 / 仅PV损失 / 包内窗归一化无条件开。
iTransformer 模型内部一行不改 (vendor 原版)。

预注册判据: 3 种子 (s0/s1/s2, 与首批 iT 同种子集合) 均值 ΔR² ≥ +0.01 → 正结果; 否则报"不可分辨"。
配对分析: 与首批 on-disk control (results/itransformer_s{k}.npz, anchors assert 逐位相等)
逐锚配对 + 块级 bootstrap CI (6 test 块重采样, B=10000, 同锚同序)。
s3 为补充种子 (不参与预注册判据, 仅披露)。

已知坑: 窗归一化对阶跃通道会炸 (val NaN); 本 4 列皆平滑量, 若仍崩 → 窗内截断 ±5σ
(仅派生列, 重跑同种子) 并在 json 披露 window_clip=true。

交付: results_baseline/itransformer_mech11_s{k}.npz (pred/anchors/block/val_pred/val_anchors)
     + 同名 json (mean_dy30_R2, lr/lradj/norm/loss/通道清单) + _配对分析.json。
用法: python -I run_it_mech11.py [seeds...]   (默认 0 1 2 3)
"""
import copy
import io
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common          # noqa: E402
import harness         # noqa: E402
from vendor.tslib_models import iTransformer as T_iTransformer  # noqa: E402

OUT = os.path.join(common.ROOT, 'results_baseline')
CTRL = os.path.join(HERE, 'results', 'itransformer_s{k}.npz')

BASE_CHANNELS = list(common.CHANNELS)
DERIVED = ['mech_dev', 'mech_u', 'mech_devI9', 'mech_devI18']
PV_IDX = 0
LOOK, HOR, LABEL_LEN = common.LOOK, common.HOR, common.LABEL_LEN

# ---- 首批冻结超参 (97dae0a) ----
CFG_IT = dict(lr=1e-4, d_model=128, d_ff=128, e_layers=2, n_heads=8,
              dropout=0.1, lradj='type1', bs=512)
PATIENCE, EPMAX, WD = 4, 30, 1e-4
SEEDS_PRIMARY = [0, 1, 2]
PRE_REG_DELTA = 0.01


def make_cfg(enc_in):
    """逐字对齐首批 make_cfg (97dae0a), 仅 enc_in/dec_in/c_out=11。"""
    return Namespace(
        task_name='long_term_forecast', seq_len=LOOK, pred_len=HOR,
        label_len=LABEL_LEN, enc_in=enc_in, dec_in=enc_in,
        c_out=enc_in, factor=1, embed='timeF', freq='t',
        activation='gelu', output_attention=False, use_norm=0, distil=True,
        moving_avg=25, individual=False, d_layers=1,
        d_model=CFG_IT['d_model'], d_ff=CFG_IT['d_ff'],
        e_layers=CFG_IT['e_layers'], n_heads=CFG_IT['n_heads'],
        dropout=CFG_IT['dropout'],
    )


def pred_it(model, X, M, D):
    """与 run_baseline.pred_itransformer 逐字同式。"""
    return model(X, M, None, None)[:, :, PV_IDX]


def rolling_mean_within_run(x, starts, win):
    """run 内 win 分钟滚动均值, run 首 (win-1) 分钟用收缩窗 (expanding) 均值。"""
    N = len(x)
    P = np.concatenate([[0.0], np.cumsum(x)])          # P[i]=sum(x[:i])
    idx = np.arange(N)
    lo = np.maximum(starts, idx - win + 1)             # 窗口起点 (不跨 run)
    s = P[idx + 1] - P[lo]
    c = idx + 1 - lo
    return s / c


def build_data(window_clip=None, derive=True):
    """构建数据包 (与 common.prepare 逐式同管线)。derive=False 时只建 7ch (对照)。"""
    raw, mu, sd, run, split, aok = common.load_raw()
    pv = raw['2203_LIC_1019B.PV']
    sv = raw['2203_LIC_1019B.SV']
    N = len(run)
    starts, w = common.block_index(run)

    # ---- 4 条派生列 (逐分钟, 因果, run 内) ----
    dev = pv - sv
    dpv = np.diff(pv, prepend=pv[:1])
    dpv[starts] = 0.0                                  # run 首分钟取 0 (防跨 run 拼接)
    h = np.clip(pv, 0.5, 100) / 100.0 * 2.3            # D=2.3 m 满量程
    chord = 2.0 * np.sqrt(h * (2.3 - h))
    u = dpv * chord
    devI9 = rolling_mean_within_run(dev, starts, 9)
    devI18 = rolling_mean_within_run(dev, starts, 18)
    cols = [dev, u, devI9, devI18]

    # ---- train-only z-score (split_i==0 的全部分钟, ddof=0) ----
    trm = split == 0
    assert trm.sum() > 0
    dmu = np.array([c[trm].mean() for c in cols])
    dsd = np.array([c[trm].std() for c in cols])
    assert (dsd > 0).all(), '派生列 train sd=0'

    # ---- 组装 Z (7 或 11 通道) ----
    Z7 = np.stack([(raw[c] - m) / s for c, m, s in zip(BASE_CHANNELS, mu, sd)], 1)
    if derive:
        Zd = np.stack([(c - m) / s for c, m, s in zip(cols, dmu, dsd)], 1)
        if window_clip is not None:                    # 已知坑的预案: 仅派生列窗内截断
            lo, hi = -float(window_clip), float(window_clip)
            Zd = np.clip(Zd, lo, hi)
        Z = np.concatenate([Z7, Zd], 1).astype(np.float32)
    else:
        Z = Z7.astype(np.float32)
    assert np.isfinite(Z).all(), 'Z 出现非有限值'

    atrn, aval, atst, starts2, w2 = common.build_anchors(run, split, aok)
    out = dict(pv=pv, mu=mu, sd=sd, run=run,
               atrn=atrn, aval=aval, atst=atst,
               mu_pv=float(mu[PV_IDX]), sd_pv=float(sd[PV_IDX]))
    out['Xtr'] = common.make_windows(Z, atrn, starts2)
    out['Xva'] = common.make_windows(Z, aval, starts2)
    out['Xte'] = common.make_windows(Z, atst, starts2)
    out['Ytr'], out['mttr'] = common.make_targets(pv, atrn)
    out['Yva'], out['mtva'] = common.make_targets(pv, aval)
    out['Yte'], out['mtte'] = common.make_targets(pv, atst)
    out['Ytr_z'] = Z[atrn[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)
    out['Yva_z'] = Z[aval[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)
    out['Yte_z'] = Z[atst[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)
    dt = common.load_datetime_index()
    assert len(dt) == len(pv)
    out['Mtr'] = common.make_time_marks(dt, atrn)
    out['Mva'] = common.make_time_marks(dt, aval)
    out['Mte'] = common.make_time_marks(dt, atst)

    meta = dict(derived_mu=dmu.tolist(), derived_sd=dsd.tolist(),
                n_train_minutes=int(trm.sum()))
    # 留一份 val 推理所需数组 (harness 会释放 d 内 host 数组)
    dval = dict(Xva=out['Xva'].copy(), Mva=out['Mva'].copy(), aval=aval,
                mu_pv=out['mu_pv'], sd_pv=out['sd_pv'], pv=pv, mtva=out['mtva'])
    return out, dval, meta, run


@torch.no_grad()
def infer_val(ckpt_path, dval):
    """载入 best ckpt, 与 harness.infer 同式 (INFER_BS 分块 + bf16 autocast) 推 val mp。"""
    model = T_iTransformer.Model(make_cfg(len(BASE_CHANNELS) + len(DERIVED))).eval()
    sd = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(sd['state_dict'])
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(dev)
    X = torch.from_numpy(dval['Xva']).to(dev)
    M = torch.from_numpy(dval['Mva']).to(dev)
    chunk = int(os.environ.get('INFER_BS', '512'))
    outs = []
    for k in range(0, len(X), chunk):
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            o = pred_it(model, X[k:k + chunk], M[k:k + chunk], None)
        outs.append(o.float().cpu().numpy())
    pz = np.concatenate(outs, 0)
    lvl = pz.astype(np.float64) * dval['sd_pv'] + dval['mu_pv']
    a = dval['aval']
    return (lvl - dval['pv'][a][:, None]).mean(1), a


def paired_analysis(seeds):
    """逐锚配对 + 块级 bootstrap CI (对照=首批 on-disk 7ch vanilla)。"""
    rows = []
    for k in seeds:
        zt = np.load(os.path.join(OUT, f'itransformer_mech11_s{k}.npz'))
        zc = np.load(CTRL.format(k=k))
        assert np.array_equal(zt['anchors'], zc['anchors']), f's{k} 对照锚不一致'
        pt, pc = zt['pred'].astype(np.float64), zc['pred'].astype(np.float64)
        # control 的 pred 可能是 mp (1D); 首批 npz 存的就是 mp
        blk = zt['block']
        rows.append(dict(seed=k, block=blk, pt=pt, pc=pc))
    Mt = np.concatenate([r['pt'] for r in rows])   # 仅用于形状校验
    return rows


def r2_of(p, t):
    return 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def run_control_seed(k):
    """补跑 7ch 对照种子 (首批 97dae0a 配置冻结, 产物格式与首批逐字同: anchors/mp/block)。"""
    data, dval, meta, run = build_data(derive=False)
    model = T_iTransformer.Model(make_cfg(len(BASE_CHANNELS)))
    res, mpt, _ = harness.train_and_eval(
        f'itransformer(TSLib official) 7ch ctrl s{k}', model, data, k,
        device='cuda', lr=CFG_IT['lr'], bs=CFG_IT['bs'], epmax=EPMAX,
        patience=PATIENCE, lradj=CFG_IT['lradj'], wd=WD,
        uses_marks=True, uses_decoder=False, pred_fn=pred_it,
    )
    mp32 = np.asarray(mpt, dtype=np.float32)
    res['tag'] = f'itransformer_s{k}'
    res['seed'] = int(k)
    res['channels'] = BASE_CHANNELS
    res['look'], res['hor'] = LOOK, HOR
    with io.open(os.path.join(HERE, 'results', f'itransformer_s{k}_结果.json'), 'w',
                 encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    np.savez_compressed(os.path.join(HERE, 'results', f'itransformer_s{k}.npz'),
                        anchors=data['atst'].astype(np.int64),
                        mp=mp32,
                        block=run[data['atst']].astype(np.int32))
    print(f'[ctrl7 s{k}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
          f'val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]}', flush=True)


def main():
    argv = [x for x in sys.argv[1:] if x != '--analyze']
    analyze_only = '--analyze' in sys.argv
    control_mode = '--control' in sys.argv
    argv = [x for x in argv if x != '--control']
    seeds = [int(x) for x in argv] or [0, 1, 2, 3]
    os.makedirs(OUT, exist_ok=True)
    ckpt_dir = os.path.join(HERE, 'results', 'mech11_ckpt')
    os.makedirs(ckpt_dir, exist_ok=True)
    if control_mode:
        for k in seeds:
            run_control_seed(k)
        return

    clip = None
    results = {}
    mtte = None
    if analyze_only:
        # 只补配对分析: 用轻量路径取 mtte (load_raw + anchors, 不建窗)
        raw, mu, sd, run, split, aok = common.load_raw()
        _, _, atst, _, _ = common.build_anchors(run, split, aok)
        mtte = common.make_targets(raw['2203_LIC_1019B.PV'], atst)[1]
    for k in seeds:
        if analyze_only:
            assert os.path.exists(os.path.join(OUT, f'itransformer_mech11_s{k}.npz')), \
                f's{k} 产物不存在, 不能 --analyze'
            continue
        t0 = time.time()
        tag = f'itransformer_mech11_s{k}'
        data, dval, meta, run = build_data(window_clip=clip)  # harness 会释放 data 内 host 数组, 每种子重建
        mtte = data['mtte']
        model = T_iTransformer.Model(make_cfg(len(BASE_CHANNELS) + len(DERIVED)))
        cfg_meta = dict(
            lr=CFG_IT['lr'], lradj=CFG_IT['lradj'], patience=PATIENCE, epmax=EPMAX,
            d_model=CFG_IT['d_model'], d_ff=CFG_IT['d_ff'], e_layers=CFG_IT['e_layers'],
            n_heads=CFG_IT['n_heads'], bs=CFG_IT['bs'], wd=WD, look=LOOK, hor=HOR,
            loss_mode='mse_on_pv_zspace_path30 (仅PV)',
            norm=('包内 mu/sd (train-only) + iT builtin 逐窗归一化(无条件); '
                  '派生列 train-split 分钟 z-score ddof=0'
                  + (f'; 派生列窗内截断±{clip}σ' if clip else '')),
            channels=BASE_CHANNELS + DERIVED,
            channels_new=DERIVED,
            derived_defs={
                'mech_dev': 'PV - SV (filtered, %)',
                'mech_u': 'ΔPV × chord(h); ΔPV run 首分钟=0; h=clip(PV,.5,100)/100*2.3; chord=2√(h(2.3-h))',
                'mech_devI9': 'dev 的 run 内 9 分钟滚动均值 (收缩窗)',
                'mech_devI18': 'dev 的 run 内 18 分钟滚动均值 (收缩窗)',
            },
            derived_zstats=meta,
            provenance=('任务单1202 机理通道消融: 唯一变量=通道7→11; 其余冻结=首批97dae0a配置; '
                        '模型内部零改动; test 单发; 对照=results/itransformer_s{k} (审计0.5229±0.0061)'),
            window_clip=clip,
        )
        res, mpt, _ = harness.train_and_eval(
            f'itransformer 7→11ch mech s{k}', model, data, k,
            device='cuda', lr=CFG_IT['lr'], bs=CFG_IT['bs'], epmax=EPMAX,
            patience=PATIENCE, lradj=CFG_IT['lradj'], wd=WD,
            uses_marks=True, uses_decoder=False, pred_fn=pred_it,
            save_best=os.path.join(ckpt_dir, f'{tag}_best.pt'), cfg_meta=cfg_meta,
        )
        if not (np.isfinite(res['mean_dy30_R2']) and np.isfinite(res['best_val_mean_dy30_R2'])
                and res['best_val_mean_dy30_R2'] > -1e8):
            print(f'[WARN] s{k} val/test 非有限或全NaN → 派生列窗内截断±5 重跑', flush=True)
            clip = 5
            data, dval, meta, run = build_data(window_clip=clip)
            cfg_meta['window_clip'] = clip
            model = T_iTransformer.Model(make_cfg(len(BASE_CHANNELS) + len(DERIVED)))
            res, mpt, _ = harness.train_and_eval(
                f'itransformer 7→11ch mech s{k} (clip)', model, data, k,
                device='cuda', lr=CFG_IT['lr'], bs=CFG_IT['bs'], epmax=EPMAX,
                patience=PATIENCE, lradj=CFG_IT['lradj'], wd=WD,
                uses_marks=True, uses_decoder=False, pred_fn=pred_it,
                save_best=os.path.join(ckpt_dir, f'{tag}_best.pt'), cfg_meta=cfg_meta,
            )
        # val mp (配对/审计用)
        mp_va, aval = infer_val(os.path.join(ckpt_dir, f'{tag}_best.pt'), dval)
        res['tag'] = tag
        res['seed'] = int(k)
        res['total_seconds'] = round(time.time() - t0, 1)
        res['channels'] = BASE_CHANNELS + DERIVED
        res['look'], res['hor'] = LOOK, HOR
        # json 的 mean_dy30_R2 以落盘 float32 mp 复算值写入 (audit diff→~0)
        mp_te32 = np.asarray(mpt, dtype=np.float32)
        res_json_r2 = r2_of(mp_te32.astype(np.float64), data['mtte'])
        res['mean_dy30_R2_mp32'] = res_json_r2
        jp = os.path.join(OUT, f'{tag}_结果.json')
        with io.open(jp, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        np.savez_compressed(os.path.join(OUT, f'{tag}.npz'),
                            pred=mp_te32,
                            anchors=data['atst'].astype(np.int64),
                            block=run[data['atst']].astype(np.int32),
                            val_pred=mp_va.astype(np.float32),
                            val_anchors=np.asarray(aval, dtype=np.int64))
        print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} (mp32={res_json_r2:.7f}) '
              f'RMSE={res["dy30_RMSE"]:.4f} val={res["best_val_mean_dy30_R2"]:.4f} '
              f'best_ep={res["best_ep"]} ({res["total_seconds"]}s)', flush=True)
        results[k] = dict(r2=float(res['mean_dy30_R2']), val=float(res['best_val_mean_dy30_R2']))

    # ---------- 配对分析 + 预注册判决 ----------
    # 覆盖"处理+对照"产物齐全的全部种子 (训练模式只传部分种子时, 汇总所有已完成, 避免空 primary)
    import glob as _glob, re as _re
    avail = sorted(int(_re.search(r'_s(\d+)\.npz$', f).group(1))
                   for f in _glob.glob(os.path.join(OUT, 'itransformer_mech11_s*.npz')))
    avail = [k for k in avail if os.path.exists(CTRL.format(k=k))]
    assert avail, '无任何可配对的种子产物'
    ctrl_rows = []
    diffs = []
    per_seed = {}
    boots = []
    rng = np.random.default_rng(20261202)
    B = 10000
    uniq_blocks = None
    for k in avail:
        zt = np.load(os.path.join(OUT, f'itransformer_mech11_s{k}.npz'))
        zc = np.load(CTRL.format(k=k))
        assert np.array_equal(zt['anchors'], zc['anchors']), f's{k} 对照锚不一致'
        pt = zt['pred'].astype(np.float64)
        pc = zc['mp'] if 'mp' in zc.files else zc['pred']
        pc = pc.astype(np.float64)
        blk = zt['block'].astype(np.int64)
        rt, rc = r2_of(pt, mtte), r2_of(pc, mtte)
        diffs.append(rt - rc)
        per_seed[k] = dict(r2_new=rt, r2_ctrl=rc, delta=rt - rc)
        ctrl_rows.append(dict(seed=k, r2_ctrl=rc))
        # 块级 bootstrap (同锚同序配对)
        ub, uinv = np.unique(blk, return_inverse=True)
        uniq_blocks = ub
        idx_by_b = [np.where(uinv == i)[0] for i in range(len(ub))]
        boots_k = []
        for _ in range(B):
            pick = rng.integers(0, len(ub), len(ub))
            sel = np.concatenate([idx_by_b[i] for i in pick])
            boots_k.append(r2_of(pt[sel], mtte[sel]) - r2_of(pc[sel], mtte[sel]))
        boots.append(np.array(boots_k))
    diffs = np.array(diffs)
    prim = [k for k in avail if k in SEEDS_PRIMARY]
    prim_idx = [avail.index(k) for k in prim]
    mean3 = float(np.mean(diffs[prim_idx]))
    verdict = '正结果 (>=+0.01)' if mean3 >= PRE_REG_DELTA else '不可分辨 (<+0.01)'
    boots_sel = [boots[i] for i in prim_idx]              # boots 是 python list, 不能 list 索引
    boot_all = np.mean(np.stack(boots_sel, 0), 1)         # 3 种子平均 Δ 的块级 bootstrap
    lo, hi = np.percentile(boot_all, [2.5, 97.5])
    pa = dict(
        pre_registered='3 种子 (0,1,2) 均值 ΔR² >= +0.01 → 正结果; 否则不可分辨 (两种结果都交); 汇总覆盖全部种子齐全对',
        seeds=avail, seeds_primary=prim,
        per_seed=per_seed,
        delta_mean_primary=mean3,
        delta_std_primary=float(np.std(diffs[prim_idx])) if len(prim_idx) > 1 else None,
        bootstrap=dict(B=B, unit='test 块 (6 个, 重采样)', ci95=[float(lo), float(hi)],
                       seed_rng=20261202, note='Δ=R2_new−R2_ctrl, 同锚同序配对'),
        verdict=verdict,
        control='results/itransformer_s{k}.npz (首批 7ch, 审计 0.5229±0.0061)',
        anchors_check='逐位相等 assert 通过',
    )
    with io.open(os.path.join(OUT, 'itransformer_mech11_配对分析.json'), 'w', encoding='utf-8') as f:
        json.dump(pa, f, ensure_ascii=False, indent=1)
    print('=== 配对分析 ===')
    print(json.dumps(pa, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
