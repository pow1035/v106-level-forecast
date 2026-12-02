# -*- coding: utf-8 -*-
"""任务追加: iTransformer 12 通道 = mech11 + 裸液位斜率 ΔPV。

唯一变量 vs mech11 = 新增第 12 通道 mech_dPV = ΔPV = PV(t)−PV(t−1) (run 首分钟取 0, 因果),
z-score 同管线 (train-split 分钟, ddof=0)。其余冻结 = 首批 97dae0a 配置 (同 mech11)。

预注册判据: 3 种子 (0,1,2) 均值 ΔR²(12ch − 11ch) >= +0.01 → 正结果; 否则报"11ch 基础上无分辨增益"。
配对对照两组: vs 7ch (results/itransformer_s{k}, 系列可比) + vs 11ch (results_baseline/itransformer_mech11_s{k})。
块级 bootstrap CI 各自 B=10000, 同锚同序。s3-s5 披露不进判据。

交付: results_baseline/itransformer_mech12_s{k}.npz/json + _配对分析.json。
用法: python -I run_it_mech12.py [--analyze] [seeds...]   (默认 0 1 2 3 4 5)
"""
import copy
import glob
import io
import json
import os
import re
import sys
import time

import numpy as np
import torch
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common          # noqa: E402
import harness         # noqa: E402
from vendor.tslib_models import iTransformer as T_iTransformer  # noqa: E402
from run_it_mech11 import (rolling_mean_within_run, BASE_CHANNELS, CFG_IT,   # noqa: E402
                           PATIENCE, EPMAX, WD, SEEDS_PRIMARY, PRE_REG_DELTA,
                           make_cfg, pred_it, r2_of)

OUT = os.path.join(common.ROOT, 'results_baseline')
CTRL7 = os.path.join(HERE, 'results', 'itransformer_s{k}.npz')
CTRL11 = os.path.join(OUT, 'itransformer_mech11_s{k}.npz')
DERIVED = ['mech_dev', 'mech_u', 'mech_devI9', 'mech_devI18', 'mech_dPV']
PV_IDX = 0
LOOK, HOR, LABEL_LEN = common.LOOK, common.HOR, common.LABEL_LEN
CKPT_DIR = os.path.join(HERE, 'results', 'mech12_ckpt')


def build_data12():
    """12 通道数据包: 7 基础 + 4 机理 (同 mech11 逐字) + 裸斜率 ΔPV。"""
    raw, mu, sd, run, split, aok = common.load_raw()
    pv = raw['2203_LIC_1019B.PV']
    sv = raw['2203_LIC_1019B.SV']
    starts, w = common.block_index(run)

    dev = pv - sv
    dpv = np.diff(pv, prepend=pv[:1])
    dpv[starts] = 0.0
    h = np.clip(pv, 0.5, 100) / 100.0 * 2.3
    chord = 2.0 * np.sqrt(h * (2.3 - h))
    u = dpv * chord
    devI9 = rolling_mean_within_run(dev, starts, 9)
    devI18 = rolling_mean_within_run(dev, starts, 18)
    cols = [dev, u, devI9, devI18, dpv]               # 第 12 列 = 裸斜率

    trm = split == 0
    dmu = np.array([c[trm].mean() for c in cols])
    dsd = np.array([c[trm].std() for c in cols])
    assert (dsd > 0).all()

    Z7 = np.stack([(raw[c] - m) / s for c, m, s in zip(BASE_CHANNELS, mu, sd)], 1)
    Zd = np.stack([(c - m) / s for c, m, s in zip(cols, dmu, dsd)], 1)
    Z = np.concatenate([Z7, Zd], 1).astype(np.float32)
    assert np.isfinite(Z).all()

    atrn, aval, atst, starts2, w2 = common.build_anchors(run, split, aok)
    out = dict(pv=pv, run=run, atrn=atrn, aval=aval, atst=atst,
               mu_pv=float(mu[PV_IDX]), sd_pv=float(sd[PV_IDX]))
    out['Xtr'] = common.make_windows(Z, atrn, starts2)
    out['Xva'] = common.make_windows(Z, aval, starts2)
    out['Xte'] = common.make_windows(Z, atst, starts2)
    out['Ytr'], out['mttr'] = common.make_targets(pv, atrn)
    out['Yva'], out['mtva'] = common.make_targets(pv, aval)
    out['Yte'], out['mtte'] = common.make_targets(pv, atst)
    out['Ytr_z'] = Z[atrn[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)
    dt = common.load_datetime_index()
    out['Mtr'] = common.make_time_marks(dt, atrn)
    out['Mva'] = common.make_time_marks(dt, aval)
    out['Mte'] = common.make_time_marks(dt, atst)
    dval = dict(Xva=out['Xva'].copy(), Mva=out['Mva'].copy(), aval=aval,
                mu_pv=out['mu_pv'], sd_pv=out['sd_pv'], pv=pv)
    meta = dict(derived_mu=dmu.tolist(), derived_sd=dsd.tolist())
    return out, dval, meta, run


@torch.no_grad()
def infer_val12(ckpt_path, dval):
    model = T_iTransformer.Model(make_cfg(len(BASE_CHANNELS) + len(DERIVED))).eval()
    sd = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(sd['state_dict'])
    dev_t = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(dev_t)
    X = torch.from_numpy(dval['Xva']).to(dev_t)
    M = torch.from_numpy(dval['Mva']).to(dev_t)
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


def main():
    argv = [x for x in sys.argv[1:] if x != '--analyze']
    analyze_only = '--analyze' in sys.argv
    seeds = [int(x) for x in argv] or [0, 1, 2, 3, 4, 5]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    mtte = None
    if analyze_only:
        raw, mu, sd, run, split, aok = common.load_raw()
        _, _, atst, _, _ = common.build_anchors(run, split, aok)
        mtte = common.make_targets(raw['2203_LIC_1019B.PV'], atst)[1]

    for k in seeds:
        if analyze_only:
            assert os.path.exists(os.path.join(OUT, f'itransformer_mech12_s{k}.npz')), \
                f's{k} 产物不存在'
            continue
        t0 = time.time()
        tag = f'itransformer_mech12_s{k}'
        data, dval, meta, run = build_data12()
        mtte = data['mtte']
        model = T_iTransformer.Model(make_cfg(len(BASE_CHANNELS) + len(DERIVED)))
        cfg_meta = dict(
            lr=CFG_IT['lr'], lradj=CFG_IT['lradj'], patience=PATIENCE, epmax=EPMAX,
            d_model=CFG_IT['d_model'], d_ff=CFG_IT['d_ff'], e_layers=CFG_IT['e_layers'],
            n_heads=CFG_IT['n_heads'], bs=CFG_IT['bs'], wd=WD, look=LOOK, hor=HOR,
            loss_mode='mse_on_pv_zspace_path30 (仅PV)',
            norm='包内 mu/sd (train-only) + iT builtin 逐窗归一化(无条件); 派生列 train-split 分钟 z-score ddof=0',
            channels=BASE_CHANNELS + DERIVED,
            channels_new=DERIVED,
            derived_defs={
                'mech_dev': 'PV - SV (filtered, %)',
                'mech_u': 'ΔPV × chord(h); ΔPV run 首分钟=0; h=clip(PV,.5,100)/100*2.3; chord=2√(h(2.3-h))',
                'mech_devI9': 'dev 的 run 内 9 分钟滚动均值 (收缩窗)',
                'mech_devI18': 'dev 的 run 内 18 分钟滚动均值 (收缩窗)',
                'mech_dPV': '裸斜率 ΔPV = PV(t)−PV(t−1) (run 首分钟=0); 12ch 唯一新增 vs mech11',
            },
            derived_zstats=meta,
            provenance=('12ch = mech11 + 裸斜率ΔPV; 其余冻结=首批97dae0a配置; 模型内部零改动; '
                        '预注册: 3种子(0,1,2) ΔR²(12−11) >= +0.01 → 正结果'),
        )
        res, mpt, _ = harness.train_and_eval(
            f'itransformer 12ch mech s{k}', model, data, k,
            device='cuda', lr=CFG_IT['lr'], bs=CFG_IT['bs'], epmax=EPMAX,
            patience=PATIENCE, lradj=CFG_IT['lradj'], wd=WD,
            uses_marks=True, uses_decoder=False, pred_fn=pred_it,
            save_best=os.path.join(CKPT_DIR, f'{tag}_best.pt'), cfg_meta=cfg_meta,
        )
        mp_va, aval = infer_val12(os.path.join(CKPT_DIR, f'{tag}_best.pt'), dval)
        res['tag'] = tag
        res['seed'] = int(k)
        res['total_seconds'] = round(time.time() - t0, 1)
        res['channels'] = BASE_CHANNELS + DERIVED
        res['look'], res['hor'] = LOOK, HOR
        mp_te32 = np.asarray(mpt, dtype=np.float32)
        res['mean_dy30_R2_mp32'] = r2_of(mp_te32.astype(np.float64), data['mtte'])
        with io.open(os.path.join(OUT, f'{tag}_结果.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        np.savez_compressed(os.path.join(OUT, f'{tag}.npz'),
                            pred=mp_te32,
                            anchors=data['atst'].astype(np.int64),
                            block=run[data['atst']].astype(np.int32),
                            val_pred=mp_va.astype(np.float32),
                            val_anchors=np.asarray(aval, dtype=np.int64))
        print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
              f'val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]} '
              f'({res["total_seconds"]}s)', flush=True)

    # ---------- 配对分析: vs 7ch 与 vs 11ch ----------
    import glob as _glob
    avail = sorted(int(re.search(r'_s(\d+)\.npz$', f).group(1))
                   for f in _glob.glob(os.path.join(OUT, 'itransformer_mech12_s*.npz')))
    assert avail, '无 mech12 产物'
    rng = np.random.default_rng(20261202)
    B = 10000
    per_seed, boots7, boots11 = {}, [], []
    for k in avail:
        z12 = np.load(os.path.join(OUT, f'itransformer_mech12_s{k}.npz'))
        z7 = np.load(CTRL7.format(k=k))
        z11 = np.load(CTRL11.format(k=k))
        assert np.array_equal(z12['anchors'], z7['anchors'])
        assert np.array_equal(z12['anchors'], z11['anchors'])
        p12 = z12['pred'].astype(np.float64)
        p7 = (z7['mp'] if 'mp' in z7.files else z7['pred']).astype(np.float64)
        p11 = z11['pred'].astype(np.float64)
        blk = z12['block'].astype(np.int64)
        r12, r7, r11 = r2_of(p12, mtte), r2_of(p7, mtte), r2_of(p11, mtte)
        ub, uinv = np.unique(blk, return_inverse=True)
        idx_by_b = [np.where(uinv == i)[0] for i in range(len(ub))]
        b7, b11 = [], []
        for _ in range(B):
            pick = rng.integers(0, len(ub), len(ub))
            sel = np.concatenate([idx_by_b[i] for i in pick])
            b7.append(r2_of(p12[sel], mtte[sel]) - r2_of(p7[sel], mtte[sel]))
            b11.append(r2_of(p12[sel], mtte[sel]) - r2_of(p11[sel], mtte[sel]))
        boots7.append(np.array(b7))
        boots11.append(np.array(b11))
        per_seed[k] = dict(r2_12=r12, r2_7=r7, r2_11=r11, delta_vs7=r12 - r7, delta_vs11=r12 - r11)
        print(f'[pair s{k}] 12ch={r12:.4f} 7ch={r7:.4f} 11ch={r11:.4f} '
              f'Δ7={r12-r7:+.4f} Δ11={r12-r11:+.4f}', flush=True)

    prim = [k for k in avail if k in SEEDS_PRIMARY]
    pi = [avail.index(k) for k in prim]
    d11 = np.array([per_seed[k]['delta_vs11'] for k in avail])
    mean3_11 = float(np.mean(d11[pi]))
    verdict = '正结果: 裸斜率有增益 (>=+0.01)' if mean3_11 >= PRE_REG_DELTA \
        else '不可分辨: mech11 基础上无分辨增益 (<+0.01)'
    b_all7 = np.mean(np.stack([boots7[i] for i in pi], 0), 1)
    b_all11 = np.mean(np.stack([boots11[i] for i in pi], 0), 1)
    lo7, hi7 = np.percentile(b_all7, [2.5, 97.5])
    lo11, hi11 = np.percentile(b_all11, [2.5, 97.5])
    pa = dict(
        pre_registered='3 种子 (0,1,2) 均值 ΔR²(12ch − 11ch) >= +0.01 → 正结果; 否则不可分辨',
        seeds=avail, seeds_primary=prim,
        per_seed=per_seed,
        delta_vs11_mean_primary=mean3_11,
        delta_vs11_std_primary=float(np.std(d11[pi])),
        delta_vs7_mean_primary=float(np.mean([per_seed[k]['delta_vs7'] for k in prim])),
        bootstrap=dict(B=B, unit='test 块 (6 个, 重采样)', seed_rng=20261202,
                       ci95_vs7=[float(lo7), float(hi7)], ci95_vs11=[float(lo11), float(hi11)]),
        verdict=verdict,
        control_7ch='results/itransformer_s{k}.npz (首批)',
        control_11ch='results_baseline/itransformer_mech11_s{k}.npz (同会话前批)',
        anchors_check='逐位相等 assert 通过',
    )
    with io.open(os.path.join(OUT, 'itransformer_mech12_配对分析.json'), 'w', encoding='utf-8') as f:
        json.dump(pa, f, ensure_ascii=False, indent=1)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(json.dumps(pa, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
