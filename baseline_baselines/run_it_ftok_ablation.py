# -*- coding: utf-8 -*-
"""双臂消融: 定位 refeat1(0.65) vs 我们 ladder(0.57) 差距的两个嫌疑人。

引擎已排除 (ftok13_d512 Δ≈0): 两臂都用我们冻结的 d128/lr1e-4/type1/bs512/pat4 配置。
输入统一为 26 通道窗口 = [run1 全 21 通道 (Mac cols 顺序, 包内 z), 我们的 5 派生通道
(dev/u/devI9/devI18/dPV, train-split z)]。

臂 A21: 变量 token = 我们的 12ch; 特征 token = 126 维 = run1 21ch × 6 因果统计
        (Mac 同配方: last/d15/d30/d60/m30/s30, stat-major×channel-minor, train 锚 z-score)。
臂 V5:  变量 token = Mac 冠军 5ch (PV/SV/FT1040/TIC1285/FIC1009); 特征 token 同 A21。
→ A21−ftok13(66维) = 特征宇宙净贡献; V5−A21 = 变量集净贡献; 对 refeat1 0.6583 残差 = 架构细节。

包装层: vendored iT 胶水逐字 + 特征 token append (同 run_it_ftok13.FeatTokenIT),
差异仅: 变量 token 从 26 通道里按 var_idx gather; 统计从前 21 通道算。
预注册: 各臂 3 种子 (0,1,2) 均值 Δ(vs ftok13_d128) >= +0.01 → 该嫌疑成立。
用法: python -I run_it_ftok_ablation.py <A21|V5> [seeds...]  (默认 0 1 2)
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
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common          # noqa: E402
import harness         # noqa: E402
from vendor.tslib_models.iTransformer import Model as T_iTransformer  # noqa: E402
from run_it_mech11 import CFG_IT, PATIENCE, EPMAX, WD, SEEDS_PRIMARY, PRE_REG_DELTA, make_cfg, pred_it, r2_of  # noqa: E402
from run_it_mech11 import rolling_mean_within_run  # noqa: E402

OUT = os.path.join(common.ROOT, 'results_baseline')
D_MODEL = CFG_IT['d_model']
N_RUN1 = 21
MAC5 = ['2203_LIC_1019B.PV', '2203_LIC_1019B.SV', '2203_FT_1040.PV',
        '2203_TIC_1285.PV', '2203_FIC_1009.PV']
DERIVED = ['mech_dev', 'mech_u', 'mech_devI9', 'mech_devI18', 'mech_dPV']
CKPT_DIR = os.path.join(HERE, 'results', 'ftok_ab_ckpt')


def build_data26():
    """33 通道窗口 = [run1 21ch 物理值 (Mac 同式统计源) | 我们 12ch z 空间 (变量 token)]。"""
    raw, mu, sd, run, split, aok = common.load_raw()
    pv = raw['2203_LIC_1019B.PV']
    sv = raw['2203_LIC_1019B.SV']
    D1 = np.load(os.path.join(common.DATA, 'v106_run1_data.npz'), allow_pickle=True)
    cols = [str(c) for c in D1['cols']]
    assert len(cols) == N_RUN1
    P21 = np.stack([D1[c].astype(np.float64) for c in cols], 1)   # 物理值, 不做包内 z (HIC_1019B.MV sd=0)

    starts, w = common.block_index(run)
    dev = pv - sv
    dpv = np.diff(pv, prepend=pv[:1])
    dpv[starts] = 0.0
    h = np.clip(pv, 0.5, 100) / 100.0 * 2.3
    chord = 2.0 * np.sqrt(h * (2.3 - h))
    u = dpv * chord
    devI9 = rolling_mean_within_run(dev, starts, 9)
    devI18 = rolling_mean_within_run(dev, starts, 18)
    dcols = [dev, u, devI9, devI18, dpv]
    trm = split == 0
    dmu = np.array([c[trm].mean() for c in dcols])
    dsd = np.array([c[trm].std() for c in dcols])
    Zd = np.stack([(c - m) / s for c, m, s in zip(dcols, dmu, dsd)], 1)
    Z7 = np.stack([(raw[c] - m) / s for c, m, s in zip(common.CHANNELS, mu, sd)], 1)
    Z = np.concatenate([P21, Z7, Zd], 1).astype(np.float32)
    assert np.isfinite(Z).all()
    NCH = Z.shape[1]

    atrn, aval, atst, starts2, w2 = common.build_anchors(run, split, aok)
    out = dict(pv=pv, run=run, atrn=atrn, aval=aval, atst=atst,
               mu_pv=float(mu[0]), sd_pv=float(sd[0]))
    out['Xtr'] = common.make_windows(Z, atrn, starts2)
    out['Xva'] = common.make_windows(Z, aval, starts2)
    out['Xte'] = common.make_windows(Z, atst, starts2)
    out['Ytr'], out['mttr'] = common.make_targets(pv, atrn)
    out['Yva'], out['mtva'] = common.make_targets(pv, aval)
    out['Yte'], out['mtte'] = common.make_targets(pv, atst)
    out['Ytr_z'] = Z[atrn[:, None] + np.arange(1, common.HOR + 1)[None, :], N_RUN1].astype(np.float32)
    dt = common.load_datetime_index()
    out['Mtr'] = common.make_time_marks(dt, atrn)
    out['Mva'] = common.make_time_marks(dt, aval)
    out['Mte'] = common.make_time_marks(dt, atst)
    meta = dict(cols=cols, derived_mu=dmu.tolist(), derived_sd=dsd.tolist())
    return out, meta, NCH


def stats126(w21):
    """w21: (B,T,21) → (B,126) stat-major×channel-minor (Mac 同式)。"""
    last = w21[:, -1, :]
    d15 = (w21[:, -1, :] - w21[:, -16, :]) / 15.0
    d30 = (w21[:, -1, :] - w21[:, -31, :]) / 30.0
    d60 = (w21[:, -1, :] - w21[:, -61, :]) / 60.0
    m30 = w21[:, -31:, :].mean(1)
    s30 = w21[:, -31:, :].std(1)
    return torch.cat([last, d15, d30, d60, m30, s30], 1)


def stat_normalizer(Xtr):
    mus, m2s, n = 0.0, 0.0, 0
    for k in range(0, len(Xtr), 8192):
        s = stats126(torch.from_numpy(Xtr[k:k + 8192, :, :N_RUN1]))
        s = s.double().numpy()
        mus = mus + s.sum(0)
        m2s = m2s + (s ** 2).sum(0)
        n += len(s)
    mu = mus / n
    sd = np.sqrt(m2s / n - mu ** 2) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


class AblWrap(nn.Module):
    """vendored iT 胶水 (逐字) + 特征 token; 变量 token 按 var_idx 从 26ch 输入 gather。"""

    def __init__(self, base, var_idx, ft_mu, ft_sd):
        super().__init__()
        self.model = base
        self.register_buffer('var_idx', torch.as_tensor(var_idx, dtype=torch.long))
        self.fembed = nn.Linear(126, D_MODEL)
        self.lnf = nn.LayerNorm(D_MODEL)
        self.register_buffer('ft_mu', ft_mu)
        self.register_buffer('ft_sd', ft_sd)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        w21 = x_enc[:, :, :N_RUN1]
        ft = stats126(w21)
        ft = (ft - self.ft_mu) / self.ft_sd
        tf = self.lnf(self.fembed(ft)).unsqueeze(1)

        x_var = x_enc[:, :, self.var_idx]                # (B,T,n_var)
        means = x_var.mean(1, keepdim=True).detach()
        xn = x_var - means
        stdev = torch.sqrt(torch.var(xn, dim=1, keepdim=True, unbiased=False) + 1e-5)
        xn = xn / stdev
        enc_out = self.model.enc_embedding(xn, x_mark_enc)
        enc_out = torch.cat([enc_out, tf], 1)
        enc_out, _attns = self.model.encoder(enc_out, attn_mask=None)
        dec_out = self.model.projection(enc_out).permute(0, 2, 1)[:, :, :len(self.var_idx)]
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.model.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.model.pred_len, 1))
        return dec_out


@torch.no_grad()
def infer_val(wrapper, d):
    wrapper.eval()
    X = torch.from_numpy(d['Xva']).cuda()
    M = torch.from_numpy(d['Mva']).cuda()
    outs = []
    for k in range(0, len(X), 512):
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            o = pred_it(wrapper, X[k:k + 512], M[k:k + 512], None)
        outs.append(o.float().cpu().numpy())
    pz = np.concatenate(outs, 0)
    lvl = pz.astype(np.float64) * d['sd_pv'] + d['mu_pv']
    a = d['aval']
    return (lvl - d['pv'][a][:, None]).mean(1), a


def main():
    arm = sys.argv[1] if sys.argv[1] in ('A21', 'V5') else None
    if arm is None:
        print('用法: python -I run_it_ftok_ablation.py <A21|V5> [seeds...]'); sys.exit(1)
    seeds = [int(x) for x in sys.argv[2:]] or [0, 1, 2]
    tagp = f'itransformer_ab{arm}'
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    d, meta, NCH = build_data26()
    cols = meta['cols']
    mtte = d['mtte']
    ft_mu, ft_sd = stat_normalizer(d['Xtr'])
    ft_mu_t = torch.from_numpy(ft_mu)
    ft_sd_t = torch.from_numpy(ft_sd)
    base_pos = {c: N_RUN1 + i for i, c in enumerate(common.CHANNELS)}
    if arm == 'A21':
        var_idx = np.array([base_pos[c] for c in common.CHANNELS] + list(range(N_RUN1 + 7, N_RUN1 + 12)), dtype=np.int64)
    else:
        var_idx = np.array([base_pos[c] for c in MAC5], dtype=np.int64)
    assert cols[0] == '2203_LIC_1019B.PV' and var_idx[0] == N_RUN1

    for k in seeds:
        t0 = time.time()
        tag = f'{tagp}_s{k}'
        data, dmeta, _ = build_data26()   # harness 释放 host 数组, 每种子重建
        mtte = data['mtte']
        dval = dict(Xva=data['Xva'].copy(), Mva=data['Mva'].copy(), aval=data['aval'],
                    mu_pv=data['mu_pv'], sd_pv=data['sd_pv'], pv=data['pv'])
        model = AblWrap(T_iTransformer(make_cfg(len(var_idx))),
                        torch.from_numpy(var_idx), ft_mu_t, ft_sd_t)
        cfg_meta = dict(
            lr=CFG_IT['lr'], lradj=CFG_IT['lradj'], patience=PATIENCE, epmax=EPMAX,
            d_model=D_MODEL, d_ff=CFG_IT['d_ff'], e_layers=CFG_IT['e_layers'],
            n_heads=CFG_IT['n_heads'], bs=CFG_IT['bs'], wd=WD, look=common.LOOK, hor=common.HOR,
            loss_mode='mse_on_pv_zspace_path30 (仅PV)',
            arm=arm,
            var_tokens=(f'12ch(7基础+4机理+dPV)' if arm == 'A21' else f'Mac冠军5ch {MAC5}'),
            feat_token='126维 = run1 21ch 物理值 × 6 因果统计 (Mac 同式同布局, train 锚 z-score)',
            input_note='33ch 窗口 = run1 21 物理值 (ft统计源, Mac 同式) + 7基础z + 5派生z; 变量 token 按 var_idx gather; 引擎=d128 (已排除嫌疑)',
            provenance='双臂消融定位 refeat1 差距: A21=特征宇宙臂, V5=变量集臂; 判据 Δ>=+0.01 vs ftok13_d128',
        )
        res, mpt, best_state = harness.train_and_eval(
            f'itransformer ab{arm} s{k}', model, data, k,
            device='cuda', lr=CFG_IT['lr'], bs=CFG_IT['bs'], epmax=EPMAX,
            patience=PATIENCE, lradj=CFG_IT['lradj'], wd=WD,
            uses_marks=True, uses_decoder=False, pred_fn=pred_it,
            cfg_meta=cfg_meta,
        )
        model.load_state_dict(best_state)
        mp_va, aval = infer_val(model, dval)
        res['tag'] = tag
        res['seed'] = int(k)
        res['total_seconds'] = round(time.time() - t0, 1)
        mp32 = np.asarray(mpt, dtype=np.float32)
        res['mean_dy30_R2_mp32'] = r2_of(mp32.astype(np.float64), data['mtte'])
        with io.open(os.path.join(OUT, f'{tag}_结果.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        np.savez_compressed(os.path.join(OUT, f'{tag}.npz'),
                            pred=mp32,
                            anchors=data['atst'].astype(np.int64),
                            block=data['run'][data['atst']].astype(np.int32),
                            val_pred=mp_va.astype(np.float32),
                            val_anchors=np.asarray(aval, dtype=np.int64))
        print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
              f'val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]} '
              f'({res["total_seconds"]}s)', flush=True)

    # ---------- 配对: vs ftok13_d128 + 互臂 ----------
    import glob as _glob
    avail = sorted(int(re.search(r'_s(\d+)\.npz$', f).group(1))
                   for f in _glob.glob(os.path.join(OUT, f'{tagp}_s*.npz')))
    assert avail, '无产物'
    other = 'V5' if arm == 'A21' else 'A21'
    rng = np.random.default_rng(20261202)
    B = 10000
    per_seed, bbase, bother = {}, [], []
    for k in avail:
        za = np.load(os.path.join(OUT, f'{tagp}_s{k}.npz'))
        zb = np.load(os.path.join(OUT, f'itransformer_ftok13_s{k}.npz'))
        assert np.array_equal(za['anchors'], zb['anchors'])
        pa = za['pred'].astype(np.float64)
        pb = zb['pred'].astype(np.float64)
        blk = za['block'].astype(np.int64)
        ra, rb = r2_of(pa, mtte), r2_of(pb, mtte)
        ub, uinv = np.unique(blk, return_inverse=True)
        idx_by_b = [np.where(uinv == i)[0] for i in range(len(ub))]
        cb, co = [], []
        ofiles = os.path.join(OUT, f'itransformer_ab{other}_s{k}.npz')
        po = None
        if os.path.exists(ofiles):
            po = np.load(ofiles)['pred'].astype(np.float64)
        for _ in range(B):
            pick = rng.integers(0, len(ub), len(ub))
            sel = np.concatenate([idx_by_b[i] for i in pick])
            cb.append(r2_of(pa[sel], mtte[sel]) - r2_of(pb[sel], mtte[sel]))
            if po is not None:
                co.append(r2_of(pa[sel], mtte[sel]) - r2_of(po[sel], mtte[sel]))
        bbase.append(np.array(cb))
        bother.append(np.array(co) if po is not None else None)
        per_seed[k] = dict(r2_arm=ra, r2_ftok13_d128=rb, delta_vs_ftok13=ra - rb,
                           r2_other=(r2_of(po, mtte) if po is not None else None))
        print(f'[pair s{k}] ab{arm}={ra:.4f} ftok13_d128={rb:.4f} Δ={ra-rb:+.4f}', flush=True)

    prim = [k for k in avail if k in SEEDS_PRIMARY]
    pi = [avail.index(k) for k in prim]
    dlt = np.array([per_seed[k]['delta_vs_ftok13'] for k in avail])
    mean3 = float(np.mean(dlt[pi]))
    verdict = ('嫌疑成立: 该因素带来 >=+0.01' if mean3 >= PRE_REG_DELTA
               else '该因素非主因 (Δ<+0.01)')
    ba = np.mean(np.stack([bbase[i] for i in pi], 0), 1)
    lo, hi = np.percentile(ba, [2.5, 97.5])
    pa = dict(
        pre_registered=f'{arm} 臂: 3 种子 (0,1,2) 均值 ΔR²(vs ftok13_d128) >= +0.01 → 该嫌疑成立',
        arm=arm, seeds=avail, seeds_primary=prim,
        per_seed=per_seed,
        delta_mean_primary=mean3, delta_std_primary=float(np.std(dlt[pi])),
        bootstrap=dict(B=B, unit='test 块', seed_rng=20261202, ci95=[float(lo), float(hi)]),
        verdict=verdict,
        reference_refeat1_mac_single_seed=0.6583,
    )
    with io.open(os.path.join(OUT, f'itransformer_ab{arm}_配对分析.json'), 'w', encoding='utf-8') as f:
        json.dump(pa, f, ensure_ascii=False, indent=1)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(json.dumps(dict(verdict=verdict, delta=round(mean3, 4), ci=[round(lo, 4), round(hi, 4)]),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
