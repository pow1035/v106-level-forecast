# -*- coding: utf-8 -*-
"""配置代差隔离臂: ftok13 机制逐字不动, 唯一变量=引擎 d512+lr3e-4恒定+bs256+PAT6。
原任务: iTransformer 12 变量 token + 1 特征 token (LoopFormer femed 同机制)。

架构: 12ch 变量 token (mech12 同基底) + 第 13 个特征 token。
  ft = 每通道 6 因果统计 [last, d15, d30, d60, m30, s30], 通道 = 7 基础 + 4 机理 (11 通道, 不含 dPV)
       → 66 维 (与 Mac 正典 LoopFormer fembed 维度一致)
       → per-stat train 段 z-score (缓冲区, train 锚统计)
       → Linear(66→d_model) → LayerNorm  (scripts/v106_loopformer_v2.py L206/224 同式: fembed+lnf)
       → unsqueeze(1) append 在 12 变量 token 之后 (cat([t, tf], 1) 同式)
包装层逐字复刻 vendored iTransformer.forecast 胶水 (instance-norm → enc_embedding → encoder
→ projection → 反归一化), 仅在 encoder 前 append token; 模型内部零改动;
特征 token 的 projection 输出丢弃 (同 LoopFormer, 仅作上下文)。

统计约定 (对齐参考 L87): d15/d30/d60 = (last − x[-16/-31/-61]) / 15/30/60 (每分钟速率);
m30/s30 = x[-31:] 均值/总体标准差 (np.std ddof=0 约定)。统计量对物理值均为正系数仿射,
故"z 空间窗口统计 + train z-score" ≡ "物理统计 + train z-score" (披露于 json)。

预注册: 3 种子 (0,1,2) 均值 ΔR²(13tok_d512 − 13tok_d128) >= +0.01 → 配置代差成立; 否则特征/数据宇宙为主因。
配对: vs 12ch 与 vs 11ch 两组, 块级 bootstrap B=10000。s3-s5 披露。
交付: results_baseline/itransformer_ftok13_d512_s{k}.npz/json + _配对分析.json
用法: python -I run_it_ftok13.py [--analyze] [seeds...]  (默认 0-5)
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
from run_it_mech11 import CFG_IT, PATIENCE, EPMAX, WD, SEEDS_PRIMARY, PRE_REG_DELTA, make_cfg, pred_it, r2_of  # noqa: E402
from run_it_mech12 import build_data12  # noqa: E402
from vendor.tslib_models.iTransformer import Model as T_iTransformer  # noqa: E402

OUT = os.path.join(common.ROOT, 'results_baseline')
CTRL12 = os.path.join(OUT, 'itransformer_ftok13_s{k}.npz')   # d128 自身
CTRL11 = os.path.join(OUT, 'itransformer_mech12_s{k}.npz')
N_STAT_CH = 11          # 统计覆盖 7 基础 + 4 机理; dPV(第12通道) 不进统计
D_MODEL = 512
CKPT_DIR = os.path.join(HERE, 'results', 'ftok13_ckpt')


# ---------------------------------------------------------------- 特征统计
def window_stats_np(w):
    """w: (B,T,11) numpy → (B,66)。stat-major: [last11, d15_11, d30_11, d60_11, m30_11, s30_11]。"""
    last = w[:, -1, :]
    d15 = (w[:, -1, :] - w[:, -16, :]) / 15.0
    d30 = (w[:, -1, :] - w[:, -31, :]) / 30.0
    d60 = (w[:, -1, :] - w[:, -61, :]) / 60.0
    m30 = w[:, -31:, :].mean(1)
    s30 = w[:, -31:, :].std(1)          # ddof=0 (np.std 约定, 对齐参考)
    return np.concatenate([last, d15, d30, d60, m30, s30], 1).astype(np.float32)


def stat_normalizer(Xtr):
    """train 锚统计 mu/sd (66,), 分块防内存。"""
    mus, m2s, n = 0.0, 0.0, 0
    for k in range(0, len(Xtr), 8192):
        s = window_stats_np(Xtr[k:k + 8192, :, :N_STAT_CH])
        mus = mus + s.sum(0)
        m2s = m2s + (s.astype(np.float64) ** 2).sum(0)
        n += len(s)
    mu = mus / n
    sd = np.sqrt(m2s / n - mu ** 2) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


# ---------------------------------------------------------------- 包装层
class FeatTokenIT(nn.Module):
    """vendored iT + 第 13 特征 token。胶水逐字复刻 iTransformer.forecast。"""

    def __init__(self, base, ft_mu, ft_sd):
        super().__init__()
        self.model = base
        self.fembed = nn.Linear(66, D_MODEL)
        self.lnf = nn.LayerNorm(D_MODEL)
        self.register_buffer('ft_mu', ft_mu)
        self.register_buffer('ft_sd', ft_sd)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        w = x_enc[:, :, :N_STAT_CH]
        last = w[:, -1, :]
        d15 = (w[:, -1, :] - w[:, -16, :]) / 15.0
        d30 = (w[:, -1, :] - w[:, -31, :]) / 30.0
        d60 = (w[:, -1, :] - w[:, -61, :]) / 60.0
        m30 = w[:, -31:, :].mean(1)
        s30 = w[:, -31:, :].std(1, unbiased=False)
        ft = torch.cat([last, d15, d30, d60, m30, s30], 1)
        ft = (ft - self.ft_mu) / self.ft_sd
        tf = self.lnf(self.fembed(ft)).unsqueeze(1)        # (B,1,D)  [LoopFormer v2 L224 同式]

        # -- vendored forecast 胶水 (N=13), 内部模块原样调用 --
        means = x_enc.mean(1, keepdim=True).detach()
        xn = x_enc - means
        stdev = torch.sqrt(torch.var(xn, dim=1, keepdim=True, unbiased=False) + 1e-5)
        xn = xn / stdev
        enc_out = self.model.enc_embedding(xn, x_mark_enc)          # (B,13,D)
        enc_out, _attns = self.model.encoder(enc_out, attn_mask=None)
        dec_out = self.model.projection(enc_out)                    # (B,13,30)
        dec_out = dec_out.permute(0, 2, 1)[:, :, :x_enc.shape[2]]   # 丢弃特征 token 输出
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.model.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.model.pred_len, 1))
        return dec_out


@torch.no_grad()
def infer_val(wrapper, dval):
    wrapper.eval()
    X = torch.from_numpy(dval['Xva']).cuda()
    M = torch.from_numpy(dval['Mva']).cuda()
    outs = []
    for k in range(0, len(X), 512):
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            o = pred_it(wrapper, X[k:k + 512], M[k:k + 512], None)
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
    ft_mu = ft_sd = None
    if analyze_only:
        raw, mu, sd, run, split, aok = common.load_raw()
        _, _, atst, _, _ = common.build_anchors(run, split, aok)
        mtte = common.make_targets(raw['2203_LIC_1019B.PV'], atst)[1]

    for k in seeds:
        if analyze_only:
            assert os.path.exists(os.path.join(OUT, f'itransformer_ftok13_d512_s{k}.npz')), f's{k} 产物不存在'
            continue
        t0 = time.time()
        tag = f'itransformer_ftok13_d512_s{k}'
        data, dval, meta, run = build_data12()
        mtte = data['mtte']
        if ft_mu is None:   # 统计量确定 → 只算一次
            ft_mu, ft_sd = stat_normalizer(data['Xtr'])
        cfg13 = make_cfg(12)
        cfg13.d_model = 512
        cfg13.d_ff = 512   # 对齐正典 ITF FF=512
        base = T_iTransformer(cfg13)
        wrapper = FeatTokenIT(base, torch.from_numpy(ft_mu), torch.from_numpy(ft_sd))
        cfg_meta = dict(
            lr=3e-4, lradj='fixed', patience=6, epmax=EPMAX,
            d_model=512, d_ff=512, e_layers=CFG_IT['e_layers'],
            n_heads=CFG_IT['n_heads'], bs=256, wd=WD, look=common.LOOK, hor=common.HOR,
            engine_note='d512+lr3e-4恒定+bs256+PAT6 正典优化; 机制/数据/特征token与 ftok13(d128) 逐字同, 唯一变量=引擎配置',
            loss_mode='mse_on_pv_zspace_path30 (仅PV)',
            feat_token=dict(
                n_var_tokens=12, n_feat_tokens=1, mechanism='LoopFormer v2 同源: fembed+lnf+cat (L206/L224)',
                fembed='nn.Linear(66→d_model) + LayerNorm (LayerNorm 在 Linear 后, 对齐参考 L224)',
                stats='last, d15, d30, d60, m30, s30 (每通道; 通道=7基础+4机理, 不含dPV)',
                stats_def='d*=(last−x[-16/-31/-61])/15/30/60 (每分钟速率); m30/s30=x[-31:]均值/总体std(ddof=0)',
                stats_space='全局z空间窗口统计 → per-stat train 锚 z-score; 对物理统计等价 (正系数仿射), json披露',
                stat_norm_mu_head=[round(float(x), 4) for x in ft_mu[:6]],
                stat_norm_sd_head=[round(float(x), 4) for x in ft_sd[:6]],
                token_out='projection 输出丢弃 (同 LoopFormer), 仅作 encoder 上下文',
            ),
            channels=meta_channels(),
            provenance=('13tok = 12ch 基底 + 特征 token; 其余冻结=首批97dae0a配置; '
                        '预注册: 3种子(0,1,2) ΔR²(13tok−12ch) >= +0.01 → 正结果'),
        )
        res, mpt, best_state = harness.train_and_eval(
            f'itransformer 12ch+ftok s{k}', wrapper, data, k,
            device='cuda', lr=3e-4, bs=256, epmax=EPMAX,
            patience=6, lradj='fixed', wd=WD,
            uses_marks=True, uses_decoder=False, pred_fn=pred_it,
            cfg_meta=cfg_meta,
        )
        wrapper.load_state_dict(best_state)
        mp_va, aval = infer_val(wrapper, dval)
        res['tag'] = tag
        res['seed'] = int(k)
        res['total_seconds'] = round(time.time() - t0, 1)
        res['channels'] = meta_channels()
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
        torch.save({'state_dict': best_state}, os.path.join(CKPT_DIR, f'{tag}_best.pt'))
        print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} RMSE={res["dy30_RMSE"]:.4f} '
              f'val={res["best_val_mean_dy30_R2"]:.4f} best_ep={res["best_ep"]} '
              f'({res["total_seconds"]}s)', flush=True)

    # ---------- 配对分析: vs 12ch 与 vs 11ch ----------
    avail = sorted(int(re.search(r'_s(\d+)\.npz$', f).group(1))
                   for f in glob.glob(os.path.join(OUT, 'itransformer_ftok13_d512_s*.npz')))
    assert avail, '无 ftok13 产物'
    rng = np.random.default_rng(20261202)
    B = 10000
    per_seed, b12, b11 = {}, [], []
    for k in avail:
        z13 = np.load(os.path.join(OUT, f'itransformer_ftok13_d512_s{k}.npz'))
        z12 = np.load(CTRL12.format(k=k))
        z11 = np.load(CTRL11.format(k=k))
        assert np.array_equal(z13['anchors'], z12['anchors'])
        assert np.array_equal(z13['anchors'], z11['anchors'])
        p13 = z13['pred'].astype(np.float64)
        p12 = z12['pred'].astype(np.float64)
        p11 = z11['pred'].astype(np.float64)
        blk = z13['block'].astype(np.int64)
        r13, r12_, r11_ = r2_of(p13, mtte), r2_of(p12, mtte), r2_of(p11, mtte)
        ub, uinv = np.unique(blk, return_inverse=True)
        idx_by_b = [np.where(uinv == i)[0] for i in range(len(ub))]
        c12, c11 = [], []
        for _ in range(B):
            pick = rng.integers(0, len(ub), len(ub))
            sel = np.concatenate([idx_by_b[i] for i in pick])
            c12.append(r2_of(p13[sel], mtte[sel]) - r2_of(p12[sel], mtte[sel]))
            c11.append(r2_of(p13[sel], mtte[sel]) - r2_of(p11[sel], mtte[sel]))
        b12.append(np.array(c12))
        b11.append(np.array(c11))
        per_seed[k] = dict(r2_13tok=r13, r2_12ch=r12_, r2_11ch=r11_,
                           delta_vs12=r13 - r12_, delta_vs11=r13 - r11_)
        print(f'[pair s{k}] 13tok={r13:.4f} 12ch={r12_:.4f} 11ch={r11_:.4f} '
              f'Δ12={r13-r12_:+.4f} Δ11={r13-r11_:+.4f}', flush=True)

    prim = [k for k in avail if k in SEEDS_PRIMARY]
    pi = [avail.index(k) for k in prim]
    d12 = np.array([per_seed[k]['delta_vs12'] for k in avail])
    mean3 = float(np.mean(d12[pi]))
    verdict = '正结果: 特征 token 有增益 (>=+0.01)' if mean3 >= PRE_REG_DELTA \
        else '不可分辨: 12ch 基础上无分辨增益 (<+0.01)'
    a12 = np.mean(np.stack([b12[i] for i in pi], 0), 1)
    a11 = np.mean(np.stack([b11[i] for i in pi], 0), 1)
    lo12, hi12 = np.percentile(a12, [2.5, 97.5])
    lo11, hi11 = np.percentile(a11, [2.5, 97.5])
    pa = dict(
        pre_registered='3 种子 (0,1,2) 均值 ΔR²(ftok13_d512 − ftok13_d128) >= +0.01 → 引擎配置为主因; 否则特征/数据宇宙为主因',
        seeds=avail, seeds_primary=prim,
        per_seed=per_seed,
        delta_vs12_mean_primary=mean3,
        delta_vs12_std_primary=float(np.std(d12[pi])),
        delta_vs11_mean_primary=float(np.mean([per_seed[k]['delta_vs11'] for k in prim])),
        bootstrap=dict(B=B, unit='test 块 (6 个, 重采样)', seed_rng=20261202,
                       ci95_vs12=[float(lo12), float(hi12)], ci95_vs11=[float(lo11), float(hi11)]),
        verdict=verdict,
        control_12ch='results_baseline/itransformer_ftok13_s{k}.npz (d128 自身)',
        control_11ch='results_baseline/itransformer_mech12_s{k}.npz',
        anchors_check='逐位相等 assert 通过',
    )
    with io.open(os.path.join(OUT, 'itransformer_ftok13_d512_配对分析.json'), 'w', encoding='utf-8') as f:
        json.dump(pa, f, ensure_ascii=False, indent=1)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(json.dumps(pa, ensure_ascii=False, indent=1))


def meta_channels():
    from run_it_mech12 import BASE_CHANNELS, DERIVED
    return BASE_CHANNELS + DERIVED


if __name__ == '__main__':
    main()
