# -*- coding: utf-8 -*-
"""零训练诊断 (12-02): v2 的联合训练把多少线性可提取的钱留在了桌上?
变体:
  D729 = 岭回归直接读 729 维特征 (raw)          —— 对照, 应≈R729 0.7490
  D512 = 岭回归读 v2 训练后的 lnf(fembed(ft))    —— ITF 自身表征的线性天花板
判读: D512≫v2(0.7069) → 联合优化赤字实锤→刀F闭式锚; D512≈v2 → 表征丢信息→刀E/刀D
协议: train-only z, alpha网格val选, test单发, mt=Δy30 (与 ridge_stability 同式)。"""
import io, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

ROOT = r'C:\Users\hp\v106-level-forecast'
sys.path.insert(0, os.path.join(ROOT, 'baseline_baselines'))
import common  # noqa: E402

t0 = time.time()
D1 = np.load(os.path.join(ROOT, 'data', 'v106_run1_data.npz'), allow_pickle=True)
D3 = np.load(os.path.join(ROOT, 'data', 'v106_run3_data.npz'), allow_pickle=True)
D5b = np.load(os.path.join(ROOT, 'data', 'run5b_data.npz'), allow_pickle=True)
cols1 = [str(c) for c in D1['cols']]
cols3 = [str(c) for c in D3['cols']]
cols5 = [str(c) for c in D5b['cols']]
pv = D1['2203_LIC_1019B.PV'].astype(np.float64)
raw, mu, sd, run, split, aok = common.load_raw()
atrn, aval, atst, starts, w = common.build_anchors(run, split, aok)
HOR = 30
newc = [c for c in cols5 if c not in set(cols3)]

def stats6(arr, alist):  # 6统计 [last,d15,d30,d60,m30,s30]
    w = sliding_window_view(arr, 121)[np.asarray(alist) - 120].astype(np.float32)
    last = w[:, -1]
    o = np.stack([last, (last - w[:, -16]) / 15, (last - w[:, -31]) / 30,
                  (last - w[:, -61]) / 60, w[:, -31:].mean(1), w[:, -31:].std(1)], 1)
    del w
    return o

A126 = {k: np.concatenate([stats6(D1[c].astype(np.float32), a) for c in cols1], 1) for k, a in [('tr', atrn), ('va', aval), ('te', atst)]}
A78 = {k: np.concatenate([stats6(D5b[c].astype(np.float32), a) for c in newc], 1) for k, a in [('tr', atrn), ('va', aval), ('te', atst)]}

# F526: E1b 全时间线 (与 v106_it_feat_x e1b 块同式)
pv3 = D3[cols3[0]].astype(np.float64)
e_mv = D3['2203_LIC_1019B.MV'].astype(np.float64)
e_sv = D3['2203_LIC_1019B.SV'].astype(np.float64)
e_hica = D3['2203_HIC_1019A.MV'].astype(np.float64)
e_dev = D3['2203_LIC_1019B.DEV'].astype(np.float64)
e_ft = D3['2203_FT_1040.PV'].astype(np.float64)
e_fi = D3['2203_FIC_1009.PV'].astype(np.float64)
Dd = 2.3
h = np.clip(pv3, 0.5, 100) / 100 * Dd
ch_ = 2 * np.sqrt(np.clip(h * (Dd - h), 1e-6, None))
dp = np.diff(pv3, prepend=pv3[0])
u = dp * np.concatenate([[ch_[0]], ch_[:-1]])

def shift(a, k):
    return a.copy() if k == 0 else np.concatenate([np.full(k, a[0]), a[:-k]])

def roll(a, k):
    c = np.cumsum(np.concatenate([[0.0], a])); ii = np.arange(len(a))
    o = np.empty(len(a)); fu = ii >= k - 1
    o[fu] = (c[ii[fu] + 1] - c[ii[fu] + 1 - k]) / k
    o[~fu] = c[ii[~fu] + 1] / (ii[~fu] + 1) / k
    return o

from scipy.signal import lfilter
def ema(a, k):
    a_ = 1.0 / k
    return lfilter([a_], [1, -(1 - a_)], a)

Xm = np.stack([D3[c].astype(np.float64) for c in cols3], 1)
F0 = np.stack([g for j in range(len(cols3)) for g in
               [Xm[:, j], shift(Xm[:, j], 5), shift(Xm[:, j], 15), shift(Xm[:, j], 30),
                shift(Xm[:, j], 60), roll(Xm[:, j], 15), roll(Xm[:, j], 30), roll(Xm[:, j], 60),
                (Xm[:, j] - shift(Xm[:, j], 15)) / 15, (Xm[:, j] - shift(Xm[:, j], 30)) / 30]], 1)
ps = [shift(u, 1), shift(u, 2), shift(u, 3), shift(u, 5), shift(u, 10), roll(u, 15), roll(u, 30),
      roll(u, 60), (shift(u, 1) - shift(u, 30)) / 30, roll(dp, 30)]
for v in (e_mv, e_hica):
    ps += [shift(v, 1), shift(v, 15), shift(v, 30), shift(v, 60), roll(v, 30), (shift(v, 1) - shift(v, 30)) / 30]
ps += [shift(e_dev, 1), roll(e_dev, 5), roll(e_dev, 15), roll(e_dev, 30),
       (shift(e_dev, 1) - shift(e_dev, 15)) / 15, (shift(e_dev, 1) - shift(e_dev, 30)) / 30]
G = np.stack(ps, 1)
sat = np.clip(e_mv, 0.0, 100.0) / 100.0
E1x = []
for v in (pv3, e_dev, u, e_mv):
    E1x += [roll(v, 120), roll(v, 240), (v - shift(v, 60)) / 60, (v - shift(v, 120)) / 120]
for v in (pv3, e_dev, u):
    E1x += [ema(v, 10), ema(v, 30), ema(v, 60), ema(v, 120)]
E1x += [sat, roll(sat, 15), roll(sat, 60), u * sat, u * (1 - sat), e_dev * sat,
        e_dev * np.abs(e_dev) / 10, u * np.abs(u) / 10, roll(np.abs(e_dev), 15), roll(np.abs(u), 30),
        e_dev * e_dev / 10]
X1 = np.concatenate([F0, G, np.stack(E1x, 1)], 1)
E2x = []
for v in (pv3, e_dev, u, e_mv):
    E2x += [roll(v, 360), roll(v, 720), (v - shift(v, 240)) / 240]
for v in (pv3, e_dev, u):
    E2x += [ema(v, 5), ema(v, 90), ema(v, 240)]
E2x += [ema(e_sv, 30), roll(e_sv, 60), roll(e_sv, 240), roll(e_sv, 720),
        ema(e_ft, 30), roll(e_ft, 240), ema(e_fi, 30), roll(e_fi, 60),
        e_dev * roll(e_dev, 30), u * e_dev, sat * e_dev, roll(u, 5), roll(u, 90), roll(u, 180),
        roll(e_dev * sat, 30), roll(u * sat, 60), (sat - roll(sat, 60)) / 60]
F526 = np.concatenate([X1, np.stack(E2x, 1)], 1)
A526 = {'tr': F526[atrn], 'va': F526[aval], 'te': F526[atst]}
F = {k: np.concatenate([A126[k], A526[k], A78[k]], 1).astype(np.float64) for k in ('tr', 'va', 'te')}
print(f'特征729建好 {time.time()-t0:.0f}s', flush=True)

# v2 训练后的表征 lnf(fembed(ft_z))
sd_ckpt = torch.load(os.path.join(ROOT, 'results_baseline', 'ftx_logs', 'itrfeat_ftx_fheadv2_s0.pt'), map_location='cpu')
fembed = nn.Linear(729, 512)
lnf = nn.LayerNorm(512)
fembed.weight.data = sd_ckpt['fembed.weight'].clone(); fembed.bias.data = sd_ckpt['fembed.bias'].clone()
lnf.weight.data = sd_ckpt['lnf.weight'].clone(); lnf.bias.data = sd_ckpt['lnf.bias'].clone()
fembed.eval(); lnf.eval()
E = {}
with torch.no_grad():
    for k in ('tr', 'va', 'te'):
        E[k] = lnf(fembed(torch.from_numpy(F[k].astype(np.float32)))).numpy().astype(np.float64)
print(f'表征提取完成 {time.time()-t0:.0f}s', flush=True)

def mt_of(alist):
    a = np.asarray(alist)
    ia = a[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[a][:, None]).mean(1)

mt_tr, mt_va, mt_te = mt_of(atrn), mt_of(aval), mt_of(atst)
ntr, nva = len(atrn), len(aval)
ALPHAS = (0.3, 1, 3, 10, 30, 100)

def ridge_probe(Xdict, tag):
    X = np.concatenate([Xdict['tr'], Xdict['va'], Xdict['te']], 0)
    zm, zs = X[:ntr].mean(0), X[:ntr].std(0) + 1e-12
    Xz = (X - zm) / zs
    best = (-9, None, None)
    for al in ALPHAS:
        r = Ridge(alpha=al).fit(Xz[:ntr], mt_tr)
        p = r.predict(Xz[ntr:ntr + nva])
        tv = 1 - ((p - mt_va) ** 2).sum() / ((mt_va - mt_va.mean()) ** 2).sum()
        if tv > best[0]:
            best = (tv, al, r)
    tv, al, r = best
    pt = r.predict(Xz[ntr + nva:])
    tt = 1 - ((pt - mt_te) ** 2).sum() / ((mt_te - mt_te.mean()) ** 2).sum()
    print(f'[{tag}] dim={X.shape[1]} alpha={al} val={tv:.4f} TEST={tt:.4f}', flush=True)
    return dict(tag=tag, dim=int(X.shape[1]), alpha=float(al), val=float(tv), test=float(tt))

res = [ridge_probe(F, 'D729_raw729_对照R729复算'),
       ridge_probe(E, 'D512_v2表征lnf(fembed)')]
out = {'context': 'v2实际=0.7069(联合SGD); R729记录=0.7490; 判读: D512≫v2→优化赤字→刀F闭式锚; D512≈v2→表征丢信息→刀E/D',
       'res': res}
with io.open(os.path.join(ROOT, 'results_baseline', 'diag_表征线性天花板_诊断.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('DONE', round(time.time() - t0), 's', flush=True)
