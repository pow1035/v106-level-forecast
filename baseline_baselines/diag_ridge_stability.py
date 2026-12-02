# -*- coding: utf-8 -*-
"""ridge 最优结果的不确定性核验 (岭回归无种子随机性, 用正确工具):
① alpha 全网格的 test 稳定性 (诊断性披露, 不选型)
② 块级 bootstrap CI (6 test 块重采样 B=10000)
对象: R729 (+run5b) 与 R1569 (+7ch窗口) 两个最优变体。"""
import io
import json
import os
import sys
import time

import numpy as np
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

def f126(alist):
    fs = []
    for c in cols1:
        a = D1[c].astype(np.float32)
        w = sliding_window_view(a, 121)[np.asarray(alist) - 120].astype(np.float32)
        fs += [w[:, -1], (w[:, -1] - w[:, -16]) / 15, (w[:, -1] - w[:, -31]) / 30,
               (w[:, -1] - w[:, -61]) / 60, w[:, -31:].mean(1), w[:, -31:].std(1)]
        del w
    return np.stack(fs, 1)

def f78(alist):
    fs = []
    for c in newc:
        a = D5b[c].astype(np.float32)
        w = sliding_window_view(a, 121)[np.asarray(alist) - 120].astype(np.float32)
        fs += [w[:, -1], (w[:, -1] - w[:, -16]) / 15, (w[:, -1] - w[:, -31]) / 30,
               (w[:, -1] - w[:, -61]) / 60, w[:, -31:].mean(1), w[:, -31:].std(1)]
        del w
    return np.stack(fs, 1)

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

A126 = {k: f126(a) for k, a in [('tr', atrn), ('va', aval), ('te', atst)]}
A526 = {'tr': F526[atrn], 'va': F526[aval], 'te': F526[atst]}
A78 = {k: f78(a) for k, a in [('tr', atrn), ('va', aval), ('te', atst)]}
Z7 = np.stack([(raw[c] - m) / s for c, m, s in zip(common.CHANNELS, mu, sd)], 1).astype(np.float64)
W = {k: common.make_windows(Z7, a, starts).reshape(len(a), -1)
     for k, a in [('tr', atrn), ('va', aval), ('te', atst)]}

def build(kind):
    per_split = []
    for k in ('tr', 'va', 'te'):
        blocks = [A126[k], A526[k]]
        if kind in ('R729', 'R1569'):
            blocks.append(A78[k])
        if kind == 'R1569':
            blocks.append(W[k])
        per_split.append(np.concatenate(blocks, 1))
    return np.concatenate(per_split, 0)

def mt_of(alist):
    a = np.asarray(alist)
    ia = a[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[a][:, None]).mean(1)

mt_tr, mt_va = mt_of(atrn), mt_of(aval)
mt_te = mt_of(atst)
ntr, nva = len(atrn), len(aval)
blk = run[atst].astype(int)
ub = np.unique(blk)
idx_by_b = [np.where(blk == b)[0] for b in ub]
rng = np.random.default_rng(20261202)
B = 10000
ALPHAS = (0.3, 1, 3, 10, 30, 100)

out = {}
for kind in ('R729', 'R1569'):
    X = build(kind)
    zm, zs = X[:ntr].mean(0), X[:ntr].std(0) + 1e-12
    Xz = (X - zm) / zs
    r = Ridge(alpha=1.0).fit(Xz[:ntr], mt_tr)   # val 选型=alpha 1 (与主诊断一致)
    pt = r.predict(Xz[ntr + nva:])
    tt = 1 - ((pt - mt_te) ** 2).sum() / ((mt_te - mt_te.mean()) ** 2).sum()
    # ① alpha 全网格 test 稳定性 (诊断披露)
    alpha_tab = {}
    for al in ALPHAS:
        rr = Ridge(alpha=al).fit(Xz[:ntr], mt_tr)
        ptt = rr.predict(Xz[ntr + nva:])
        alpha_tab[str(al)] = round(float(1 - ((ptt - mt_te) ** 2).sum() / ((mt_te - mt_te.mean()) ** 2).sum()), 4)
    # ② 块级 bootstrap CI
    boots = []
    for _ in range(B):
        pick = rng.integers(0, len(ub), len(ub))
        sel = np.concatenate([idx_by_b[i] for i in pick])
        boots.append(1 - ((pt[sel] - mt_te[sel]) ** 2).sum() / ((mt_te[sel] - mt_te[sel].mean()) ** 2).sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out[kind] = dict(test_alpha1=round(float(tt), 4), alpha_test_table=alpha_tab,
                     boot=dict(B=B, unit='test块(6,重采样)', seed=20261202,
                               ci95=[round(float(lo), 4), round(float(hi), 4)]))
    print(f'[{kind}] test@alpha1={tt:.4f} | alpha表={alpha_tab} | CI95=[{lo:.4f},{hi:.4f}]', flush=True)

with io.open(os.path.join(ROOT, 'results_baseline', 'ridge_stability_核验.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('DONE', round(time.time() - t0), 's')
