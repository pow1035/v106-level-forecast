# -*- coding: utf-8 -*-
"""诊断: e1b 臂的输入特征喂给岭回归会怎样。
变体:
  R652  = 126 (run1 21ch×6统计) + 526 (E1b run3宽包机理特征)      — ITF 特征 token 的完整内容
  R1492 = R652 + 7ch×120 窗口展平                                  — ITF 全部输入(窗口+统计)
协议: train-only z-score, alpha 网格 val 选, test 单发 (与 e1b_linear_max 同式)。
对照: E1b ridge 526维 = 0.7385 (Mac), ITF e1b臂 = 0.6773, ridge 7ch窗口 = 0.6907。
"""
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
cols1 = [str(c) for c in D1['cols']]
cols3 = [str(c) for c in D3['cols']]
pv = D1['2203_LIC_1019B.PV'].astype(np.float64)
raw, mu, sd, run, split, aok = common.load_raw()
atrn, aval, atst, starts, w = common.build_anchors(run, split, aok)
HOR = 30

# ---- F126: run1 21ch × 6 统计 (Mac 式, 物理值) ----
def f126(alist):
    fs = []
    for c in cols1:
        a = D1[c].astype(np.float32)
        w = sliding_window_view(a, 121)[np.asarray(alist) - 120].astype(np.float32)
        last = w[:, -1]
        fs += [last, (last - w[:, -16]) / 15, (last - w[:, -31]) / 30, (last - w[:, -61]) / 60,
               w[:, -31:].mean(1), w[:, -31:].std(1)]
        del w
    return np.stack(fs, 1)

# ---- F526: E1b 构造 (run3 宽包, 逐字对齐 e1b_linear_max) ----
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
        ema(e_ft, 30), roll(e_ft, 240),
        ema(e_fi, 30), roll(e_fi, 60),
        e_dev * roll(e_dev, 30), u * e_dev, sat * e_dev, roll(u, 5), roll(u, 90), roll(u, 180),
        roll(e_dev * sat, 30), roll(u * sat, 60), (sat - roll(sat, 60)) / 60]
F526 = np.concatenate([X1, np.stack(E2x, 1)], 1)
print(f'F126 dim={f126(atrn).shape[1]}, F526 dim={F526.shape[1]} ({time.time()-t0:.0f}s)', flush=True)

# ---- 目标 ----
def mt_of(alist):
    a = np.asarray(alist)
    ia = a[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[a][:, None]).mean(1)

mt_tr, mt_va, mt_te = mt_of(atrn), mt_of(aval), mt_of(atst)
ALPHAS = (1, 3, 10, 30, 100, 300, 1000)

def ridge_run(Xfull, tag):
    X = Xfull   # 调用端已按 [tr, va, te] 锚点整理
    ntr, nva = len(atrn), len(aval)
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

res = []
F526_tr, F526_va, F526_te = F526[atrn], F526[aval], F526[atst]
A126_tr, A126_va, A126_te = f126(atrn), f126(aval), f126(atst)
Z7w = np.stack([(raw[c] - m) / s for c, m, s in zip(common.CHANNELS, mu, sd)], 1).astype(np.float64)
W = {k: common.make_windows(Z7w, a, starts).reshape(len(a), -1)
     for k, a in [('tr', atrn), ('va', aval), ('te', atst)]}
X652 = [np.concatenate([A126_tr, F526_tr], 1),
        np.concatenate([A126_va, F526_va], 1),
        np.concatenate([A126_te, F526_te], 1)]
res.append(ridge_run(np.concatenate(X652, 0), 'R651_126+525'))
# ---- F78: run5b 新通道 × 6 统计 (与 ITF _ext_r5b 同式) ----
D5b = np.load(os.path.join(ROOT, 'data', 'run5b_data.npz'), allow_pickle=True)
cols5 = [str(c) for c in D5b['cols']]
D3h = np.load(os.path.join(ROOT, 'data', 'v106_run3_data.npz'), allow_pickle=True)
have = set(str(c) for c in D3h['cols'])
newc = [c for c in cols5 if c not in have]
print(f'r5b 新通道 {len(newc)}', flush=True)

def f78(alist):
    fs = []
    for c in newc:
        a = D5b[c].astype(np.float32)
        w = sliding_window_view(a, 121)[np.asarray(alist) - 120].astype(np.float32)
        last = w[:, -1]
        fs += [last, (last - w[:, -16]) / 15, (last - w[:, -31]) / 30, (last - w[:, -61]) / 60,
               w[:, -31:].mean(1), w[:, -31:].std(1)]
        del w
    return np.stack(fs, 1)

A78_tr, A78_va, A78_te = f78(atrn), f78(aval), f78(atst)
X729 = [np.concatenate([x, f], 1) for x, f in zip(X652, [A78_tr, A78_va, A78_te])]
res.append(ridge_run(np.concatenate(X729, 0), 'R729_+run5b新13ch'))
X1569 = [np.concatenate([x, w], 1) for x, w in zip(X729, [W['tr'], W['va'], W['te']])]
res.append(ridge_run(np.concatenate(X1569, 0), 'R1569_+7ch窗口'))
X1491 = [np.concatenate([x, w], 1) for x, w in zip(X652, [W['tr'], W['va'], W['te']])]
res.append(ridge_run(np.concatenate(X1491, 0), 'R1491_+7ch窗口'))
with io.open(os.path.join(ROOT, 'results_baseline', 'ridge_e1b652_诊断.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print('DONE', round(time.time() - t0), 's')
