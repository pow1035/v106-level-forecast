# -*- coding: utf-8 -*-
"""诊断: Ridge 增益归因 — 4 条派生通道对线性模型哪些是冗余的。

变体: A=7ch(对照复算) B=7ch+dev C=7ch+u D=7ch+devI9+devI18 E=7ch+u+devI9+devI18(无dev)
另做冗余性核验: dev/devI9/devI18 与 PV/SV 窗口滞后线性重建的逐位差 (test 锚处应=0, w>=288 无收缩窗)。
管线逐字同 run_ridge (train 标准化, alpha 网格 val 选, test 单发)。
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common      # noqa: E402
import harness     # noqa: E402
from run_it_mech11 import rolling_mean_within_run, BASE_CHANNELS  # noqa: E402
from run_ridge_mech11 import ALPHA_GRID  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402


def r2_of(p, t):
    return 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()


raw, mu, sd, run, split, aok = common.load_raw()
pv = raw['2203_LIC_1019B.PV']
sv = raw['2203_LIC_1019B.SV']
N = len(run)
starts, w = common.block_index(run)

dev = pv - sv
dpv = np.diff(pv, prepend=pv[:1])
dpv[starts] = 0.0
h = np.clip(pv, 0.5, 100) / 100.0 * 2.3
chord = 2.0 * np.sqrt(h * (2.3 - h))
u = dpv * chord
devI9 = rolling_mean_within_run(dev, starts, 9)
devI18 = rolling_mean_within_run(dev, starts, 18)

# ---- 冗余性核验 (test 锚, w>=288 => 窗口内无 run 边界 => 收缩窗不触发) ----
atst = common.official_anchors()
rec18 = np.zeros(len(atst))
rec9 = np.zeros(len(atst))
recdev = np.zeros(len(atst))
for i, tau in enumerate(atst):
    recdev[i] = dev[tau]
    rec9[i] = dev[tau - 8:tau + 1].mean()
    rec18[i] = dev[tau - 17:tau + 1].mean()
print('[redundancy] max|dev-rec| =', float(np.abs(dev[atst] - recdev).max()),
      '| max|devI9-rec9| =', float(np.abs(devI9[atst] - rec9).max()),
      '| max|devI18-rec18| =', float(np.abs(devI18[atst] - rec18).max()))

Z7 = np.stack([(raw[c] - m) / s for c, m, s in zip(BASE_CHANNELS, mu, sd)], 1)


def zcol(x):
    trm = split == 0
    return ((x - x[trm].mean()) / x[trm].std()).astype(np.float32)


variants = {
    'A_7ch': [],
    'B_7ch+dev': [zcol(dev)],
    'C_7ch+u': [zcol(u)],
    'D_7ch+devI9+devI18': [zcol(devI9), zcol(devI18)],
    'E_7ch+u+devI9+devI18': [zcol(u), zcol(devI9), zcol(devI18)],
}

atrn, aval, atst2, starts2, w2 = common.build_anchors(run, split, aok)
mttr = common.make_targets(pv, atrn)[1]
mtva = common.make_targets(pv, aval)[1]
mtte = common.make_targets(pv, atst2)[1]
Xtr_i = common.make_windows(Z7, atrn, starts2)
Xva_i = common.make_windows(Z7, aval, starts2)
Xte_i = common.make_windows(Z7, atst2, starts2)

res_all = {}
for name, extra in variants.items():
    t0 = time.time()
    if extra:
        Zv = np.concatenate([Z7, np.stack(extra, 1)], 1).astype(np.float32)
        Xtr = common.make_windows(Zv, atrn, starts2)
        Xva = common.make_windows(Zv, aval, starts2)
        Xte = common.make_windows(Zv, atst2, starts2)
    else:
        Xtr, Xva, Xte = Xtr_i, Xva_i, Xte_i
    Xtr = Xtr.reshape(len(Xtr), -1).astype(np.float32)
    Xva = Xva.reshape(len(Xva), -1).astype(np.float32)
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32)
    zm, zs = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = (Xtr - zm) / zs, (Xva - zm) / zs, (Xte - zm) / zs
    best = (-9e9, None, None)
    for a in ALPHA_GRID:
        r = Ridge(alpha=a).fit(Xtr, mttr)
        v = harness.r2(r.predict(Xva), mtva)
        if v > best[0]:
            best = (v, a, r)
    v, a, r = best
    rt = harness.r2(r.predict(Xte), mtte)
    res_all[name] = dict(alpha=float(a), val=float(v), test=float(rt))
    print(f'[{name}] alpha={a} val={v:.4f} test={rt:.4f} ({time.time()-t0:.0f}s)', flush=True)

with io.open(os.path.join(HERE, 'results', 'diag_ridge_channel_groups_结果.json'), 'w', encoding='utf-8') as f:
    json.dump(res_all, f, ensure_ascii=False, indent=1)
print('DONE')
