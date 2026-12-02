# -*- coding: utf-8 -*-
# Mac 口径 R729r 重建 (c-ac, 2026-12-02): 同 729 特征定义, 数据源全部换 run5b(55ch, raw 口径)
# 目的: LF729 臂前置弹药 (LoopFormer 骨架 + R729r born 地板); 本身是合法新臂, test 单发
# 与 R729(MA5 口径, Windows)的关系: 同特征定义不同数据口径, 数字只作披露不直接配对
# 对表目标: Windows diag_ridge_e1b652 R729 val=0.7337011003704889 test=0.7490347908144073 (alpha=1.0)
# 协议: F126(run1 21ch×6统计) + F526(E1b run3机理) + F78(run5b新13ch×6统计), train-only z-score,
#       alpha 网格(1,3,10,30,100,300,1000) val 选, 与 Windows diag_ridge_e1b652.py 逐字对齐.
# 纪律: R729 的 test 复算=与 Windows 同一评估动作的对表(审计面, 非新评估);
#       残差探针只在 train 拟合 + val 评测, 不碰 test.
# 产出: bornitf/r729r_born.npz (coef/zm/zs/alpha + Xz三段 + mt三段) — born 臂点火弹药
import io, json, os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

t0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

# --- Mac 路径接线: common.ROOT 指向 /tmp/v106_newresearch, DATA 需含 run1+官方锚 ---
DATA_DIR = os.path.join(os.path.dirname(HERE), 'data')
os.makedirs(DATA_DIR, exist_ok=True)
for src, dst in [
    ('/tmp/v106_run1_data.npz', 'v106_run1_data.npz'),
    ('/Users/c/v106_github/data/official_anchors_timesfm3_run2_all.npz', 'official_anchors_timesfm3_run2_all.npz'),
]:
    p = os.path.join(DATA_DIR, dst)
    if not os.path.exists(p):
        os.symlink(src, p)

D5b = np.load('/tmp/v106_run5b_data.npz', allow_pickle=True)
_D1 = np.load('/tmp/v106_run1_data.npz', allow_pickle=True)
_D3 = np.load('/tmp/v106_run3_data.npz', allow_pickle=True)
cols1 = [str(c) for c in _D1['cols']]   # 21ch 定义列名, 数据从 run5b 取 (raw 口径)
cols3 = [str(c) for c in _D3['cols']]   # 42ch 定义列名, 数据从 run5b 取
cols5 = [str(c) for c in D5b['cols']]
D1 = D5b; D3 = D5b
# PV 口径 assert: run5b PV == run4 PV 逐位 (mt 口径统一到 Mac 创新线)
_d4 = np.load('/tmp/v106_run4_data.npz', allow_pickle=True)
assert np.array_equal(D5b['2203_LIC_1019B.PV'].astype(np.float64), _d4['2203_LIC_1019B.PV'].astype(np.float64)), 'run5b PV != run4 PV'
pv = D1['2203_LIC_1019B.PV'].astype(np.float64)
raw, mu, sd, run, split, aok = common.load_raw()
atrn, aval, atst, starts, w = common.build_anchors(run, split, aok)
HOR = 30
# 锚与官方逐位 + 与 Mac 创新线 mt 口径披露 (run1=MA5 口径, 与 run4 raw 不同, born 臂内部自洽)
OFF = np.load('/Users/c/v106_github/data/official_anchors_timesfm3_run2_all.npz')['anchors'].astype(int)
assert np.array_equal(atst, OFF), 'test 锚与官方 20152 不逐位!'
newc = [c for c in cols5 if c not in set(cols3)]  # run5b−run3 = 13ch, 与 Windows F78 定义同式
print(f'锚 OK tr/va/te={len(atrn)}/{len(aval)}/{len(atst)}, run5b新通道={len(newc)}', flush=True)

# ---- F126: run1 21ch × 6 统计 (逐字 Windows) ----
def f126(alist):
    fs = []
    for c in cols1:
        a = D1[c].astype(np.float32)
        w_ = sliding_window_view(a, 121)[np.asarray(alist) - 120].astype(np.float32)
        last = w_[:, -1]
        fs += [last, (last - w_[:, -16]) / 15, (last - w_[:, -31]) / 30, (last - w_[:, -61]) / 60,
               w_[:, -31:].mean(1), w_[:, -31:].std(1)]
        del w_
    return np.stack(fs, 1)

# ---- F526: E1b 构造 (逐字 Windows diag) ----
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

# ---- F78: run5b 新 13ch × 6 统计 (逐字 Windows) ----
def f78(alist):
    fs = []
    for c in newc:
        a = D5b[c].astype(np.float32)
        w_ = sliding_window_view(a, 121)[np.asarray(alist) - 120].astype(np.float32)
        last = w_[:, -1]
        fs += [last, (last - w_[:, -16]) / 15, (last - w_[:, -31]) / 30, (last - w_[:, -61]) / 60,
               w_[:, -31:].mean(1), w_[:, -31:].std(1)]
        del w_
    return np.stack(fs, 1)

def mt_of(alist):
    a = np.asarray(alist)
    ia = a[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[a][:, None]).mean(1)

mt_tr, mt_va, mt_te = mt_of(atrn), mt_of(aval), mt_of(atst)
A126 = [f126(a) for a in (atrn, aval, atst)]
F526s = [F526[a] for a in (atrn, aval, atst)]
A78 = [f78(a) for a in (atrn, aval, atst)]
print(f'特征构造完 dim=126/{F526.shape[1]}/{len(newc)*6} ({time.time()-t0:.0f}s)', flush=True)

X = np.concatenate([np.concatenate(x, 1) for x in zip(A126, F526s, A78)], 0)
ntr, nva = len(atrn), len(aval)
zm, zs = X[:ntr].mean(0), X[:ntr].std(0) + 1e-12
Xz = (X - zm) / zs
mt_all = np.concatenate([mt_tr, mt_va, mt_te], 0)

ALPHAS = (1, 3, 10, 30, 100, 300, 1000)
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
print(f'[R729r重建(raw口径)] dim={X.shape[1]} alpha={al} val={tv:.6f} test={tt:.6f}', flush=True)
dv, dt = abs(tv - 0.7337011003704889), abs(tt - 0.7490347908144073)
print(f'对表: Δval={dv:.2e} Δtest={dt:.2e} -> {"PASS" if max(dv, dt) < 0.002 else "FAIL"}', flush=True)
# R729r 是新口径新臂, 不与 Windows MA5 口径配对, 只披露对比
disc = {'R729_MA5_win': {'val': 0.7337011003704889, 'test': 0.7490347908144073}}

# ---- born 弹药落盘 ----
pz_tr = r.predict(Xz[:ntr]); pz_va = r.predict(Xz[ntr:ntr + nva])
res_tr, res_va = mt_tr - pz_tr, mt_va - pz_va
np.savez_compressed(os.path.join(HERE, 'r729r_born.npz'),
                    coef=r.coef_.astype(np.float64), intercept=np.float64(r.intercept_),
                    zm=zm, zs=zs, alpha=np.int64(al),
                    Xtr=Xz[:ntr].astype(np.float32), Xva=Xz[ntr:ntr + nva].astype(np.float32),
                    Xte=Xz[ntr + nva:].astype(np.float32),
                    mt_tr=mt_tr, mt_va=mt_va, mt_te=mt_te,
                    pred_tr=pz_tr, pred_va=pz_va, pred_te=pt)
print(f'born 弹药落盘 r729r_born.npz ({time.time()-t0:.0f}s)', flush=True)

# ---- 残差可学性探针 (train 拟合 / val 评测, 不碰 test) ----
def r2v(p): return 1 - ((p - mt_va) ** 2).sum() / ((mt_va - mt_va.mean()) ** 2).sum()
base_va = tv
print(f'\n残差探针基线 R729 val={base_va:.4f}', flush=True)
results = {}

from sklearn.ensemble import HistGradientBoostingRegressor
Xtr32 = Xz[:ntr].astype(np.float32); Xva32 = Xz[ntr:ntr + nva].astype(np.float32)
for mi in (200, 400):
    for lr in (0.05, 0.1):
        hgb = HistGradientBoostingRegressor(max_iter=mi, learning_rate=lr, random_state=0)
        hgb.fit(Xtr32, res_tr)
        dv_ = r2v(pz_va + hgb.predict(Xva32)) - base_va
        results[f'hgb_mi{mi}_lr{lr}'] = float(dv_)
        print(f'HGB mi={mi} lr={lr}: Δval={dv_:+.4f}', flush=True)

import torch, torch.nn as nn
torch.manual_seed(0)
class ResMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 1))
    def forward(self, x): return self.net(x).squeeze(-1)
m = ResMLP(ntr and X.shape[1])
opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
Xtr_t = torch.from_numpy(Xz[:ntr].astype(np.float32)); rtr_t = torch.from_numpy(res_tr.astype(np.float32))
Xva_t = torch.from_numpy(Xva32)
bs = 2048
g = torch.Generator().manual_seed(0)
for ep in range(5):
    m.train(); perm = torch.randperm(ntr, generator=g)
    for i in range(0, ntr, bs):
        idx = perm[i:i + bs]
        opt.zero_grad()
        loss = ((m(Xtr_t[idx]) - rtr_t[idx]) ** 2).mean()
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        dv_ = r2v(pz_va + m(Xva_t).numpy()) - base_va
    print(f'MLP ep{ep+1}: Δval={dv_:+.4f}', flush=True)
results['mlp_ep5'] = float(dv_)

best_hgb = max(v for k, v in results.items() if k.startswith('hgb'))
print(f'\n=== 探针判决 ===')
print(f'HGB 最佳 Δval={best_hgb:+.4f} | MLP ep5 Δval={results["mlp_ep5"]:+.4f}')
print(f'点火线 Δval>=+0.008: {"GO" if max(best_hgb, results["mlp_ep5"]) >= 0.008 else "NO-GO"}')
json.dump(results, open(os.path.join(HERE, 'probe_residual_result.json'), 'w'), indent=1)
print('DONE', round(time.time() - t0), 's')
