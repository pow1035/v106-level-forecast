# E1b: 线性天花板继续拉(更长窗/更多EMA/交互) + E1块级R²稳定性
import numpy as np, json, time
from sklearn.linear_model import Ridge
from scipy.signal import lfilter
t0 = time.time()
D = np.load('/tmp/v106_run3_data.npz', allow_pickle=True)
cols = [str(c) for c in D['cols']]
pv = D[cols[0]].astype(np.float64)
mv = D['2203_LIC_1019B.MV'].astype(np.float64)
sv = D['2203_LIC_1019B.SV'].astype(np.float64)
hica = D['2203_HIC_1019A.MV'].astype(np.float64)
dev = D['2203_LIC_1019B.DEV'].astype(np.float64)
ft = D['2203_FT_1040.PV'].astype(np.float64)
fi = D['2203_FIC_1009.PV'].astype(np.float64)
si = D['split_i']; aok = D['aok']; N = len(pv); HOR = 30
OUT = '/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
TF = np.load(f'{OUT}/timesfm3_run2_all.npz', allow_pickle=True)
atst = TF['anchors'].astype(int)
sp = np.full(N, -1); sp[aok] = si[aok]
base = np.where(aok)[0]; base = base[base >= 119]
aval = base[sp[base] == 1]; atrn = base[sp[base] == 0]
blk = TF['block'].astype(int)

Dd = 2.3
h = np.clip(pv, 0.5, 100) / 100 * Dd
ch = 2 * np.sqrt(np.clip(h * (Dd - h), 1e-6, None))
dp = np.diff(pv, prepend=pv[0])
u = dp * np.concatenate([[ch[0]], ch[:-1]])

def shift(a, k):
    return a.copy() if k == 0 else np.concatenate([np.full(k, a[0]), a[:-k]])

def roll(a, k):
    c = np.cumsum(np.concatenate([[0.0], a])); ii = np.arange(len(a))
    o = np.empty(len(a)); fu = ii >= k - 1
    o[fu] = (c[ii[fu] + 1] - c[ii[fu] + 1 - k]) / k
    o[~fu] = c[ii[~fu] + 1] / (ii[~fu] + 1) / k
    return o

def ema(a, k):
    a_ = 1.0 / k
    return lfilter([a_], [1, -(1 - a_)], a)

def rich10(v):
    return [v, shift(v,5), shift(v,15), shift(v,30), shift(v,60),
            roll(v,15), roll(v,30), roll(v,60), (v - shift(v,15)) / 15, (v - shift(v,30)) / 30]

Xmat = np.stack([D[c].astype(np.float64) for c in cols], 1)
F0 = np.stack([f for j in range(len(cols)) for f in rich10(Xmat[:, j])], 1)   # 420

def mech_all():
    ps = [shift(u,1), shift(u,2), shift(u,3), shift(u,5), shift(u,10), roll(u,15), roll(u,30), roll(u,60),
          (shift(u,1) - shift(u,30)) / 30, roll(dp,30)]
    for v in (mv, hica):
        ps += [shift(v,1), shift(v,15), shift(v,30), shift(v,60), roll(v,30), (shift(v,1) - shift(v,30)) / 30]
    ps += [shift(dev,1), roll(dev,5), roll(dev,15), roll(dev,30),
           (shift(dev,1) - shift(dev,15)) / 15, (shift(dev,1) - shift(dev,30)) / 30]
    return np.stack(ps, 1)

G = mech_all()  # 28

# --- E1 的 39 个 (复刻,保证可比) ---
sat = np.clip(mv, 0.0, 100.0) / 100.0
E1x = []
for v in (pv, dev, u, mv):
    E1x += [roll(v,120), roll(v,240), (v - shift(v,60)) / 60, (v - shift(v,120)) / 120]
for v in (pv, dev, u):
    E1x += [ema(v,10), ema(v,30), ema(v,60), ema(v,120)]
E1x += [sat, roll(sat,15), roll(sat,60), u * sat, u * (1 - sat), dev * sat,
        dev * np.abs(dev) / 10, u * np.abs(u) / 10, roll(np.abs(dev),15), roll(np.abs(u),30), dev * dev / 10]
X1 = np.concatenate([F0, G, np.stack(E1x, 1)], 1)   # 487 = E1

# --- E1b 新增 ---
E2x = []
for v in (pv, dev, u, mv):
    E2x += [roll(v,360), roll(v,720), (v - shift(v,240)) / 240]
for v in (pv, dev, u):
    E2x += [ema(v,5), ema(v,90), ema(v,240)]
E2x += [ema(sv,30), roll(sv,60), roll(sv,240), roll(sv,720),
        ema(ft,30), roll(ft,60), roll(ft,240),
        ema(fi,30), roll(fi,60),
        dev * roll(dev,30), u * dev, sat * dev, roll(u,5), roll(u,90), roll(u,180),
        roll(dev * sat,30), roll(u * sat,60), (sat - roll(sat,60)) / 60]
X2 = np.concatenate([X1, np.stack(E2x, 1)], 1)   # ~524

rows = np.concatenate([atrn, aval, atst])
ntr, nva = len(atrn), len(aval)

def run(Xmfull, tag, alphas=(1, 3, 10, 30, 100, 300, 1000)):
    Xm = Xmfull[rows]
    zm = Xm[:ntr].mean(0); zs = Xm[:ntr].std(0) + 1e-12
    Xz = (Xm - zm) / zs
    mt_r = None
    ia = atrn[:, None] + np.arange(1, HOR + 1)[None, :]
    mt_r = (pv[ia] - pv[atrn][:, None]).mean(1)
    ia = aval[:, None] + np.arange(1, HOR + 1)[None, :]
    mt_v = (pv[ia] - pv[aval][:, None]).mean(1)
    best = (-9, None, None)
    for al in alphas:
        r = Ridge(alpha=al).fit(Xz[:ntr], mt_r)
        p = r.predict(Xz[ntr:ntr + nva])
        tv = 1 - ((p - mt_v) ** 2).sum() / ((mt_v - mt_v.mean()) ** 2).sum()
        print('  alpha=%d val=%.4f' % (al, tv), flush=True)
        if tv > best[0]: best = (tv, al, r)
    tv, al, r = best
    pt = r.predict(Xz[ntr + nva:])
    ia = atst[:, None] + np.arange(1, HOR + 1)[None, :]
    mt_t = (pv[ia] - pv[atst][:, None]).mean(1)
    tt = 1 - ((pt - mt_t) ** 2).sum() / ((mt_t - mt_t.mean()) ** 2).sum()
    print(f'[{tag}] dim={Xm.shape[1]} alpha={al} val={tv:.4f} TEST={tt:.4f} ({time.time()-t0:.0f}s)', flush=True)
    return tv, tt, al, pt, mt_t

v1, t1, a1, pt1, mt_t = run(X1, 'E1复刻')
# E1 块级稳定性
print('E1 test 分块:', flush=True)
for b in sorted(set(blk)):
    m = blk == b
    rb = 1 - ((pt1[m] - mt_t[m]) ** 2).sum() / ((mt_t[m] - mt_t[m].mean()) ** 2).sum()
    print('  block %d n=%d R²=%.4f' % (b, m.sum(), rb), flush=True)
v2, t2, a2, pt2, _ = run(X2, 'E1b再拉满')
np.save('/tmp/v106_audit2/e1b_pred_val.npy', r.predict(Xz[ntr:ntr + nva])) if False else None
    json.dump({'E1': {'val': v1, 'test': t1, 'alpha': a1},
           'E1b': {'val': v2, 'test': t2, 'alpha': a2, 'dim': int(X2.shape[1])}},
          open('/tmp/v106_audit2/e1b_实验.json', 'w'))
np.save('/tmp/v106_audit2/e1b_pred_test.npy', pt2)
np.save('/tmp/v106_audit2/e1b_pred_val.npy', r.predict(Xz[ntr:ntr + nva]))
print('DONE', time.time() - t0, flush=True)
