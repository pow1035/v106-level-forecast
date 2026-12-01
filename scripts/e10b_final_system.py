# E10b: 系统终测 — TRL512三种子均值为深度成员 (干净重写,dim参数化)
import numpy as np, json, time
from sklearn.linear_model import Ridge
from scipy.signal import lfilter
t0 = time.time()
import torch, torch.nn as nn
D_ = np.load('/tmp/v106_run3_data.npz', allow_pickle=True)
cols = [str(c) for c in D_['cols']]
pv = D_[cols[0]].astype(np.float64)
mv = D_['2203_LIC_1019B.MV'].astype(np.float64)
hica = D_['2203_HIC_1019A.MV'].astype(np.float64)
dev = D_['2203_LIC_1019B.DEV'].astype(np.float64)
si = D_['split_i']; aok = D_['aok']; run = D_['run']; N = len(pv); HOR = 30; LOOK = 120
OUT = '/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
TF = np.load(f'{OUT}/timesfm3_run2_all.npz', allow_pickle=True)
atst = TF['anchors'].astype(int); blkA = TF['block'].astype(int)
sp = np.full(N, -1); sp[aok] = si[aok]
base0 = np.where(aok)[0]; base0 = base0[base0 >= 119]
aval = base0[sp[base0] == 1]; atrn = base0[sp[base0] == 0]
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

Xmat = np.stack([D_[c].astype(np.float64) for c in cols], 1)
F0 = np.stack([f_ for j in range(len(cols)) for f_ in rich10(Xmat[:, j])], 1)
ps = [shift(u,1), shift(u,2), shift(u,3), shift(u,5), shift(u,10), roll(u,15), roll(u,30), roll(u,60),
      (shift(u,1) - shift(u,30)) / 30, roll(dp,30)]
for v in (mv, hica):
    ps += [shift(v,1), shift(v,15), shift(v,30), shift(v,60), roll(v,30), (shift(v,1) - shift(v,30)) / 30]
ps += [shift(dev,1), roll(dev,5), roll(dev,15), roll(dev,30),
       (shift(dev,1) - shift(dev,15)) / 15, (shift(dev,1) - shift(dev,30)) / 30]
G = np.stack(ps, 1)
sat = np.clip(mv, 0.0, 100.0) / 100.0
E1x = []
for v in (pv, dev, u, mv):
    E1x += [roll(v,120), roll(v,240), (v - shift(v,60)) / 60, (v - shift(v,120)) / 120]
for v in (pv, dev, u):
    E1x += [ema(v,10), ema(v,30), ema(v,60), ema(v,120)]
E1x += [sat, roll(sat,15), roll(sat,60), u * sat, u * (1 - sat), dev * sat,
        dev * np.abs(dev) / 10, u * np.abs(u) / 10, roll(np.abs(dev),15), roll(np.abs(u),30), dev * dev / 10]
X487 = np.concatenate([F0, G, np.stack(E1x, 1)], 1)

def tgt(alist):
    ia = np.asarray(alist)[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[np.asarray(alist)][:, None]).mean(1)

rows = np.concatenate([atrn, aval, atst])
ntr, nva = len(atrn), len(aval)
Fm = X487[rows][:ntr].mean(0); Fs = X487[rows][:ntr].std(0) + 1e-12
Xf = ((X487[rows] - Fm) / Fs).astype(np.float32)
ridge = Ridge(alpha=1).fit(Xf[:ntr].astype(np.float64), tgt(atrn))
mpE1_v = ridge.predict(Xf[ntr:ntr + nva]); mpE1_t = ridge.predict(Xf[ntr + nva:])
mt_v, mt_t = tgt(aval), tgt(atst)
y_t = pv[atst]
print('E1: val=%.4f test=%.4f (%.0fs)' % (
    1 - ((mpE1_v - mt_v) ** 2).sum() / ((mt_v - mt_v.mean()) ** 2).sum(),
    1 - ((mpE1_t - mt_t) ** 2).sum() / ((mt_t - mt_t.mean()) ** 2).sum(), time.time() - t0), flush=True)

C = 9
class TRLMoE(nn.Module):
    def __init__(self, Dm):
        super().__init__()
        self.embed = nn.Linear(LOOK, Dm); self.fembed = nn.Linear(487, Dm)
        self.ln = nn.LayerNorm(Dm); self.lnf = nn.LayerNorm(Dm)
        layer = nn.TransformerEncoderLayer(Dm, 8, dim_feedforward=2 * Dm, dropout=0.0,
                                           batch_first=True, activation='gelu', norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.teacher = nn.Linear(487, 1)
        self.e_int = nn.Linear(Dm, HOR); self.e_lvl = nn.Linear(Dm, HOR); self.e_ramp = nn.Linear(Dm, HOR)
        self.gate = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 3))
        w = torch.arange(1, HOR + 1, dtype=torch.float32)
        self.register_buffer('wcum', torch.cumsum((HOR + 1 - w), dim=0) / (HOR * (HOR + 1) / 2))
        self.alpha = nn.Parameter(torch.zeros(Dm)); self.prior = nn.Parameter(torch.zeros(C, C))
    def forward(self, x, ft, base):
        mu_ = x.mean(1); sd_ = x.std(1, unbiased=False)
        xw = (x - mu_[:, None, :]) / (sd_[:, None, :] + 1e-5)
        t = self.ln(self.embed(xw.permute(0, 2, 1)))
        g_in = torch.stack([xw[:, :, 2].abs().mean(1), xw[:, :, 4].mean(1), xw[:, :, 5].mean(1),
                            xw[:, :, 6].mean(1), xw[:, :, 3].mean(1), xw[:, :, 1].mean(1), base / 10.0], 1)
        g = torch.softmax(self.gate(g_in), dim=1)
        tt = self.enc(t, mask=self.prior)
        for k in range(3):
            if k > 0:
                tt = tt + self.alpha * self.enc(tt, mask=self.prior)
            p1 = self.e_int(tt[:, :C])[:, 3, :]
            path1 = torch.cumsum(p1, dim=1) * sd_[:, 0:1]
            p2 = self.e_lvl(tt[:, :C]).permute(0, 2, 1)[:, :, 0]
            path2 = p2 * sd_[:, 0:1]
            s3 = self.e_ramp(tt[:, :C]).mean(dim=1)[:, 0]
            path3 = s3[:, None] * self.wcum[None, :] * sd_[:, 0:1]
            delta = g[:, 0] * path1.mean(1) + g[:, 1] * path2.mean(1) + g[:, 2] * path3.mean(1)
        return base + delta

st = {c: {'mean': float(m), 'std': float(s)} for c, m, s in zip(cols, D_['mu'], D_['sd'])}
sarr = [pv, D_['2203_LIC_1019B.SV'].astype(np.float64), dev, u, mv,
        roll(dev, 9), roll(dev, 18), D_['2203_FT_1040.PV'].astype(np.float64), D_['2203_FIC_1009.PV'].astype(np.float64)]
trm = (si == 0)
sm = np.array([a[trm].mean() for a in sarr]); ss = np.array([a[trm].std() for a in sarr])
Z = np.stack([(a - m) / (s + 1e-12) for a, m, s in zip(sarr, sm, ss)], 1).astype(np.float32)
starts = {k: int(np.where(run == k)[0][0]) for k in sorted(set(run.tolist()))}

def windows(alist):
    idx = np.arange(LOOK)[None, :] + np.asarray(alist, dtype=np.int64)[:, None] - (LOOK - 1)
    bs = np.array([starts[run[i]] for i in alist], dtype=np.int64)[:, None]
    ok = idx >= bs
    Xw = Z[np.clip(idx, 0, None)]; Xw[~ok] = 0.0
    return Xw.astype(np.float32)

Xw_va = windows(aval)
b_v = torch.tensor(ridge.predict(Xf[ntr:ntr + nva]).astype(np.float32))
fvt = torch.tensor(Xf[ntr:ntr + nva])
vals = []
for k in range(3):
    mdl = TRLMoE(512)
    mdl.load_state_dict(torch.load(f'/tmp/v106_audit2/trl_runs/trl512_s{k}.pt', map_location='cpu'))
    mdl.eval()
    mpv = []
    with torch.no_grad():
        for i in range(0, nva, 4096):
            mpv.append(mdl(torch.tensor(Xw_va[i:i + 4096]), fvt[i:i + 4096], b_v[i:i + 4096]))
    vals.append(torch.cat(mpv).numpy())
mpT512_v = np.mean(vals, 0)
mpT512_t = np.mean([np.load(f'/tmp/v106_audit2/trl_runs/trl512_s{k}_pred.npy') for k in range(3)], 0).astype(np.float64)
print('TRL512三种子均值: val=%.4f test=%.4f (%.0fs)' % (
    1 - ((mpT512_v - mt_v) ** 2).sum() / ((mt_v - mt_v.mean()) ** 2).sum(),
    1 - ((mpT512_t - mt_t) ** 2).sum() / ((mt_t - mt_t.mean()) ** 2).sum(), time.time() - t0), flush=True)

loop_v = np.mean([np.load(f'/tmp/v106_audit2/loop_{t}_valpred.npy') for t in ('f1', 'f1_s1', 'f1_s2')], 0)
loop_t = np.mean([np.load(f'{OUT}/loop_{t}.npz', allow_pickle=True)['pred'].astype(np.float64) for t in ('f1', 'f1_s1', 'f1_s2')], 0)
tvA = np.load(f'{OUT}/timesfm3_val_all.npz', allow_pickle=True)
vanch = tvA['anchors'].astype(int)
keepv = np.isin(aval, vanch); posv = vanch.searchsorted(aval[keepv])
kidx = keepv.nonzero()[0]
mt_A = mt_v[kidx]; yA = pv[aval[keepv]]
rvA = np.load(f'{OUT}/itrfeat_refeat1_valpred.npz', allow_pickle=True)
def r2mp(m, mt): return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

CONFIGS = {
    'A_四成员[E1,trl512,tf,ref]': [mpE1_v[kidx], mpT512_v[kidx], (tvA['pred'][posv] - yA[:, None]).mean(1),
                                   (rvA['pred'][rvA['anchors'].astype(int).searchsorted(aval[keepv])] - yA[:, None]).mean(1)],
    'B_五成员[+loop3]': None,
}
MtA = np.stack(CONFIGS['A_四成员[E1,trl512,tf,ref]'], 1)
namesA = ['E1', 'trl512', 'timesfm', 'refeat1']
print('A成员val:', {n: round(float(r2mp(MtA[:, i], mt_A)), 4) for i, n in enumerate(namesA)}, flush=True)
K = 20
best = (-9, None)
for w0 in range(K + 1):
    for w1 in range(K + 1 - w0):
        for w2 in range(K + 1 - w0 - w1):
            w3 = K - w0 - w1 - w2
            w = np.array([w0, w1, w2, w3]) / K
            sc = r2mp(MtA @ w, mt_A)
            if sc > best[0]: best = (sc, w)
wA = best[1]
print('A val最优权:', dict(zip(namesA, wA.round(3).tolist())), 'val=%.4f' % best[0], flush=True)
MtA_t = np.stack([mpE1_t, mpT512_t, (TF['pred'].astype(np.float64) - y_t[:, None]).mean(1),
                  (np.load(f'{OUT}/itrfeat_refeat1.npz', allow_pickle=True)['pred'].astype(np.float64) - y_t[:, None]).mean(1)], 1)
tA = r2mp(MtA_t @ wA, mt_t)
print(f'A系统 TEST={tA:.4f}', flush=True)

MvB = np.concatenate([MtA, loop_v[kidx][:, None]], 1)
namesB = namesA + ['loop3']
best = (-9, None)
for w0 in range(K + 1):
    for w1 in range(K + 1 - w0):
        for w2 in range(K + 1 - w0 - w1):
            for w3 in range(K + 1 - w0 - w1 - w2):
                w4 = K - w0 - w1 - w2 - w3
                w = np.array([w0, w1, w2, w3, w4]) / K
                sc = r2mp(MvB @ w, mt_A)
                if sc > best[0]: best = (sc, w)
wB = best[1]
MtB_t = np.concatenate([MtA_t, (loop_t - y_t[:, None]).mean(1)[:, None]], 1)
tB = r2mp(MtB_t @ wB, mt_t)
print(f'B系统(五成员) TEST={tB:.4f} w={dict(zip(namesB, wB.round(3).tolist()))}', flush=True)

def calibrate(mpv, min_hist):
    out = mpv.copy(); d = mpv - mt_t
    for b in sorted(set(blkA)):
        idx = np.where(blkA == b)[0]
        t = atst[idx]; dd = d[idx]
        for k, tau in enumerate(t):
            ok = t <= tau - 31
            if ok.sum() < min_hist: continue
            out[idx[k]] = mpv[idx[k]] - dd[ok].mean()
    return out

for tag, m in (('A+校准', MtA_t @ wA), ('B+校准', MtB_t @ wB)):
    tc = r2mp(calibrate(m, 20), mt_t)
    print(f'★{tag}: TEST={tc:.4f} (对照E8+校准=0.7659)', flush=True)
json.dump({'A_test': tA, 'B_test': tB}, open('/tmp/v106_audit2/e10b_终测.json', 'w'))
print('DONE', time.time() - t0, flush=True)
