# TRL-MoE v2 = v1(教师残差+尺度对齐MoE+深监督Loop+机理先验attention偏置) + 三个新开关
# 线性=输入(教师标量作输入特征+加性基), transformer=主体, 残差零初始化=地板保证
# v2 新开关(默认全关, 关时与 v1 逐位一致):
#   FEATTOK=1 特征token复活: NTOK=10(9 MOL token+1 特征token), prior 垫 10x10, 专家读出仍只取前9
#   ZLOSS=1   路由 z-loss(ST-MoE c_z=1e-3): loss += 1e-3*logsumexp(门控logits,1)^2.mean()
#   LFB=1     Loss-Free bias 均衡(DeepSeek 2408.15664): 门控加 lbias, 每步后按硬路由占比 sign 推进; 强制 COEF_BAL=0
# 环境变量: TAG SEED DEV D SUB VSUB EPMAX PAT LR  (默认 cpu d256 全量 ep30)
import os, json, time
import numpy as np
TAG = os.environ.get('TAG', 'trl_v1')
SEED = int(os.environ.get('SEED', 0))
DEV = os.environ.get('DEV', 'cpu')
if DEV == 'mps' and float(os.environ.get('DO', 0.1)) > 0:
    raise SystemExit('GUARD: MPS+float attn_mask+dropout>0 = NotImplementedError; 请显式 DO=0')
D = int(os.environ.get('D', 256))
SUB = int(os.environ.get('SUB', 0))
VSUB = int(os.environ.get('VSUB', 0))
EPMAX = int(os.environ.get('EPMAX', 30))
PAT = int(os.environ.get('PAT', 6))
LR = float(os.environ.get('LR', 3e-4))
DO = float(os.environ.get('DO', 0.1))
# 消融/扫描开关(必须在模型构造前定义: __init__/forward/freeze 都要读)
LAM = [float(x) for x in os.environ.get('LAM', '1,1,1').split(',')]
COEF_BAL = float(os.environ.get('COEF_BAL', '0.001'))
ABL = {k: os.environ.get(k, '') == '1' for k in ('PRIOROFF', 'MOEOFF', 'LOOP1', 'DEEPSUP0', 'TEACHER0', 'PRIORLEARN')}
V2 = {k: os.environ.get(k, '') == '1' for k in ('FEATTOK', 'ZLOSS', 'LFB')}
FEATTOK, ZLOSS, LFB = V2['FEATTOK'], V2['ZLOSS'], V2['LFB']
COEF_BAL_REQ = COEF_BAL
if LFB and COEF_BAL != 0.0:
    COEF_BAL = 0.0   # v2: LFB 与负载均衡 loss 互斥 — LFB 自带均衡, json 里记 COEF_BAL_REQ
NPASS = 1 if ABL['LOOP1'] else 3
if NPASS > 1 and len(LAM) != NPASS:
    raise SystemExit(f'!! LAM 需 {NPASS} 个逗号分隔权重, 收到 {LAM}')
LOOK = 120; HOR = 30
t0 = time.time()
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
print(f"[v2] FEATTOK={int(FEATTOK)} ZLOSS={int(ZLOSS)} LFB={int(LFB)} NTOK={9 + 1 if FEATTOK else 9} "
      f"COEF_BAL={COEF_BAL}(req {COEF_BAL_REQ})", flush=True)
# torch2.15 CPU fused MHA fastpath(仅 eval+no_grad 触发; MPS 不在设备白名单)对 float attn_mask
# 会失真(稠密 mask 全 NaN, 稀疏 mask 预测偏差>先验效应本身): 全程禁用, 让 eval 与 train 同一条参考数学路径。
# train 模式本就不走 fastpath(activation.py: training is enabled), 故训练数字与 RNG 流不受影响。
if hasattr(torch.backends, 'mha') and hasattr(torch.backends.mha, 'set_fastpath_enabled'):
    torch.backends.mha.set_fastpath_enabled(False)

f = np.load('/tmp/v106_run3_data.npz')
cols = [str(c) for c in f['cols']]
pv = f[cols[0]].astype(np.float64)
mv = f['2203_LIC_1019B.MV'].astype(np.float64)
hica = f['2203_HIC_1019A.MV'].astype(np.float64)
dev = f['2203_LIC_1019B.DEV'].astype(np.float64)
si = f['split_i']; aok = f['aok']; run = f['run']; N = len(pv)
OUT = '/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
TF = np.load(f'{OUT}/timesfm3_run2_all.npz', allow_pickle=True)
atst = TF['anchors'].astype(int)
sp = np.full(N, -1); sp[aok] = si[aok]
base0 = np.where(aok)[0]; base0 = base0[base0 >= 119]
aval = base0[sp[base0] == 1]; atrn = base0[sp[base0] == 0]
if SUB: atrn = atrn[::max(1, len(atrn) // SUB)]
if VSUB: aval = aval[::max(1, len(aval) // VSUB)]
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
    from scipy.signal import lfilter
    return lfilter([a_], [1, -(1 - a_)], a)

def rich10(v):
    return [v, shift(v,5), shift(v,15), shift(v,30), shift(v,60),
            roll(v,15), roll(v,30), roll(v,60), (v - shift(v,15)) / 15, (v - shift(v,30)) / 30]

Xmat = np.stack([f[c].astype(np.float64) for c in cols], 1)
F0 = np.stack([ff for j in range(len(cols)) for ff in rich10(Xmat[:, j])], 1)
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
mt_r, mt_v, mt_t = tgt(atrn), tgt(aval), tgt(atst)
from sklearn.linear_model import Ridge
ridge = Ridge(alpha=1).fit(Xf[:ntr].astype(np.float64), mt_r)
tvT = 1 - ((ridge.predict(Xf[ntr:ntr + nva]) - mt_v) ** 2).sum() / ((mt_v - mt_v.mean()) ** 2).sum()
ttT = 1 - ((ridge.predict(Xf[ntr + nva:]) - mt_t) ** 2).sum() / ((mt_t - mt_t.mean()) ** 2).sum()
print(f'教师(岭warm-start): val={tvT:.4f} test={ttT:.4f}  ←地板参考', flush=True)

# MOL 9通道窗口
st = {c: {'mean': float(m), 'std': float(s)} for c, m, s in zip(cols, f['mu'], f['sd'])}
devv = dev; uu = u
def rollg(a, k):
    return roll(a, k)
sarr = [pv, f['2203_LIC_1019B.SV'].astype(np.float64), devv, uu, mv,
        rollg(devv, 9), rollg(devv, 18), f['2203_FT_1040.PV'].astype(np.float64), f['2203_FIC_1009.PV'].astype(np.float64)]
trm = (si == 0)
sm = np.array([a[trm].mean() for a in sarr]); ss = np.array([a[trm].std() for a in sarr])
Z = np.stack([(a - m) / (s + 1e-12) for a, m, s in zip(sarr, sm, ss)], 1).astype(np.float32)
starts = {k: int(np.where(run == k)[0][0]) for k in sorted(set(run.tolist()))}

def windows(alist):
    idx = np.arange(LOOK)[None, :] + np.asarray(alist, dtype=np.int64)[:, None] - (LOOK - 1)
    bs = np.array([starts[run[i]] for i in alist], dtype=np.int64)[:, None]
    ok = idx >= bs
    Xw = Z[np.clip(idx, 0, None)]; Xw[~ok] = 0.0
    return Xw.astype(np.float32), ok

Xw_tr, _ = windows(atrn); Xw_va, _ = windows(aval); Xw_te, _ = windows(atst)
print(f'窗口 train{Xw_tr.shape} val{Xw_va.shape} test{Xw_te.shape} 建好 {time.time()-t0:.0f}s', flush=True)

C = 9
NTOK = C + 1 if FEATTOK else C   # v2: FEATTOK=1 复活特征token(9 MOL token + 1 特征token); 关时=v1.2 的 9
class TRLMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(LOOK, D)
        self.fembed = nn.Linear(487, D)
        self.ln = nn.LayerNorm(D); self.lnf = nn.LayerNorm(D)
        layer = nn.TransformerEncoderLayer(D, 8, dim_feedforward=2 * D, dropout=DO,
                                           batch_first=True, activation='gelu', norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        # 机理先验attention偏置(ALiBi/相对偏置族): 行=query token,列=key token
        P = torch.zeros(C, C)
        pv_, sv_, dv_, u_, mv_, i9_, i18_, ft_, fic_ = range(9)
        P[u_, pv_] = 2.0; P[mv_, u_] = 1.5; P[dv_, pv_] = 1.0; P[dv_, sv_] = 1.0
        P[i9_, dv_] = 1.0; P[i18_, dv_] = 1.0; P[ft_, u_] = 1.0; P[fic_, u_] = 1.0
        if FEATTOK:   # v2: prior 垫成 10x10 — 特征token的行列偏置=0(全连通, 不带机理假设)
            P10 = torch.zeros(NTOK, NTOK); P10[:C, :C] = P; P = P10
        self.prior = nn.Parameter(P)
        if ABL['PRIOROFF']: self.prior.data.zero_()
        # 教师分支(warm start岭回归 — "线性只作输入/基", 不是模型本体)
        self.teacher = nn.Linear(487, 1)
        with torch.no_grad():
            self.teacher.weight.copy_(torch.tensor(ridge.coef_, dtype=torch.float32))
            self.teacher.bias.copy_(torch.tensor([float(ridge.intercept_)]))
        # 三专家(残差, 零初始化→起步全等→塌缩触发条件消除)
        self.e_int = nn.Linear(D, HOR); self.e_lvl = nn.Linear(D, HOR); self.e_ramp = nn.Linear(D, HOR)
        for e in (self.e_int, self.e_lvl, self.e_ramp):
            nn.init.zeros_(e.weight); nn.init.zeros_(e.bias)
        self.gate = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
        w = torch.arange(1, HOR + 1, dtype=torch.float32)
        self.register_buffer('wcum', torch.cumsum((HOR + 1 - w), dim=0) / (HOR * (HOR + 1) / 2))
        # LayerScale式循环残差门(CaiT同款): α零初始化→第2/3圈从恒等起步,只学有益修正
        self.alpha = nn.Parameter(torch.zeros(D))
        # v2 LFB: Loss-Free bias 均衡(DeepSeek 2408.15664) — 门控 logits 加可学习偏置,
        # 数值均衡由"每步后按硬路由占比 sign 推进"维持, 故与 COEF_BAL 互斥
        if LFB:
            self.lbias = nn.Parameter(torch.zeros(3))
    def forward(self, x, ft, base):
        B = x.shape[0]
        anchor_z = x[:, -1, 0]
        mu_ = x.mean(1); sd_ = x.std(1, unbiased=False)
        xw = (x - mu_[:, None, :]) / (sd_[:, None, :] + 1e-5)
        t = self.ln(self.embed(xw.permute(0, 2, 1)))
        if FEATTOK:   # v2: 特征token复活(fembed v1 已定义且 state_dict 键在, v1.2 起 forward 未用)
            t = torch.cat([t, self.lnf(self.fembed(ft)).unsqueeze(1)], 1)
        g_in = torch.stack([xw[:, :, 2].abs().mean(1), xw[:, :, 4].mean(1), xw[:, :, 5].mean(1),
                            xw[:, :, 6].mean(1), xw[:, :, 3].mean(1), xw[:, :, 1].mean(1), base / 10.0], 1)
        gl = self.gate(g_in)                 # v2: logits 在 softmax 前暴露(self._gate_logits, 供 z-loss)
        self._gate_logits = gl
        g = torch.softmax(gl + self.lbias, dim=1) if LFB else torch.softmax(gl, dim=1)
        preds = []; gates = []
        tt = self.enc(t, mask=self.prior)
        for k in range(NPASS):
            if k > 0:
                tt = tt + self.alpha * self.enc(tt, mask=self.prior)
            p1 = self.e_int(tt[:, :C])[:, 3, :]
            path1 = torch.cumsum(p1, dim=1) * sd_[:, 0:1]                          # 纯残差增量×σ(无锚加法)
            p2 = self.e_lvl(tt[:, :C]).permute(0, 2, 1)[:, :, 0]
            path2 = p2 * sd_[:, 0:1]
            s3 = self.e_ramp(tt[:, :C]).mean(dim=1)[:, 0]
            path3 = s3[:, None] * self.wcum[None, :] * sd_[:, 0:1]
            d1, d2, d3 = path1.mean(1), path2.mean(1), path3.mean(1)
            if ABL['MOEOFF']:
                delta = d2
            else:
                delta = g[:, 0] * d1 + g[:, 1] * d2 + g[:, 2] * d3                # 标量索引,防(B,1)×(B)广播
            preds.append((base * 0 if ABL['TEACHER0'] else base) + delta)
            gates.append(g)
        fm = torch.stack(gates).mean(0)
        return torch.stack(preds, 1), fm

def r2(p, mt_):
    return 1 - ((p - mt_) ** 2).sum() / ((mt_ - mt_.mean()) ** 2).sum()

model = TRLMoE().to(DEV)
xt = torch.tensor(Xw_tr).to(DEV); ft_t = torch.tensor(Xf[:ntr]).to(DEV); b_t = torch.tensor(ridge.predict(Xf[:ntr]).astype(np.float32)).to(DEV)
xv = torch.tensor(Xw_va).to(DEV); fv_t = torch.tensor(Xf[ntr:ntr + nva]).to(DEV); b_v = torch.tensor(ridge.predict(Xf[ntr:ntr + nva]).astype(np.float32)).to(DEV)
yt = torch.tensor(mt_r.astype(np.float32)).to(DEV); yv = torch.tensor(mt_v.astype(np.float32)).to(DEV)
# 初始化自检: 地板保证
with torch.no_grad():
    init_finite = True
    for i in range(0, nva, 2048):
        p_, _ = model(xv[i:i + 2048], fv_t[i:i + 2048], b_v[i:i + 2048])
        if not bool(torch.isfinite(p_).all()):
            init_finite = False
            badrows = (~torch.isfinite(p_)).any(1).nonzero()[:, 0]
            for r_ in badrows[:3]:
                j = i + int(r_)
                print(f'!! 初始前向NaN: 块{i//2048} 行{int(r_)} 锚{aval[j]} block={run[aval[j]]} base={float(b_v[j]):.3f} '
                      f'win[min={float(xv[j].min()):.2f} max={float(xv[j].max()):.2f} sd={float(xv[j].std()):.3f}] '
                      f'ft[max|·|]={float(fv_t[j].abs().max()):.1f}', flush=True)
    p0, g0 = model(xv[:512], fv_t[:512], b_v[:512])
    dev_floor = float((p0[:, -1] - b_v[:512]).abs().max())
    floor_note = 'TEACHER0=1 地板已关(非0属正常)' if ABL['TEACHER0'] else '应=0'
    print(f'自检: 初始max|pred−教师|={dev_floor:.2e}({floor_note}) | 全量val初始有限={init_finite} | 门控熵={float(-(g0 * (g0 + 1e-9).log()).sum(1).mean()) / np.log(3):.3f}ln3', flush=True)

# 设计决定: teacher(固定基)与prior(机理先验掩码)冻结; 专家头wd=1e-2(残差容量要挣出来)
freeze_groups = [model.teacher.parameters()] + ([] if ABL['PRIORLEARN'] else [[model.prior]])
for p_ in freeze_groups:
    for pp in p_:
        pp.requires_grad_(False)
expert_params = list(model.e_int.parameters()) + list(model.e_lvl.parameters()) + list(model.e_ramp.parameters())
other_params = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in expert_params)]
opt = torch.optim.AdamW([
    {'params': other_params, 'weight_decay': 1e-4},
    {'params': expert_params, 'weight_decay': 1e-2},
], lr=LR)
best = (-9, None, -1); bad = 0
bs = 512
n = len(atrn)
hist = []
for ep in range(1, EPMAX + 1):
    model.train()
    perm = torch.randperm(n)
    tot = 0.0; tot_fit = 0.0; tot_bal = 0.0
    for i in range(0, n, bs):
        j = perm[i:i + bs]
        pred, g = model(xt[j], ft_t[j], b_t[j])
        losses = [((pred[:, k] - yt[j]) ** 2).mean() for k in range(pred.shape[1])]
        f_hard = torch.nn.functional.one_hot(g.argmax(1), 3).float().mean(0)
        l_bal = 3 * float((f_hard * g.mean(0)).sum())
        fit_loss = losses[-1] if (ABL['DEEPSUP0'] or NPASS == 1) else sum(l * m for l, m in zip(LAM, losses))
        loss = fit_loss + COEF_BAL * l_bal
        if ZLOSS:   # v2: ST-MoE router z-loss (c_z=1e-3) — 抑制门控 logits 无界放大
            loss = loss + 1e-3 * torch.logsumexp(model._gate_logits, dim=1).square().mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if LFB:     # v2: 每个 optimization step 后按本 batch 硬路由占比推 bias(无梯度, 纯均衡信号)
            with torch.no_grad():
                frac_lfb = torch.nn.functional.one_hot(g.argmax(1), 3).float().mean(0)
                model.lbias.data += 1e-3 * torch.sign(frac_lfb - 1.0 / 3.0)
        tot += float(loss); tot_fit += float(fit_loss); tot_bal += l_bal
        nb = i // bs + 1
    model.eval()
    with torch.no_grad():
        pvs = []; gs = []
        for i in range(0, nva, 2048):
            p_, g_ = model(xv[i:i + 2048], fv_t[i:i + 2048], b_v[i:i + 2048])
            pvs.append(p_); gs.append(g_)
        pv_all = torch.cat(pvs); g_all = torch.cat(gs)
        finite = bool(torch.isfinite(pv_all).all())
        npass = pv_all.shape[1]
        r2s = [float(r2(pv_all[:, k], yv)) for k in range(npass)] if finite else [float('nan')] * npass
        ent = float(-(g_all * (g_all + 1e-9).log()).sum(1).mean()) / np.log(3)
        gmp = [round(float(v), 3) for v in g_all.mean(0)]
        wn = {n_: round(float(p_.norm()), 3) for n_, p_ in (('e_int', model.e_int.weight), ('e_lvl', model.e_lvl.weight), ('e_ramp', model.e_ramp.weight), ('alpha', model.alpha))}
    star = ''
    if finite and r2s[-1] > best[0]:
        best = (r2s[-1], {k: v.detach().clone() for k, v in model.state_dict().items()}, ep); bad = 0; star = ' ★'
    else:
        bad += 1
    hist.append({'ep': ep, 'val': r2s[-1], 'passes': [round(x, 4) for x in r2s], 'ent': round(ent, 3),
                 'fit': round(tot_fit / (i + 1), 5), 'bal': round(tot_bal / (i + 1), 3)})
    print(f'ep{ep} fit={tot_fit/nb:.4f} bal={tot_bal/nb:.2f} 逐圈val={[round(x,4) for x in r2s]} 熵={ent:.2f}ln3 gate={gmp} |pred|max={float(pv_all.abs().max()):.2f} w={wn}{star} ({time.time()-t0:.0f}s)', flush=True)
    if not finite:
        print('!! val出现NaN, 停止并诊断', flush=True)
        break
    if bad >= PAT: break

if best[1] is None:
    print('!! 从无有效val, 用末轮权重', flush=True)
    best = (-9, {k: v.detach().clone() for k, v in model.state_dict().items()}, -1)
model.load_state_dict(best[1])
with torch.no_grad():
    pvs = []
    for i in range(0, len(atst), 2048):
        xte = torch.tensor(Xw_te[i:i + 2048]).to(DEV); fte = torch.tensor(Xf[ntr + nva + i:ntr + nva + i + 2048]).to(DEV)
        bte = torch.tensor(ridge.predict(Xf[ntr + nva:ntr + nva + len(atst)][i:i + 2048]).astype(np.float32)).to(DEV)
        p_, _ = model(xte, fte, bte)
        pvs.append(p_)
    pt = torch.cat(pvs).cpu()
res = {'tag': TAG, 'seed': SEED, 'teacher_val': tvT, 'teacher_test': ttT,
       'best_val': best[0], 'best_ep': best[2],
       'val_passes': hist[-1]['passes'] if hist else None,
       'test_final': float(r2(pt[:, -1], torch.tensor(mt_t.astype(np.float32)))),
       'test_passes': [float(r2(pt[:, k], torch.tensor(mt_t.astype(np.float32)))) for k in range(pt.shape[1])],
       'hist': hist, 'LAM': LAM, 'COEF_BAL': COEF_BAL, 'abl': {k: int(v) for k, v in ABL.items()},
       'v2': {'FEATTOK': int(FEATTOK), 'ZLOSS': int(ZLOSS), 'LFB': int(LFB), 'NTOK': NTOK,
              'COEF_BAL': COEF_BAL, 'COEF_BAL_REQ': COEF_BAL_REQ}}
print(f"★{TAG} best_val={best[0]:.4f}@ep{best[2]} 逐圈test={[round(x,4) for x in res['test_passes']]} TEST={res['test_final']:.4f} ({time.time()-t0:.0f}s)", flush=True)
os.makedirs('/tmp/v106_audit2/trl_runs', exist_ok=True)
torch.save(best[1], f'/tmp/v106_audit2/trl_runs/{TAG}.pt')
np.save(f'/tmp/v106_audit2/trl_runs/{TAG}_pred.npy', pt[:, -1].numpy())
json.dump(res, open(f'/tmp/v106_audit2/trl_runs/{TAG}_结果.json', 'w'))
print('saved', flush=True)
