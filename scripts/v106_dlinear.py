# DLinear 基线 (Zeng et al. AAAI'23) — V106 P0-1, 审稿人第一问"纯线性序列基线"
# 结构: 实例norm(窗口z统计) → 滑动平均k=25分解 trend/seasonal → 各一个 Linear(L→H) → 输出端重接窗口统计(冠军语义)
#   MODE=path: 30步路径预测, 取均值=mp | MODE=mt: 直出mp(H=1, 目标=路径均值的归一化标量)
#   NCH=multi: 9通道MOL状态token(PV,SV,dev,u,MV,devI9,devI18,FT1040,FIC1009), 每通道独立DLinear头回归PV路径, mp=9票等权平均
#   NCH=uni:   单PV通道
# 锚口径照抄 trl_moe_v1.py L27-42: train/val = base0>=119 + aok + split_i; test = timesfm 20,152 锚
# 指标: 均值Δy30 R² (raw PV 单位) = loopformer 同款 mean_dy30_R2; 窗口 LOOK=120 块内起点保护照抄 windows()
# 归一化铁律: 全局 z 用 mu/sd 字段(train统计, 自检打印); 窗口内实例 norm 仅作用于窗口, 输出端重接窗口统计
# 实例norm两种(DIV 切换, 默认 0):
#   DIV=0 减窗均值(x-mu_w, 输出端 +mu_w 重接) — 实测 PV 窗sd中位数仅0.06(z单位)/78%窗sd<0.1, 除窗std会把目标放大成重尾(|Yn|max42, MSE 2.7不收敛)
#   DIV=1 除窗std(floor=DIVFLOOR=0.1 消融用, 输出端 *floor(sd_w)+mu_w 重接)
# 环境变量: TAG SEED DEV MODE NCH SUB VSUB EPMAX PAT LR BS WD DIV DIVFLOOR OUTDIR
import os, json, time
import numpy as np
TAG = os.environ.get('TAG', 'dlinear_smoke')
SEED = int(os.environ.get('SEED', '0')); DEV = os.environ.get('DEV', 'cpu')
MODE = os.environ.get('MODE', 'path'); NCH = os.environ.get('NCH', 'multi')
SUB = int(os.environ.get('SUB', '0')); VSUB = int(os.environ.get('VSUB', '0'))
EPMAX = int(os.environ.get('EPMAX', '30')); PAT = int(os.environ.get('PAT', '4'))
LR = float(os.environ.get('LR', '1e-3')); BS = int(os.environ.get('BS', '512'))
WD = float(os.environ.get('WD', '1e-4'))
DIV = int(os.environ.get('DIV', '0')); DIVFLOOR = float(os.environ.get('DIVFLOOR', '0.1'))
K = 25; LOOK = 120; HOR = 30
ND = '/Users/c/Desktop/v106 new'
OUT = os.environ.get('OUTDIR', f'{ND}/v1切分/时序大模型_test_v1')
if SUB or VSUB: OUT = '/tmp'   # 冒烟(SUB/VSUB>0)产物一律落 /tmp, 不污染正式 OUT
t0 = time.time()
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)

f = np.load('/tmp/v106_run3_data.npz', allow_pickle=True)
cols = [str(c) for c in f['cols']]
TGT = '2203_LIC_1019B.PV'
pv = f[TGT].astype(np.float64)
si = f['split_i']; aok = f['aok']; run = f['run']; N = len(pv)
st = {c: {'mean': float(m), 'std': float(s)} for c, m, s in zip(cols, f['mu'], f['sd'])}
trm = (si == 0)
# 自检: mu/sd 字段 == train-only 统计 (归一化铁律无泄漏)
_dm = max(abs(st[c]['mean'] - f[c].astype(np.float64)[trm].mean()) for c in (TGT, '2203_LIC_1019B.MV', '2203_FT_1040.PV'))
_ds = max(abs(st[c]['std'] - f[c].astype(np.float64)[trm].std()) for c in (TGT, '2203_LIC_1019B.MV', '2203_FT_1040.PV'))
print(f'自检: mu/sd字段 vs train统计  maxΔmean={_dm:.2e} maxΔstd={_ds:.2e} (≈0=train-only无泄漏)', flush=True)

# 9通道 MOL 状态序列 (同 trl_moe_v1.py sarr; u 优先 ENG_U 字段, 缺则物理式)
devv = f['2203_LIC_1019B.DEV'].astype(np.float64)
mvv = f['2203_LIC_1019B.MV'].astype(np.float64)
Dd = 2.3; _h = np.clip(pv, 0.5, 100) / 100 * Dd; _c = 2 * np.sqrt(np.clip(_h * (Dd - _h), 1e-6, None))
dp = np.diff(pv, prepend=pv[0]); uphys = dp * np.concatenate([[_c[0]], _c[:-1]])
if 'ENG_U' in f.files:
    uu = f['ENG_U'].astype(np.float64)
    _rz = float(abs(np.corrcoef(uu[trm], uphys[trm])[0, 1]))
    print(f'自检: ENG_U vs 物理u train相关性 |r|={_rz:.4f}', flush=True)
else:
    uu = uphys

def rollg(a, k):
    c = np.cumsum(np.concatenate([[0.0], a])); ii = np.arange(len(a)); o = np.empty(len(a))
    fu = ii >= k - 1; o[fu] = (c[ii[fu] + 1] - c[ii[fu] + 1 - k]) / k
    o[~fu] = c[ii[~fu] + 1] / (ii[~fu] + 1) / k
    return o

names = ['PV', 'SV', 'dev', 'u', 'MV', 'devI9', 'devI18', 'FT1040', 'FIC1009']
sarr = [pv, f['2203_LIC_1019B.SV'].astype(np.float64), devv, uu, mvv, rollg(devv, 9), rollg(devv, 18),
        f['2203_FT_1040.PV'].astype(np.float64), f['2203_FIC_1009.PV'].astype(np.float64)]
assert all(np.isfinite(a).all() for a in sarr), '输入通道含NaN'
# 全局 z: 原始列用 mu/sd 字段(train统计); 派生列(devI9/devI18)用 train-only 统计
mu9 = []; sd9 = []
for nm, a in zip(names, sarr):
    if nm in st:
        mu9.append(st[nm]['mean']); sd9.append(st[nm]['std'])
    else:
        mu9.append(float(a[trm].mean())); sd9.append(float(a[trm].std() + 1e-12))
Z = np.stack([(a - m) / (s + 1e-12) for a, m, s in zip(sarr, mu9, sd9)], 1).astype(np.float32)
C = 9 if NCH == 'multi' else 1
if C == 1: Z = Z[:, 0:1]

# 锚: train/val 照抄 trl_moe_v1.py L38-42; test = timesfm 20,152 锚
TF = np.load(f'{ND}/v1切分/时序大模型_test_v1/timesfm3_run2_all.npz', allow_pickle=True)
atst = TF['anchors'].astype(int)
sp = np.full(N, -1); sp[aok] = si[aok]
base0 = np.where(aok)[0]; base0 = base0[base0 >= 119]
aval = base0[sp[base0] == 1]; atrn = base0[sp[base0] == 0]
if SUB: atrn = atrn[::SUB]
if VSUB: aval = aval[::VSUB]
assert int(atrn.max()) + HOR <= N - 1 and int(atst.max()) + HOR <= N - 1 and int(aval.max()) + HOR <= N - 1
print(f'锚 train{len(atrn)} val{len(aval)} test{len(atst)} (20,152口径)  C={C} MODE={MODE}', flush=True)

starts = {k: int(np.where(run == k)[0][0]) for k in sorted(set(run.tolist()))}

def windows(alist):   # 块内起点保护照抄 trl_moe_v1.py windows()
    idx = np.arange(LOOK)[None, :] + np.asarray(alist, dtype=np.int64)[:, None] - (LOOK - 1)
    bs = np.array([starts[run[i]] for i in alist], dtype=np.int64)[:, None]
    ok = idx >= bs
    Xw = Z[np.clip(idx, 0, None)].astype(np.float32); Xw[~ok] = 0.0
    return Xw

def tgt(alist):       # 均值Δy30 (raw PV 单位), 照抄 trl_moe_v1.py tgt()
    ia = np.asarray(alist)[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[np.asarray(alist)][:, None]).mean(1)

def prep(alist):
    Xw = windows(alist)
    muw = Xw.mean(1); sdw = Xw.std(1)                            # (B,C) 窗口z统计
    sdf = np.maximum(sdw, DIVFLOOR) if DIV else np.ones_like(sdw)  # DIV=0: 纯减均值(不除std)
    x_n = ((Xw - muw[:, None, :]) / sdf[:, None, :]).astype(np.float32)
    az_pv = Z[np.asarray(alist, dtype=np.int64), 0].astype(np.float32)     # PV锚z (B,)
    ia = np.asarray(alist, dtype=np.int64)[:, None] + np.arange(1, HOR + 1)[None, :]
    Zpv = Z[ia, 0]                                               # PV未来路径 z (B,H)
    # 目标语义(统一给所有通道头): PV锚相对路径 (Zpv - az_pv), 各通道头用自己的实例norm单位
    # 回归同一个 PV 锚相对目标 → mp = 各头均值等权平均(9票集成)
    # 否决方案1(各头回归各自通道未来): z漂移尺度不可比(MV±30z vs PV 0.09z), val R²=-2.4
    # 否决方案2(目标=Zpv-窗均c): 辅通道窗均c不可由x_n恢复(均值移除后无水平信息), train_mse卡在RMS(muw_c)~1
    Yn = ((Zpv - az_pv[:, None])[:, :, None] / sdf[:, None, :]).astype(np.float32)  # (B,H,C)
    if MODE != 'path': Yn = Yn.mean(1)                           # mt直出: PV锚相对mp的归一化标量 (B,C)
    return x_n, muw.astype(np.float32), sdf.astype(np.float32), Yn.astype(np.float32), az_pv

Xw_tr, muw_t, sdf_t, yt_, az_tr = prep(atrn)
Xw_va, muw_v, sdf_v, _, az_va = prep(aval)
Xw_te, muw_s, sdf_s, _, az_te = prep(atst)
mt_r, mt_v, mt_t = tgt(atrn).astype(np.float32), tgt(aval).astype(np.float32), tgt(atst).astype(np.float32)
print(f'窗口 train{Xw_tr.shape} val{Xw_va.shape} test{Xw_te.shape} 建好 {time.time()-t0:.0f}s', flush=True)
print(f'实例norm: {"减窗均值÷max(窗std,"+str(DIVFLOOR)+")" if DIV else "减窗均值(不除std)"}  目标RMS={float(np.sqrt((yt_.astype(np.float64)**2).mean())):.4f}(归一化单位)', flush=True)

class MovingAvg(nn.Module):
    def __init__(self, k):
        super().__init__(); self.k = k; self.p = (k - 1) // 2
    def forward(self, x):                                        # (B,L,C)
        xf = nn.functional.pad(x.permute(0, 2, 1), (self.p, self.p), mode='replicate')
        return nn.functional.avg_pool1d(xf, self.k, stride=1).permute(0, 2, 1)

class DLinear(nn.Module):                                        # Zeng AAAI'23
    def __init__(self, L, H, c, k=K):
        super().__init__()
        self.ma = MovingAvg(k)
        self.linear_trend = nn.Linear(L, H); self.linear_seasonal = nn.Linear(L, H)
    def forward(self, x):                                        # x (B,L,C) 已实例norm
        t = self.ma(x); s = x - t
        o = self.linear_trend(t.permute(0, 2, 1)) + self.linear_seasonal(s.permute(0, 2, 1))
        return o.permute(0, 2, 1)                                # (B,H,C)

def r2(p, t):
    return 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()

H_OUT = HOR if MODE == 'path' else 1
model = DLinear(LOOK, H_OUT, C).to(DEV)
xt = torch.tensor(Xw_tr).to(DEV); yt = torch.tensor(yt_).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

def mp_of(o, sdf):
    # 归一化输出×sdf → 锚相对z路径 → H/C均值(9通道等权) → raw PV单位mp
    return (o * sdf[:, None, :]).mean(1).mean(1) * sd9[0]

def predict(Xw, sdf):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xw), 2048):
            outs.append(model(torch.tensor(Xw[i:i + 2048]).to(DEV)).cpu())
    return torch.cat(outs)

best = (-9.0, None, -1); bad = 0; hist = []
ntr = len(atrn); nva = len(aval)
for ep in range(1, EPMAX + 1):
    te = time.time(); model.train(); perm = torch.randperm(ntr); tot = 0.0; nb = 0
    for i in range(0, ntr, BS):
        j = perm[i:i + BS]
        o = model(xt[j])
        o_fit = o[:, 0, :] if MODE != 'path' else o   # mt直出: (B,1,C)→(B,C), 防(B,B)广播
        loss = ((o_fit - yt[j]) ** 2).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += float(loss.detach()) * len(j); nb += 1
    model.eval()
    ov = predict(Xw_va, sdf_v)
    finite = bool(torch.isfinite(ov).all())
    mpv = mp_of(ov, torch.tensor(sdf_v))
    v = float(r2(mpv, torch.tensor(mt_v))) if finite else float('nan')
    star = ''
    if finite and v > best[0]:
        best = (v, {k_: t_.detach().clone() for k_, t_ in model.state_dict().items()}, ep); bad = 0; star = ' ★'
    else:
        bad += 1
    hist.append({'ep': ep, 'train_mse': round(tot / ntr, 5), 'val_mean_dy30_R2': round(v, 4)})
    print(f'ep{ep} train_mse={tot/ntr:.5f} val_meanΔy30_R2={v:.4f}{star} ({time.time()-te:.0f}s)', flush=True)
    if not finite:
        print('!! val出现NaN, 停止诊断', flush=True); break
    if bad >= PAT: print('早停', flush=True); break

if best[1] is None:
    print('!! 从无有效val, 用末轮权重', flush=True)
    best = (float('nan'), {k_: t_.detach().clone() for k_, t_ in model.state_dict().items()}, -1)
model.load_state_dict(best[1])
# train-fit 自检(防广播/欠拟合类bug复发): train子集上的mp R²(与val同口径)
with torch.no_grad():
    ofit = model(torch.tensor(Xw_tr[:4096]).to(DEV)).cpu()
mfit = mp_of(ofit, torch.tensor(sdf_t[:4096]))
tr_r2 = float(r2(mfit, torch.tensor(mt_r[:4096])))
print(f'自检: train子集 mp R²={tr_r2:.4f} (应>0.2, 与val同量级=无欠拟合/广播bug)', flush=True)
ot = predict(Xw_te, sdf_s)
mpt = mp_of(ot, torch.tensor(sdf_s))
r2mean = float(r2(mpt, torch.tensor(mt_t)))
res = {'model': f'DLinear(k={K}, {C}通道, MODE={MODE}, 实例norm={("除std floor"+str(DIVFLOOR)) if DIV else "减均值"}, L{LOOK})',
       'note': 'P0-1 纯线性序列基线 (Zeng AAAI23), 同20,152锚',
       'target': 'PV锚相对z路径(Zpv-az_pv), 每通道独立头回归同一目标, mp=mean(H,C)×sd_pv' + ('(9通道mp等权平均)' if C > 1 else '') + '; 输入=窗口减均值实例norm, 全局z用mu/sd(train统计)',
       'seed': SEED, 'n': len(atst),
       'mean_dy30_R2': r2mean,
       'dy30_MAE': float(np.abs(mpt.numpy() - mt_t).mean()),
       'dy30_RMSE': float(np.sqrt(((mpt.numpy() - mt_t) ** 2).mean())),
       'best_val_mean_dy30_R2': best[0], 'best_ep': best[2],
       'train_min': round(time.time() - t0, 1)}
if MODE == 'path':
    yte = pv[atst]
    plv = (ot[:, :, 0].numpy() * sdf_s[:, :1] + az_te[:, None]) * sd9[0] + mu9[0]   # PV头: 锚相对z路径重接锚点→raw level (B,H)
    pdl = plv - yte[:, None]; tdl = np.stack([pv[i + 1:i + 1 + HOR] for i in atst]) - yte[:, None]
    res['delta_R2_h30'] = float(1 - ((pdl[:, 29] - tdl[:, 29]) ** 2).sum() / ((tdl[:, 29] - tdl[:, 29].mean()) ** 2).sum())
print(f"★{TAG} best_val={best[0]:.4f}@ep{best[2]} TEST mean_dy30_R2={r2mean:.4f} ({time.time()-t0:.0f}s)", flush=True)
os.makedirs(OUT, exist_ok=True)
torch.save(best[1], f'{OUT}/dlinear_{TAG}.pt')
np.savez_compressed(f'{OUT}/dlinear_{TAG}.npz', pred=plv if MODE == 'path' else mpt.numpy(),
                    anchors=atst, block=run[atst].astype(np.int32), mp=mpt.numpy())
json.dump(res, open(f'{OUT}/dlinear_{TAG}_结果.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False), flush=True)
print('saved', flush=True)
