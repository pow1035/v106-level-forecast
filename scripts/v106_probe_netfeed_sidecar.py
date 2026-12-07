# v106_probe_netfeed_sidecar.py (12/07): 净进料物理臂7列侧车builder(判据: 预注册_净进料物理臂_1207.md)
# NI = dFT15 + b*dMV15, (a,b)=train锚OLS dPV15~[dFT15,dMV15]
# 7列=[NI,dFT15,dMV15,b*dMV15,NI斜5,NI斜15,FT_1037现值]; 块头历史<31min零填(与正典跨块零填同语义)
import numpy as np, json, time
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']
FT='2203_FT_1037.PV'; MV='2203_LIC_1019B.MV'; TGT='2203_LIC_1019B.PV'
for c in (FT,MV,TGT): assert c in cols, c
pv=f[TGT].astype(np.float64); ft=f[FT].astype(np.float64); mv=f[MV].astype(np.float64)
N=len(pv)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
blkstart=np.zeros(N,dtype=np.int64)
for k,s in starts.items():
    idx=np.where(run==k)[0]
    blkstart[idx]=s
hist=blkstart  # 与上不同: 用在锚处
def chg(x,w):
    out=np.zeros(N); out[w:]=x[w:]-x[:-w]; return out
dFT15=chg(ft,15); dMV15=chg(mv,15); dPV15=chg(pv,15)
# ---- k/b 回归: 仅train锚且块内历史>=15 ----
tr=np.where(aok&(split==0))[0]
ok=hist[tr]<=tr-15   # tr-15>=blkstart
trs=tr[ok]
X=np.stack([dFT15[trs],dMV15[trs]],1)
y=dPV15[trs]
A,b=np.linalg.lstsq(X,y,rcond=None)[0]
print(f'OLS: a(dFT15)={A:.5f}  b(dMV15)={b:.5f}  n={len(trs)}(train锚{len(tr)}剔浅头{len(tr)-len(trs)})  {time.time()-t0:.0f}s',flush=True)
pred_pv=A*dFT15[trs]+b*dMV15[trs]
r2_reg=float(1-((pred_pv-y)**2).sum()/((y-y.mean())**2).sum())
print(f'OLS拟合train dPV15 R2={r2_reg:.4f} (b应为负: 出料阀开大液位降)',flush=True)
# ---- 全时轴7列 ----
NI=dFT15+b*dMV15
def slope(series,w):
    out=np.zeros(N); out[w:]=series[w:]-series[:-w]; return out/w
NI5=slope(NI,5); NI15=slope(NI,15)
S=np.stack([NI,dFT15,dMV15,b*dMV15,NI5,NI15,ft],1).astype(np.float32)
guard=hist>np.arange(N)-31   # 历史<31min的块头位置
S[guard]=0.0
n_guard=int(guard.sum())
mu7=S[~guard].mean(0); sd7=S[~guard].std(0)+1e-6   # 展示用统计; 训练器按自身协议处理
import os
os.makedirs('/Users/c/v106_github/assets',exist_ok=True)
np.savez('/Users/c/v106_github/assets/netfeed7.npz',S=S,mu=mu7,sd=sd7,b=np.array([b,A]),guard_frac=n_guard/N,cols=np.array(['NI','dFT15','dMV15','b_dMV15','NI_slope5','NI_slope15','FT1037_now']))
# sanity: val锚处无零填, NI有限
AV=np.where(aok&(split==1))[0]
assert not guard[AV].any(), 'val锚落零填区?!'
assert np.isfinite(S[AV]).all()
print(f'侧车落盘 assets/netfeed7.npz  b={b:.5f}  零填占比{n_guard/N:.2%}  val锚{len(AV)}全有效  {time.time()-t0:.0f}s')
