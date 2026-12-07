# v106_probe_drvaux_ceiling.py (12/07): 驱动预测辅助臂的发射前拆解(val-only零test)
# Q1(天花板): ty(尖谷深度)能被驱动变量未来30min变化解释多少? — 决定驱动预测方向的收益上限
# Q2(主干内容): 正典512维池化表征对驱动未来Δft30的线性读出 vs 330摘要基线 — 辅助头有无新可正则化内容
import numpy as np, json, time
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']
TGT='2203_LIC_1019B.PV'; FT='2203_FT_1037.PV'; MV='2203_LIC_1019B.MV'
pv=f[TGT].astype(np.float64); ft=f[FT].astype(np.float64); mv=f[MV].astype(np.float64)
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
AV=np.where(aok&(split==1))[0].astype(np.int64); AT=np.where(aok&(split==0))[0].astype(np.int64)
HOR=30
ty=np.stack([pv[i+1:i+1+HOR] for i in AV]).mean(1)-pv[AV]
pred=np.load('/tmp/action_probe_mainpred.npy')
san=float(1-((pred-ty)**2).sum()/((ty-ty.mean())**2).sum())
assert abs(san-0.7586)<0.005, f'SANITY FAIL {san:.4f}'
# 驱动未来: Δft30=FT_1037未来30min均值-当前; Δmv30同理(同一积分律,液位=净流积分)
dft=np.stack([ft[i+1:i+1+HOR] for i in AV]).mean(1)-ft[AV]
dmv=np.stack([mv[i+1:i+1+HOR] for i in AV]).mean(1)-mv[AV]
half=len(AV)//2; V1=np.arange(0,half); V2=np.arange(half,len(AV))
thr=float(np.quantile(np.abs(ty),0.9)); dip=np.abs(ty)>=thr
print(f'Q1 天花板(val,V1拟合/V2报告):',flush=True)
for nm,X in (('Δft30',dft[:,None]),('Δmv30',dmv[:,None]),('Δft30+Δmv30',np.stack([dft,dmv],1))):
    r=Ridge(alpha=1.0).fit(X[V1],ty[V1])
    p=r.predict(X[V2]); ty2=ty[V2]
    r2=float(1-((p-ty2)**2).sum()/((ty2-ty2.mean())**2).sum())
    c_all=float(np.corrcoef(X[:,0],ty)[0,1]); c_dip=float(np.corrcoef(X[dip,0],ty[dip])[0,1])
    print(f'  {nm}: V2 R2={r2:.4f}  corr(全val)={c_all:+.3f}  corr(尖谷段)={c_dip:+.3f}',flush=True)
# 主模型残差与驱动未来的关系(尖谷残差是不是驱动未来没预测到?)
res=pred-ty
c_res=float(np.corrcoef(dft[V2][dip[V2]],res[V2][dip[V2]])[0,1])
print(f'  主模型尖谷段残差~Δft30相关: {c_res:+.3f}',flush=True)
print(f'Q2 主干表征内容(V1拟合/V2报告):',flush=True)
rep=np.load('/tmp/itfhq_val_enc512.npy'); assert rep.shape==(len(AV),512)
def build330(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=sliding_window_view(a,121)[np.asarray(alist)-120].astype(np.float32)
        last=w[:,-1]
        fs += [last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
F330tr=build330(AT); F330=build330(AV)
fm3,fs3=F330tr.mean(0),F330tr.std(0)+1e-6   # train-only z-score(Q2首跑的标度伪影修正)
F330=((F330-fm3)/fs3); F330tr=((F330tr-fm3)/fs3)
yv=dft  # 目标=驱动未来Δft30
for nm,X in (('enc512',rep.astype(np.float64)),('330摘要z',F330),('enc512+330z',np.concatenate([rep,F330],1).astype(np.float64))):
    r=Ridge(alpha=10.0).fit(X[V1],yv[V1])
    p=r.predict(X[V2]); y2=yv[V2]
    r2=float(1-((p-y2)**2).sum()/((y2-y2.mean())**2).sum())
    mae=float(np.abs(p-y2).mean())
    print(f'  {nm}: Δft30读出 V2 R2={r2:.4f} MAE={mae:.3f}',flush=True)
print(f'{time.time()-t0:.0f}s 完成')
