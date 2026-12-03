# RFF核化闭式859定价探针 (12-03): rffa旧判决(-0.0119)在729旧宇宙; 859宇宙HGB非线性残余+0.0071 → 重新定价核化闭式
# 口径: 固定RFF映射(种子0) σ∈{0.25,0.5,1,2}×√med, X=[Ftr|RFF(Ftr)] 中心化岭α=1(塔csanc同协议), val-only
import json, time
import numpy as np
t0=time.time()
D=np.load('data/v106_run1_data.npz')
pv=D['2203_LIC_1019B.PV']; HOR=30
Z=np.load('results_baseline/ftx_logs/ftdump_e1brdump.npz')
Ftr,Fva,AT,AV=Z['Ftr'].astype(np.float64),Z['Fva'].astype(np.float64),Z['AT'],Z['AV']
def mt_of(alist):
    a=np.asarray(alist); ia=a[:,None]+np.arange(1,HOR+1)[None,:]
    return (pv[ia]-pv[a][:,None]).mean(1)
mtr,mva=mt_of(AT),mt_of(AV)
N,d=Ftr.shape
print(f'基座 {d} 维',flush=True)
def ridge_val(Xtr,Xva):
    Xm=Xtr.mean(0); Tm=mtr.mean(); Xc=Xtr-Xm; Tc=mtr-Tm
    Wd=np.linalg.solve(Xc.T@Xc+1.0*np.eye(Xtr.shape[1]),Xc.T@Tc)
    p=(Xva-Xm)@Wd+Tm
    return float(1-((p-mva)**2).sum()/((mva-mva.mean())**2).sum())
r0=ridge_val(Ftr,Fva)
print(f'ridge859 val={r0:.4f} ({time.time()-t0:.0f}s)',flush=True)
# σ带宽: 子样中位距离
rng=np.random.default_rng(0)
sub=Ftr[rng.choice(N,2000,replace=False)]
n2=(sub**2).sum(1); d2=np.maximum(n2[:,None]+n2[None,:]-2*sub@sub.T,0)
med=float(np.median(d2[np.triu_indices(2000,1)])); del d2,sub,n2
RDIM=256; M=RDIM//2
_tsel=np.stack([pv[np.asarray(AT)+k] for k in range(1,HOR+1)],1)-pv[np.asarray(AT)][:,None]
best=None
for c in (0.25,0.5,1.0,2.0):
    sg=c*(med**0.5)
    w=rng.normal(0,1/sg,(M,d)); b=rng.uniform(0,2*np.pi,M)
    def rz(X): return np.concatenate([np.cos(X@w.T+b),np.sin(X@w.T+b)],1)/(M**0.5)
    r=ridge_val(np.concatenate([Ftr,rz(Ftr)],1),np.concatenate([Fva,rz(Fva)],1))
    print(f'RFF σ=c{c}×√med: val={r:.4f} (Δ{r-r0:+.4f}, {time.time()-t0:.0f}s)',flush=True)
    if best is None or r>best[0]: best=(r,c)
print('BEST:',best,flush=True)
json.dump({'ridge_val':round(r0,4),'best_rff_val':round(best[0],4),'best_delta':round(best[0]-r0,4),'best_c':best[1]},open('results_baseline/rff859_定价探针.json','w',encoding='utf-8'),indent=1)
