# csanc alpha 敏感性定价 (12-04): 塔闭式锚 alpha 硬编码1.0从未扫过 — 859特征上 alpha∈{0.3,1,3,10,30} val-only 定价
# 若某 alpha 比 1.0 高 >=+0.003 val → CSANC_ALPHA 刀(3种子); 分块正规方程(内存安全)
import json, time
import numpy as np
t0=time.time()
D=np.load('data/v106_run1_data.npz')
pv=D['2203_LIC_1019B.PV']; HOR=30
Z=np.load('results_baseline/ftx_logs/ftdump_e1brdump.npz')
Ftr,Fva,AT,AV=Z['Ftr'],Z['Fva'],Z['AT'],Z['AV']
def mt_of(alist):
    a=np.asarray(alist); ia=a[:,None]+np.arange(1,HOR+1)[None,:]
    return (pv[ia]-pv[a][:,None]).mean(1)
mtr,mva=mt_of(AT),mt_of(AV)
N,d=Ftr.shape
Xm=Ftr.mean(0); Tm=mtr.mean()
Xc=Ftr-Xm; Tc=mtr-Tm
A=Xc.T@Xc  # 无正则项, 各alpha共享
B=Xc.T@Tc
print(f'{d}维 alpha扫描 ({time.time()-t0:.0f}s)',flush=True)
def ridge_val(alpha,Xva):
    W=np.linalg.solve(A+alpha*np.eye(d),B)
    p=(Xva-Xm)@W+Tm
    return float(1-((p-mva)**2).sum()/((mva-mva.mean())**2).sum())
res={}
best=None
for al in (0.3,1.0,3.0,10.0,30.0):
    r=ridge_val(al,Fva)
    res[str(al)]=round(r,4)
    print(f'alpha={al}: val R²={r:.4f}{"  ←基线" if al==1.0 else ""}',flush=True)
    if best is None or r>best[1]: best=(al,r)
res['best_alpha']=best[0]; res['best_val']=round(best[1],4); res['delta_vs_1']=round(best[1]-res['1.0'],4)
json.dump(res,open('results_baseline/csanc_alpha_定价探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
