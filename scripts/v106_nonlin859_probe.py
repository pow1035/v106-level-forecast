# 859宇宙非线性残余定价探针 (12-03): HGB/MLP 在 859 维闭式岭残差上的 val 增量 — 决定 0.8 是否数学可达
# 口径: ridge α=1 中心化(塔csanc同协议) → 残差 → HGB/MLP 拟合残差(train) → val 预测 → 组合 val R²
# Mac 旧宇宙对照: HGB +0.0043; 若 859 仍 +0.004 级 → 塔顶 ~0.775-0.78 数学封顶; 若显著更大 → 设计非线性收割刀
# test 永不触碰; 环境: HGB=HistGradientBoostingRegressor(sklearn), MLP=MLPRegressor 小网络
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
print(f'基座 {d} 维 / train {N} / val {len(AV)}',flush=True)
Xm=Ftr.mean(0); Tm=mtr.mean(); Xc=Ftr-Xm; Tc=mtr-Tm
A=Xc.T@Xc+1.0*np.eye(d); W=np.linalg.solve(A,Xc.T@Tc)
ptr=(Xc@W+Tm); pva=((Fva-Xm)@W+Tm)
res_tr=mtr-ptr
def r2(p): return float(1-((p-mva)**2).sum()/((mva-mva.mean())**2).sum())
r_ridge=r2(pva)
print(f'ridge859 val R²={r_ridge:.4f} ({time.time()-t0:.0f}s)',flush=True)
from sklearn.ensemble import HistGradientBoostingRegressor
best=None
for lr,leaves,it in ((0.06,63,600),(0.03,31,800)):
    h=HistGradientBoostingRegressor(learning_rate=lr,max_leaf_nodes=leaves,max_iter=it,l2_regularization=1.0,random_state=0,early_stopping=False)
    h.fit(Xc,res_tr)
    pva2=pva+h.predict(Fva-Xm)
    r=r2(pva2)
    print(f'HGB(lr{lr},leaves{leaves},it{it}): val R²={r:.4f} (Δ{r-r_ridge:+.4f}, {time.time()-t0:.0f}s)',flush=True)
    if best is None or r>best[0]: best=(r,f'HGB lr{lr} leaves{leaves}')
from sklearn.neural_network import MLPRegressor
mlp=MLPRegressor(hidden_layer_sizes=(256,128),early_stopping=True,validation_fraction=0.1,max_iter=120,random_state=0)
mlp.fit(Xc,res_tr)
pva3=pva+mlp.predict(Fva-Xm)
r=r2(pva3)
print(f'MLP(256,128): val R²={r:.4f} (Δ{r-r_ridge:+.4f}, {time.time()-t0:.0f}s)',flush=True)
if r>best[0]: best=(r,'MLP(256,128)')
res={'ridge_val':round(r_ridge,4),'best_nonlin':best[1],'best_val':round(best[0],4),'best_delta':round(best[0]-r_ridge,4)}
json.dump(res,open('results_baseline/nonlin859_定价探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
