# 塔残差HGB定价 (12-03): 859特征上 HGB 能否在塔(train+val)残差之上再榨 val R² — 当前宇宙"还有没有肉"的决定性测量
# 口径: 塔pred(e1br_s0 ckpt, EVALVAL转储) → 残差 → HGB(lr0.03/leaves31/it800, 与nonlin859最优档同配) → 塔pred+HGB残差 → val R²; test不碰
import json, time
import numpy as np
t0=time.time()
D=np.load('data/v106_run1_data.npz')
pv=D['2203_LIC_1019B.PV']; HOR=30
Z=np.load('results_baseline/ftx_logs/ftdump_e1brdump.npz')
Ftr,Fva,AT,AV=Z['Ftr'].astype(np.float64),Z['Fva'].astype(np.float64),Z['AT'],Z['AV']
V=np.load('results_baseline/ftx_logs/itrfeat_e1br_s0_valpred.npz')
assert np.array_equal(V['anchors_tr'],AT) and np.array_equal(V['anchors_va'],AV)
# ★雷区#6: pred是level路径 → mp=(pred−pv[锚])[:,None].mean(1) (首版直接pred.mean(1)=液位均值43.5→R²-4663的教训)
mp_tr=(V['predtr']-pv[AT][:,None]).mean(1).astype(np.float64); mp_va=(V['predva']-pv[AV][:,None]).mean(1).astype(np.float64)
def mt_of(alist):
    a=np.asarray(alist); ia=a[:,None]+np.arange(1,HOR+1)[None,:]
    return (pv[ia]-pv[a][:,None]).mean(1)
mtr,mva=mt_of(AT),mt_of(AV)
def r2(p): return float(1-((p-mva)**2).sum()/((mva-mva.mean())**2).sum())
r_tower=r2(mp_va)
print(f'塔(e1br_s0) val R²={r_tower:.4f} (train残差 std={float((mtr-mp_tr).std()):.4f})',flush=True)
r_tr=mtr-mp_tr
from sklearn.ensemble import HistGradientBoostingRegressor
best=None
for lr,leaves,it in ((0.03,31,800),(0.06,63,600)):
    h=HistGradientBoostingRegressor(learning_rate=lr,max_leaf_nodes=leaves,max_iter=it,l2_regularization=1.0,random_state=0,early_stopping=False)
    h.fit(Ftr,r_tr)
    p=mp_va+h.predict(Fva)
    r=r2(p)
    print(f'塔+HGB(lr{lr},leaves{leaves}): val R²={r:.4f} (Δ{r-r_tower:+.4f}, {time.time()-t0:.0f}s)',flush=True)
    if best is None or r>best[0]: best=(r,f'lr{lr} leaves{leaves}')
res={'tower_val':round(r_tower,4),'best_tower_hgb_val':round(best[0],4),'best_delta':round(best[0]-r_tower,4),'best_cfg':best[1]}
json.dump(res,open('results_baseline/towerresid_定价探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
