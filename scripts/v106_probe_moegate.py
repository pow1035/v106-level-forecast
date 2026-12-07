# v106_probe_moegate.py (1207深夜): 软门控系统级MoE(判据: 预注册_尖谷MoE_1207.md)
# 架构: 路由器HGB(P(尖谷)|pred,|pred|,新36维) + 深度专家HGB3种子集成(尖谷重校准|pred,新36维) + 软路由 out=pred+g*(spec-pred)
# 全部train拟合; val全量诚实评估; 判据冻结: val尖谷MAE<=0.0903且val R2>=0.7469 -> test单发; 判活=test尖谷MAE<=0.1213且R2>=0.7600
import numpy as np, json, time
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
pv=f['2203_LIC_1019B.PV'].astype(np.float64)
split=f['split_i']; aok=f['aok']
AT=np.where(aok&(split==0))[0].astype(np.int64)
AV=np.where(aok&(split==1))[0].astype(np.int64)
tyA=np.stack([pv[i+1:i+31] for i in AT]).mean(1)-pv[AT]
ty=np.stack([pv[i+1:i+31] for i in AV]).mean(1)-pv[AV]
predA=np.load('/tmp/itfhq_at_pred.npy')
pred=np.load('/tmp/action_probe_mainpred.npy')
assert len(predA)==len(AT) and len(pred)==len(AV)
ncA=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AT].astype(np.float64)
nc=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AV].astype(np.float64)
spkA=np.abs(tyA)>=np.quantile(np.abs(tyA),0.9)
dip=np.abs(ty)>=np.quantile(np.abs(ty),0.9)
mae=lambda d: float(np.abs(d).mean())
r2=lambda p,y: float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
base_spike=mae(pred[dip]-ty[dip]); base_r2=r2(pred,ty)
print(f'基线: val尖谷MAE {base_spike:.4f}  全val R2 {base_r2:.4f}  {time.time()-t0:.0f}s',flush=True)
# ---- 深度专家: 3种子HGB集成, train尖谷拟合, 输入[pred,新36] ----
XA=np.hstack([predA[:,None],ncA]); X=np.hstack([pred[:,None],nc])
m1,s1=XA[spkA].mean(0),XA[spkA].std(0)+1e-9
ZA=((XA-m1)/s1); Z=((X-m1)/s1)
specs=[]
for rs in (0,1,2):
    h=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.1,random_state=rs)
    h.fit(ZA[spkA],tyA[spkA]); specs.append(h.predict(Z))
spec=np.mean(specs,0)
print(f'专家就绪(spec特征化) 单专家间std={np.std(specs,0)[dip].mean():.4f}  {time.time()-t0:.0f}s',flush=True)
# ---- 路由器: HGB分类器, 特征[pred,|pred|,新36], 标签=尖谷锚, train拟合 ----
GA=np.hstack([predA[:,None],np.abs(predA)[:,None],ncA])
G=np.hstack([pred[:,None],np.abs(pred)[:,None],nc])
def sw(y):
    n=len(y); c=np.bincount(y.astype(int)); return np.where(y==1,n/(2*c[1]),n/(2*c[0]))
gclf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,random_state=0)
gclf.fit(GA,spkA,sample_weight=sw(spkA))
g=np.clip(gclf.predict_proba(G)[:,1],0,1)
print(f'路由器就绪: g分位[p50={np.quantile(g,0.5):.3f},p90={np.quantile(g,0.9):.3f}]  {time.time()-t0:.0f}s',flush=True)
# ---- 软路由 val 评估 ----
out=pred+g*(spec-pred)
spike_mae=mae(out[dip]-ty[dip]); r2_all=r2(out,ty)
print(f'== 软门控MoE(val全量,train拟合零val泄漏) ==')
print(f'尖谷MAE {spike_mae:.4f} ({(spike_mae/base_spike-1)*100:+.1f}%, 判据线<=0.0903)')
print(f'全val R2 {r2_all:.4f} (主{base_r2:.4f}, 判据线>=0.7469)')
print(f'平稳段MAE 主{mae(pred[~dip]-ty[~dip]):.4f} -> {mae(out[~dip]-ty[~dip]):.4f}')
res={'val':{'base_spike_mae':base_spike,'base_r2':base_r2,'spike_mae':spike_mae,'r2':r2_all,
     'gate_quartiles':[float(x) for x in np.quantile(g,[0.5,0.75,0.9,0.99])],
     'crit_spike':bool(spike_mae<=0.0903),'crit_r2':bool(r2_all>=0.7469)}}
gate_pass=res['val']['crit_spike'] and res['val']['crit_r2']
res['gate_pass']=bool(gate_pass)
print('过门:',gate_pass)
json.dump(res,open('/Users/c/v106_github/docs/analysis/moe_val.json','w'),indent=1)
print('落盘 moe_val.json')
