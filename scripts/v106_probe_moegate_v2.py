# v106_probe_moegate_v2.py (1207深夜): 三组件软MoE(判据同预注册_尖谷MoE_1207.md,设计v2=双专家+锐化路由)
# out = pred + g^2*(spec_deep-pred) + (1-g^2)*(spec_all-pred); spec_deep=train尖谷拟合, spec_all=train全锚拟合
# 判据不变: val尖谷MAE<=0.0903 且 val R2>=0.7469 -> test单发; 判活=test尖谷MAE<=0.1213 且 R2>=0.7600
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
ncA=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AT].astype(np.float64)
nc=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AV].astype(np.float64)
spkA=np.abs(tyA)>=np.quantile(np.abs(tyA),0.9)
dip=np.abs(ty)>=np.quantile(np.abs(ty),0.9)
mae=lambda d: float(np.abs(d).mean())
r2=lambda p,y: float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
base_spike=mae(pred[dip]-ty[dip]); base_r2=r2(pred,ty)
XA=np.hstack([predA[:,None],ncA]); X=np.hstack([pred[:,None],nc])
# 专家DEEP: 尖谷统计z
m1,s1=XA[spkA].mean(0),XA[spkA].std(0)+1e-9
ZAd=((XA-m1)/s1); Zd=((X-m1)/s1)
# 专家ALL: 全锚统计z
m0,s0=XA.mean(0),XA.std(0)+1e-9
ZAa=((XA-m0)/s0); Za=((X-m0)/s0)
sd_=[];sa_=[]
for rs in (0,1,2):
    hd=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.1,random_state=rs).fit(ZAd[spkA],tyA[spkA])
    sd_.append(hd.predict(Zd))
    ha=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.1,random_state=rs).fit(ZAa,tyA)
    sa_.append(ha.predict(Za))
spec_deep=np.mean(sd_,0); spec_all=np.mean(sa_,0)
print(f'双专家就绪 {time.time()-t0:.0f}s',flush=True)
GA=np.hstack([predA[:,None],np.abs(predA)[:,None],ncA])
G=np.hstack([pred[:,None],np.abs(pred)[:,None],nc])
def sw(y):
    n=len(y); c=np.bincount(y.astype(int)); return np.where(y==1,n/(2*c[1]),n/(2*c[0]))
gclf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,random_state=0)
gclf.fit(GA,spkA,sample_weight=sw(spkA))
g=np.clip(gclf.predict_proba(G)[:,1],0,1)**2   # 锐化路由
out=pred+g*(spec_deep-pred)+(1-g)*(spec_all-pred)
spike_mae=mae(out[dip]-ty[dip]); r2_all=r2(out,ty)
print(f'== 三组件软MoE v2 ==')
print(f'尖谷MAE {spike_mae:.4f} ({(spike_mae/base_spike-1)*100:+.1f}%, 线<=0.0903)')
print(f'全val R2 {r2_all:.4f} (主{base_r2:.4f}, 线>=0.7469)')
print(f'平稳段: 主{mae(pred[~dip]-ty[~dip]):.4f} -> {mae(out[~dip]-ty[~dip]):.4f}')
print(f'分解: 尖谷段g均值{g[dip].mean():.3f} 平稳段g均值{g[~dip].mean():.3f}')
res={'val':{'base_spike_mae':base_spike,'base_r2':base_r2,'spike_mae':spike_mae,'r2':r2_all,
     'crit_spike':bool(spike_mae<=0.0903),'crit_r2':bool(r2_all>=0.7469),
     'g_deep_mean':float(g[dip].mean()),'g_flat_mean':float(g[~dip].mean())}}
res['gate_pass']=bool(res['val']['crit_spike'] and res['val']['crit_r2'])
print('过门:',res['gate_pass'])
json.dump(res,open('/Users/c/v106_github/docs/analysis/moe_val_v2.json','w'),indent=1)
print('落盘 moe_val_v2.json')
