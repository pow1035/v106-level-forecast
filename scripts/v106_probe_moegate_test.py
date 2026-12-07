# v106_probe_moegate_test.py (1207深夜): 尖谷MoE test单发(判据: 预注册_尖谷MoE_1207.md, val已过门v2)
# train+val全量重拟合(部署惯例) -> 施加正典test pred -> 一次test读数; 判活: 尖谷MAE<=0.1213 且 R2>=0.7600
import numpy as np, json, time
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
pv=f['2203_LIC_1019B.PV'].astype(np.float64)
split=f['split_i']; aok=f['aok']; run=f['run']
AT=np.where(aok&(split==0))[0].astype(np.int64)
AV=np.where(aok&(split==1))[0].astype(np.int64)
A=np.array([i for i in np.where(aok&(split==2))[0] if min(8192,i-{k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}[run[i]]+1)>=288],dtype=np.int64)
tyA=np.stack([pv[i+1:i+31] for i in AT]).mean(1)-pv[AT]
tyV=np.stack([pv[i+1:i+31] for i in AV]).mean(1)-pv[AV]
tyT=np.stack([pv[i+1:i+31] for i in A]).mean(1)-pv[A]
predA=np.load('/tmp/itfhq_at_pred.npy')
predV=np.load('/tmp/action_probe_mainpred.npy')
_tp=np.load('/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1/itrfeat_itfhq_s0.npz')
assert np.array_equal(_tp['anchors'],A)
predT=(_tp['pred'].astype(np.float64)-pv[A][:,None]).mean(1)
ncA=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AT].astype(np.float64)
ncV=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AV].astype(np.float64)
ncT=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][A].astype(np.float64)
spkA=np.abs(tyA)>=np.quantile(np.abs(tyA),0.9)
spkV=np.abs(tyV)>=np.quantile(np.abs(tyV),0.9)
dipT=np.abs(tyT)>=np.quantile(np.abs(tyT),0.9)
mae=lambda d: float(np.abs(d).mean())
r2=lambda p,y: float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
# train+val合并重拟合
XAall=np.vstack([np.hstack([predA[:,None],ncA]),np.hstack([predV[:,None],ncV])])
Xall=np.hstack([predT[:,None],ncT])
yall=np.concatenate([tyA,tyV])
spkall=np.concatenate([spkA,spkV])
m1,s1=XAall[spkall].mean(0),XAall[spkall].std(0)+1e-9
ZAd=((XAall-m1)/s1); Zd=((Xall-m1)/s1)
m0,s0=XAall.mean(0),XAall.std(0)+1e-9
ZAa=((XAall-m0)/s0); Za=((Xall-m0)/s0)
sd_=[];sa_=[]
for rs in (0,1,2):
    sd_.append(HistGradientBoostingRegressor(max_iter=300,learning_rate=0.1,random_state=rs).fit(ZAd[spkall],yall[spkall]).predict(Zd))
    sa_.append(HistGradientBoostingRegressor(max_iter=300,learning_rate=0.1,random_state=rs).fit(ZAa,yall).predict(Za))
spec_deep=np.mean(sd_,0); spec_all=np.mean(sa_,0)
GA=np.vstack([np.hstack([predA[:,None],np.abs(predA)[:,None],ncA]),np.hstack([predV[:,None],np.abs(predV)[:,None],ncV])])
G=np.hstack([predT[:,None],np.abs(predT)[:,None],ncT])
def sw(y):
    n=len(y); c=np.bincount(y.astype(int)); return np.where(y==1,n/(2*c[1]),n/(2*c[0]))
gclf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,random_state=0)
gclf.fit(GA,spkall,sample_weight=sw(spkall))
g=np.clip(gclf.predict_proba(G)[:,1],0,1)**2
out=predT+g*(spec_deep-predT)+(1-g)*(spec_all-predT)
sm=mae(out[dipT]-tyT[dipT]); ra=r2(out,tyT)
sm_base=mae(predT[dipT]-tyT[dipT]); ra_base=r2(predT,tyT)
print(f'== 尖谷MoE test单发 ==')
print(f'尖谷MAE: 单模型{sm_base:.4f} -> MoE {sm:.4f} ({(sm/sm_base-1)*100:+.1f}%, 判活线<=0.1213)')
print(f'全test R2: 单模型{ra_base:.4f} -> MoE {ra:.4f} (判活线>=0.7600)')
print(f'全段MAE: {mae(predT-tyT):.4f} -> {mae(out-tyT):.4f}')
alive=bool(sm<=0.1213 and ra>=0.7600)
print('判决:','ALIVE' if alive else 'DEAD')
res={'test':{'single_spike_mae':sm_base,'moe_spike_mae':sm,'single_r2':ra_base,'moe_r2':ra,
     'alive_line_spike':0.1213,'alive_line_r2':0.7600,'alive':alive},
     'g_test_mean_spike':float(g[dipT].mean()),'g_test_mean_flat':float(g[~dipT].mean()),
     'n_test_spikes':int(dipT.sum())}
json.dump(res,open('/Users/c/v106_github/docs/analysis/moe_test.json','w'),indent=1)
print('落盘 moe_test.json')
