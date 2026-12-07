# v106_probe_spike_specialist.py (1207深夜): 尖谷专员可行性val探针(用户令:新通道单独管波峰波谷)
# V1尖谷段拟合/V2尖谷段考核,零test。判据: 融合V2尖谷MAE比主模型单干0.1003改善>=5%(<=0.0953) -> 专员方向成立,立臂M
import numpy as np, json, time
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
pv=f['2203_LIC_1019B.PV'].astype(np.float64)
split=f['split_i']; aok=f['aok']
AV=np.where(aok&(split==1))[0].astype(np.int64)
ty=np.stack([pv[i+1:i+31] for i in AV]).mean(1)-pv[AV]
pred=np.load('/tmp/action_probe_mainpred.npy')
san=float(1-((pred-ty)**2).sum()/((ty-ty.mean())**2).sum())
assert abs(san-0.7586)<0.005, f'SANITY {san:.4f}'
nc=np.load('/Users/c/v106_github/assets/newch36.npz')['S'][AV].astype(np.float64)  # 36维新通道
half=len(AV)//2; V1=np.arange(0,half); V2=np.arange(half,len(AV))
dip=np.abs(ty)>=np.quantile(np.abs(ty),0.9)
d1,d2=dip[V1],dip[V2]
print(f'V1尖谷{int(d1.sum())} V2尖谷{int(d2.sum())}',flush=True)
mae=lambda d: float(np.abs(d).mean())
base=mae(pred[V2][d2]-ty[V2][d2])
print(f'主模型单干 V2尖谷MAE={base:.4f}',flush=True)
res={'base_v2_spike_mae':base}
FEATS={'new36':nc,'new36+pred':np.hstack([nc,pred[:,None]])}
for name,X in FEATS.items():
    m1,s1=X[V1].mean(0),X[V1].std(0)+1e-9
    Xz=((X-m1)/s1)
    for fitset in ('spikes','all'):
        fitidx=V1[d1] if fitset=='spikes' else V1
        for mtag,model in (('ridge',Ridge(alpha=10.0)),('hgb',HistGradientBoostingRegressor(max_iter=300,learning_rate=0.1,random_state=0))):
            model.fit(Xz[fitidx],ty[fitidx])
            sp=model.predict(Xz[V2])
            smae=mae(sp[d2]-ty[V2][d2])
            best=(0.0,base)
            for w in np.linspace(0,1,21):
                bl=w*pred[V2]+(1-w)*sp
                m=mae(bl[d2]-ty[V2][d2])
                if m<best[1]: best=(round(float(w),2),m)
            res[f'{name}_{fitset}_{mtag}']={'specialist_mae':smae,'blend_w':best[0],'blend_mae':best[1]}
            print(f'{name}({fitset},{mtag}): 专员单干{smae:.4f}  最优融合w={best[0]} MAE={best[1]:.4f} ({(best[1]/base-1)*100:+.1f}%)  {time.time()-t0:.0f}s',flush=True)
json.dump(res,open('/Users/c/v106_github/docs/analysis/spike_specialist_probe.json','w'),indent=1)
print('落盘 spike_specialist_probe.json')
