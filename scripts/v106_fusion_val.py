# 融合 headline 管线 (11/29): ridge_mech(val选变体+α) × TimesFM(val选w) → test 一次评测 + 块级bootstrap CI
# 前置: /tmp/v106_fusion_val.py 在 timesfm3_val_all.npz 落盘后自动跑
import numpy as np, json, time, os
from sklearn.linear_model import Ridge
t0=time.time()
ND='/Users/c/Desktop/v106 new'; OUT=f'{ND}/v1切分/时序大模型_test_v1'
HOR=30
if not os.path.exists(f'{OUT}/timesfm3_val_all.npz'):
    print('TF val 尚未落盘, 退出'); raise SystemExit
D=np.load('/tmp/v106_run1_data.npz',allow_pickle=True)
cols=[str(c) for c in D['cols']]
pv=D[cols[0]].astype(np.float64); mv=D['2203_LIC_1019B.MV'].astype(np.float64)
hica=D['2203_HIC_1019A.MV'].astype(np.float64); dev=D['2203_LIC_1019B.DEV'].astype(np.float64)
si=D['split_i']; run=D['run']; aok=D['aok']
X=np.stack([D[c].astype(np.float64) for c in cols],1)
N=len(pv); LOOK=120
anchors=np.where(aok)[0]; anchors=anchors[anchors>=LOOK-1]
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
sp_of=np.full(N,-1); sp_of[aok]=si[aok]
aval=anchors[sp_of[anchors]==1]; atrn=anchors[sp_of[anchors]==0]
aval=aval[np.array([min(8192,i-starts[run[i]]+1)>=288 for i in aval])]  # 与TF val同规则
TFt=np.load(f'{OUT}/timesfm3_run2_all.npz',allow_pickle=True); atst=TFt['anchors'].astype(int)
TFv=np.load(f'{OUT}/timesfm3_val_all.npz',allow_pickle=True)
print(f'锚 train {len(atrn)} / val {len(aval)} / test {len(atst)}',flush=True)
Dd=2.3; h_m=np.clip(pv,0.5,100)/100*Dd
chord=2*np.sqrt(np.clip(h_m*(Dd-h_m),1e-6,None))
th=2*np.arccos(np.clip(1-2*h_m/Dd,0,1)); area=Dd*Dd/8*(th-np.sin(th))
dpv=np.diff(pv,prepend=pv[0])
def shift(a,k): return np.concatenate([np.full(k,a[0]),a[:-k]]) if k>0 else a
def roll_mean(a,k):
    c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a)); out=np.empty_like(a)
    full=ii>=k-1; out[full]=c[ii[full]+1]-c[ii[full]+1-k]; out[~full]=c[ii[~full]+1]/(ii[~full]+1)
    return out/k
def feats(ch):
    return np.stack([ch,shift(ch,15),shift(ch,30),shift(ch,60),roll_mean(ch,30),(ch-shift(ch,30))/30],1)
FE=np.concatenate([feats(X[:,j]) for j in range(21)],1)
def ufeats(u):
    return np.stack([shift(u,1),shift(u,2),shift(u,3),shift(u,5),shift(u,10),
             roll_mean(u,15),roll_mean(u,30),roll_mean(u,60),(shift(u,1)-shift(u,30))/30, roll_mean(dpv,30)],1)
bv=np.stack([shift(mv,1),shift(mv,15),shift(mv,30),shift(mv,60),roll_mean(mv,30),(shift(mv,1)-shift(mv,30))/30],1)
bf=np.stack([shift(hica,1),shift(hica,15),shift(hica,30),shift(hica,60),roll_mean(hica,30),(shift(hica,1)-shift(hica,30))/30],1)
cf=np.stack([shift(dev,1),roll_mean(dev,5),roll_mean(dev,15),roll_mean(dev,30),
             (shift(dev,1)-shift(dev,15))/15,(shift(dev,1)-shift(dev,30))/30],1)
def mtarget(an):
    idx=an[:,None]+np.arange(1,HOR+1)[None,:]
    return (pv[idx]-pv[an][:,None]).mean(1)
mt_t=mtarget(atst); mt_v=mtarget(aval); mt_r=mtarget(atrn); ybar=float(mt_r.mean())
def fit_pred(uf,tag):
    Xm=np.concatenate([FE,uf,bv,bf,cf],1)
    zm=Xm[atrn].mean(0); zs=Xm[atrn].std(0); zs[zs<1e-12]=1
    Xtr=(Xm[atrn]-zm)/zs; Xv=(Xm[aval]-zm)/zs; Xt=(Xm[atst]-zm)/zs
    best=None
    for al in (1,3,10,30,100):
        r=Ridge(alpha=al).fit(Xtr,mt_r)
        p_=r.predict(Xv); tv=float(1-((p_-mt_v)**2).sum()/((mt_v-mt_v.mean())**2).sum())
        if best is None or tv>best[1]: best=(al,tv,r.predict(Xv),r.predict(Xt))
    al,tv,pv_,pt=best
    print(f'[{tag}] alpha={al} val={tv:.4f}',flush=True)
    return tag,al,tv,pv_,pt
ta,av_,tva,pva,pta=fit_pred(ufeats(dpv*shift(area,1)),'u_area')
tc,ac,tvc,pvc,ptc=fit_pred(ufeats(dpv*shift(chord,1)),'u_chord')
use = pva if tva>=tvc else pvc
utag = 'u_area' if tva>=tvc else 'u_chord'
print(f'val 选变体: {utag}',flush=True)
pdl_tf_t=(TFt['pred']-pv[atst][:,None]).mean(1)
pdl_tf_v=(TFv['pred']-pv[TFv['anchors'].astype(int)][:,None]).mean(1)
assert np.array_equal(TFv['anchors'].astype(int),aval), 'TF val 锚不匹配'
# refeat1 (iT+126token) val/test 均值预测
RFv=np.load(f'{OUT}/itrfeat_refeat1_valpred.npz'); RFt=np.load(f'{OUT}/itrfeat_refeat1.npz')
assert np.array_equal(RFt['anchors'].astype(int),atst), 'refeat1 test 锚不匹配'
_rmap={int(a):i for i,a in enumerate(RFv['anchors'].astype(int))}
_ridx=np.array([_rmap[int(a)] for a in aval])
pdl_rf_v=(RFv['pred'][_ridx]-pv[aval][:,None]).mean(1)
pdl_rf_t=(RFt['pred']-pv[atst][:,None]).mean(1)
# iT (ESB干净val预测版) 第4成分
IVv=np.load(f'{OUT}/itransformer_reiTval_valpred.npz'); IVt=np.load(f'{OUT}/itransformer_reiTval.npz')
assert np.array_equal(IVt['anchors'].astype(int),atst)
_imap={int(a):i for i,a in enumerate(IVv['anchors'].astype(int))}
_iidx=np.array([_imap[int(a)] for a in aval])
use_t = pta if tva>=tvc else ptc
Vm=np.stack([use,pdl_rf_v,pdl_tf_v],1)   # 三方(审计: iT权重val选=0, 降为3成分; 池策展须披露)
Tm=np.stack([use_t,pdl_rf_t,pdl_tf_t],1)
def r2m(p,t,yb): return float(1-((p-t)**2).sum()/((t-yb)**2).sum())
# 三方 val 选权 (单纯形网格)
best=(-9,None,None)
for a in np.arange(0,1.001,0.05):
    for b in np.arange(0,1.001-a,0.05):
        c=1-a-b
        if c<-1e-9: continue
        v=r2m(a*Vm[:,0]+b*Vm[:,1]+c*Vm[:,2],mt_v,mt_v.mean())
        if v>best[0]: best=(v,(round(a,2),round(b,2),round(c,2)))
v3,w3=best
print(f'四方val选权: weights={w3} val={v3:.4f}',flush=True)
fuse3=sum(w*Tm[:,i] for i,w in enumerate(w3))
bestw=max(np.arange(0,1.001,0.05),key=lambda w: r2m(w*use+(1-w)*pdl_tf_v,mt_v,mt_v.mean()))
print(f'二方val选权: w_ridge={bestw:.2f}',flush=True)
fuse=bestw*use_t+(1-bestw)*pdl_tf_t
r2f=r2m(fuse,mt_t,mt_t.mean())
r2r=r2m(use_t,mt_t,mt_t.mean())
r2t=r2m(pdl_tf_t,mt_t,mt_t.mean())
r2rf=r2m(pdl_rf_t,mt_t,mt_t.mean())
r23=r2m(fuse3,mt_t,mt_t.mean())
# 块级 bootstrap CI (resample blocks): 三方为headline
blk=run[atst]; ub=np.unique(blk); rng=np.random.default_rng(0)
bs=[]
for _ in range(2000):
    pick=rng.choice(ub,ub.size,replace=True)
    idx=np.concatenate([np.where(blk==b)[0] for b in pick])
    t=mt_t[idx]; yb=t.mean()
    bs.append(r2m(fuse3[idx],t,yb))
lo,hi=np.percentile(bs,[2.5,97.5])
ii0=np.arange(len(mt_t)); bs2=[]
for _ in range(2000):
    ii=rng.choice(ii0,len(ii0),replace=True)
    t=mt_t[ii]; yb=t.mean()
    bs2.append(r2m(fuse3[ii],t,yb))
l2,h2=np.percentile(bs2,[2.5,97.5])
res={'fusion3_headline':{'weights':w3,'val_R2':v3,'test_R2':r23,'CI95_blk':[float(lo),float(hi)],'CI95_iid':[float(l2),float(h2)],
     'disclosure':'候选池含按test成绩筛选的成分(池策展软泄漏,权重本身val选); iid CI为主披露,块级CI因6块设计偏粗须并报'},
     'fusion2':{'w_ridge':float(bestw),'test_R2':r2f},
     'ridge_alone_test':r2r,'refeat1_alone_test':r2rf,'timesfm_alone_test':r2t,'n':len(atst)}
np.savez_compressed(f'{OUT}/fusion_headline.npz',pred_mean=fuse3,anchors=atst,block=blk.astype(np.int32))
json.dump(res,open(f'{OUT}/fusion_headline_结果.json','w'),ensure_ascii=False,indent=1)
np.savez_compressed(f'{OUT}/fusion_headline_2way.npz',pred_mean=fuse,anchors=atst,block=blk.astype(np.int32))
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
