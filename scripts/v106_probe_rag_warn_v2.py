# v106_probe_rag_warn_v2.py (1207夜): 检索增强预警RAG-W(判据: 预注册_检索增强预警_1207.md)
# 记忆=AT(108586), 查询=全部val锚, 键=18维轨迹形状(同第四轮), K=100余弦 -> 8邻域统计 -> Fh(341)⊕8=349
# HGB同warn_train配置; 对照=同代码W1(341); 判活: 任一δ PR-AUC>=对照+0.02 且Top10%精确率不低于对照
import json, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
t0=time.time()
HOR=30
TGT='2203_LIC_1019B.PV'
TRAJ_CH=['2203_LIC_1019B.PV','2203_LIC_1008.MV','2203_FT_1037.PV']
OFFS=[-25,-20,-15,-10,-5,0]
K=100
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT].astype(np.float64)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
AT=np.where(aok&(split==0))[0].astype(np.int64)
AV=np.where(aok&(split==1))[0].astype(np.int64)
assert len(AV)==23793 and len(AT)==108586, f'锚数 {len(AT)}/{len(AV)}'
def truth_dy30(alist):
    return np.stack([pv[i+1:i+1+HOR] for i in alist]).mean(1)-pv[alist]
ty=truth_dy30(AV); tr_pool=truth_dy30(AT)
pred=np.load('/tmp/action_probe_mainpred.npy')
assert len(pred)==len(AV)
san=float(1-((pred-ty)**2).sum()/((ty-ty.mean())**2).sum())
assert abs(san-0.7586)<0.005, f'SANITY FAIL {san:.4f}'
half=len(AV)//2; V1=np.arange(0,half); V2=np.arange(half,len(AV))
# ---- 18维形状键(与v106_probe_traj_key.py逐字同口径) ----
def l2(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-8)
Xq=l2(np.load('/tmp/itfhq_val_enc512.npy').astype(np.float32))
Xm=l2(np.load('/tmp/itfhq_at_enc512.npy').astype(np.float32))
assert Xq.shape==(23793,512) and Xm.shape==(108586,512)
print(f'键建好 q={Xq.shape} m={Xm.shape} {time.time()-t0:.0f}s',flush=True)
# ---- AT记忆库检索(分块512防内存尖峰) ----
nb=np.empty((len(AV),K),dtype=np.int64)
for s in range(0,len(AV),256):
    e=min(s+512,len(AV))
    sim=Xq[s:e]@Xm.T
    nb[s:e]=np.argpartition(-sim,K,axis=1)[:,:K]
    del sim
print(f'检索完成 {time.time()-t0:.0f}s',flush=True)
# ---- 8邻域统计特征 ----
tt=tr_pool[nb]                       # (23793,100) 邻域已实现深度
R=np.empty((len(AV),8),dtype=np.float32)
for s in range(0,len(AV),256):
    e=min(s+512,len(AV))
    sim=Xq[s:e]@Xm.T
    simK=np.take_along_axis(sim,nb[s:e],axis=1)    # top-K相似度(512,100)
    w=np.exp((simK-simK.max(1,keepdims=True))/0.1) # 温度0.1位移softmax(预注册exp(sim/0.1)同族)
    ws=w/w.sum(1,keepdims=True)
    R[s:e,0]=tt[s:e].mean(1); R[s:e,1]=tt[s:e].std(1); R[s:e,2]=tt[s:e].min(1)
    R[s:e,3]=(tt[s:e]<0).mean(1)
    R[s:e,4]=np.sort(tt[s:e],1)[:,:10].mean(1)
    R[s:e,5]=simK.max(1)
    R[s:e,6]=(ws*tt[s:e]).sum(1)
    R[s:e,7]=np.median(tt[s:e],1)
    del sim,simK,w,ws
Frag=R.astype(np.float32)
print(f'邻域统计就绪 {time.time()-t0:.0f}s',flush=True)
# ---- Fh(与warn_train逐字同构) ----
from numpy.lib.stride_tricks import sliding_window_view
def build_feats(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=sliding_window_view(a,121)[np.asarray(alist)-120].astype(np.float32)
        last=w[:,-1]
        fs += [last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
Fpool=build_feats(AT); Fva=build_feats(AV)
fm,fs_=Fpool.mean(0),Fpool.std(0)+1e-6
Fva_z=((Fva-fm)/fs_).astype(np.float32); del Fpool
ACT=['2203_LIC_1019B.SV','2203_LIC_1019B.MV','2203_LIC_1019_SPLIT.MV1','2203_HIC_1019A.MV']
N=len(pv)
def npshift(a,k):
    out=np.empty_like(a); out[:k]=0; out[k:]=a[k:]-a[:-k]; return out
stepM=np.zeros((N,len(ACT)),dtype=np.float32)
for k,c in enumerate(ACT):
    x=f[c].astype(np.float64); d5=npshift(x,5)
    mad=float(np.median(np.abs(d5-np.median(d5)))); thr_c=3*1.4826*mad+1e-9
    stepM[:,k]=(np.abs(d5)>=thr_c).astype(np.float32)
any_step=stepM.sum(1)>0
e=(f[TGT]-f['2203_LIC_1019B.SV']).astype(np.float64)
mv=f['2203_LIC_1019B.MV'].astype(np.float64); d1mv=npshift(mv,1)
std_d1=float(np.std(d1mv)+1e-9); std_e=float(np.std(e)+1e-9)
nA=len(AV); micro=np.zeros((nA,8),dtype=np.float32)
asi=any_step.astype(int); cs=np.concatenate([[0],np.cumsum(asi)])
for j,i in enumerate(AV):
    i0=max(0,i-10); ew=e[i0:i]; mw=d1mv[i0:i]
    frz=int(((np.abs(mw)<0.1*std_d1)&(np.abs(ew)>0.5*std_e)).sum())
    w15=max(1,15); eww=e[max(0,i-w15):i]; mww=d1mv[max(0,i-w15):i]
    coh=0.0 if len(eww)<8 or np.std(mww)<1e-9 or np.std(eww)<1e-9 else float(np.corrcoef(mww,eww)[0,1])
    pos=np.nonzero(asi[max(0,i-120):i])[0]
    tsl=120 if len(pos)==0 else int(i-(max(0,i-120)+pos.max()))
    s15=int(cs[i]-cs[i-15]) if i>=15 else 0
    s30=int(cs[i]-cs[i-30]) if i>=30 else 0
    ker=[0.0,0.0,0.0]
    for k in range(len(ACT)):
        seg=stepM[max(0,i-60):i,k]; L=len(seg)
        ks=np.arange(1,L+1)[::-1]
        for ti,tau in enumerate((5,15,45)):
            ker[ti]+=float(np.sum(seg*np.exp(-ks/tau)))
    micro[j]=[frz,coh,tsl,s15,s30]+ker
micro=(micro-micro[:half].mean(0))/(micro[:half].std(0)+1e-6)
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
yh=Ridge(alpha=1.0).fit(Fva_z[V1],pred[V1]-ty[V1])
Fh=np.hstack([Fva_z,micro,pred[:,None],yh.predict(Fva_z)[:,None],(np.maximum(pv[AV],0)/100)[:,None]])
FhR=np.hstack([Fh,Frag])
print(f'Fh={Fh.shape} FhR={FhR.shape} {time.time()-t0:.0f}s',flush=True)
def sw_bal(y):
    n=len(y); c=np.bincount(y.astype(int))
    return np.where(y==1, n/(2*c[1]), n/(2*c[0]))
def make_label(delta):
    cross=np.zeros(nA,dtype=bool); lead=np.full(nA,np.nan)
    for j,i in enumerate(AV):
        path=pv[i+1:i+1+HOR]-pv[i]
        w=np.nonzero(path<=-delta)[0]
        if len(w): cross[j]=True; lead[j]=w[0]+1
    return cross,lead
def evalclf(X,delta,cross,lead,frag_imp=False):
    clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,random_state=0)
    clf.fit(X[V1],cross[V1],sample_weight=sw_bal(cross[V1]))
    p=clf.predict_proba(X[V2])[:,1]
    y=cross[V2]; ld=lead[V2]
    prauc=float(average_precision_score(y,p))
    m=np.argsort(-p)[:max(1,int(0.10*len(p)))]
    prec=float(y[m].mean()); rec=float(y[m].sum()/max(1,y.sum()))
    leadmed=float(np.nanmedian(ld[m]))
    imp=None
    if frag_imp:  # 副报(冻结): 8个检索特征列的val侧置换重要度(ΔPR-AUC, 置乱后掉得越多越重要)
        imp={}
        for j in range(8):
            Xp=X.copy(); col=341+j
            Xp[V2,col]=np.random.permutation(Xp[V2,col])
            pj=clf.predict_proba(Xp[V2])[:,1]
            imp[f'frag{j}']=round(prauc-float(average_precision_score(cross[V2],pj)),4)
    return prauc,prec,rec,leadmed,p,imp
res={'sanity_r2':san,'arms':{}}
for delta in (0.15,0.22,0.30):
    cross,lead=make_label(delta)
    pa,pr,rc,lm,_,_=evalclf(Fh,delta,cross,lead)
    pa2,pr2,rc2,lm2,p2,imp=evalclf(FhR,delta,cross,lead,frag_imp=True)
    gain=pa2-pa
    res['arms'][str(delta)]={'W1_prauc':pa,'W1_top10_prec':pr,'RAGW_prauc':pa2,'RAGW_top10_prec':pr2,
        'RAGW_top10_rec':rc2,'lead_med':lm2,'prauc_gain':gain,
        'frag_importance':imp,'all_gain_pos':bool(all(g>=0 for g in [res['arms'].get(str(d),{}).get('prauc_gain',0) for d in ('0.15','0.22','0.30')]))}
    print(f"δ={delta}: W1 PR-AUC {pa:.3f}/Top10%精确{pr:.3f}  RAG-W PR-AUC {pa2:.3f}/精确{pr2:.3f}  增益{gain:+.3f}  召回{rc2:.3f} 提前{lm2:.0f}min  {time.time()-t0:.0f}s",flush=True)
    print(f"   检索特征置换重要度(ΔPR-AUC): {imp}",flush=True)
gains=[v['prauc_gain'] for v in res['arms'].values()]
alive=(max(gains)>=0.02) and all(res['arms'][d]['RAGW_top10_prec']>=res['arms'][d]['W1_top10_prec']-1e-9 for d in ('0.15','0.22','0.3'))
res['verdict']='ALIVE' if alive else 'DEAD'
print('判决:',res['verdict'],'(判活=任一δ增益≥+0.02且Top10%精确率三δ不低于对照)')
json.dump(res,open('/Users/c/v106_github/docs/analysis/rag_warn_v2.json','w'),indent=1)
print('落盘 rag_warn_v2.json')
