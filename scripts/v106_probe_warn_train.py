# v106_probe_warn_train.py (12/07): 越限预警训练级 W1(HGB)/W2(线性对照)/W3(512维表征)
# 判据(冻结): docs/audit/预注册_越限预警训练级_1207.md
#   标签 cross_δ = min(pv[i+1..i+30]-pv[i]) <= -δ, δ∈{0.15,0.22,0.30}
#   系统活(逐δ,主臂W1): PR-AUC>=2x标签率 且 存在预算点 精确率>=0.6 ∧ 召回率>=0.25 ∧ 提前中位>=10min
#   主张判据: W1-W2 PR-AUC>=+0.02 -> 非线性表征必要; W3-W1>=+0.02 -> 512维表征有增量
# 披露: 探针v106_probe_warn_ops.py的衰减核3维因stub(*0)恒为0,本脚本修复为真实stepM衰减核(方向=更多信息,台账披露)
import json, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
HOR=30
TGT='2203_LIC_1019B.PV'
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT].astype(np.float64)
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0)
assert len(AV)==23793, f'val锚{len(AV)}'
ty=np.stack([pv[i+1:i+1+HOR] for i in AV]).mean(1)-pv[AV]
from numpy.lib.stride_tricks import sliding_window_view
def build_feats(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=sliding_window_view(a,121)[alist-120].astype(np.float32)
        last=w[:,-1]
        fs += [last,(w[:,-1]-w[:,-16])/15,(w[:,-1]-w[:,-31])/30,(w[:,-1]-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
Fpool=build_feats(AT); Fva=build_feats(AV)
fm,fs_=Fpool.mean(0),Fpool.std(0)+1e-6
Fva=((Fva-fm)/fs_).astype(np.float32); del Fpool
pred=np.load('/tmp/action_probe_mainpred.npy')
assert len(pred)==len(AV)
san=float(1-((pred-ty)**2).sum()/((ty-ty.mean())**2).sum())
assert abs(san-0.7586)<0.005, f'SANITY FAIL {san:.4f}'
half=len(AV)//2; V1=np.arange(0,half); V2=np.arange(half,len(AV))
# ---- 微结构8维(修复stub: 衰减核用真实stepM) ----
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
    w=max(1,15); eww=e[max(0,i-w):i]; mww=d1mv[max(0,i-w):i]
    coh=0.0 if len(eww)<8 or np.std(mww)<1e-9 or np.std(eww)<1e-9 else float(np.corrcoef(mww,eww)[0,1])
    pos=np.nonzero(asi[max(0,i-120):i])[0]
    tsl=120 if len(pos)==0 else int(i-(max(0,i-120)+pos.max()))
    s15=int(cs[i]-cs[i-15]) if i>=15 else 0
    s30=int(cs[i]-cs[i-30]) if i>=30 else 0
    ker=[0.0,0.0,0.0]
    for k in range(len(ACT)):
        seg=stepM[max(0,i-60):i,k]; L=len(seg)   # 修复stub: 真实阶跃指示过衰减核
        ks=np.arange(1,L+1)[::-1]
        for ti,tau in enumerate((5,15,45)):
            ker[ti]+=float(np.sum(seg*np.exp(-ks/tau)))
    micro[j]=[frz,coh,tsl,s15,s30]+ker
micro=(micro-micro[:half].mean(0))/(micro[:half].std(0)+1e-6)   # V1统计
from sklearn.linear_model import Ridge,LogisticRegression
yh=Ridge(alpha=1.0).fit(Fva[V1],pred[V1]-ty[V1])
Fh=np.hstack([Fva,micro,pred[:,None],yh.predict(Fva)[:,None],(np.maximum(pv[AV],0)/100)[:,None]])
rep=np.load('/tmp/itfhq_val_enc512.npy')
assert rep.shape==(23793,512)
rm,rs=rep[V1].mean(0),rep[V1].std(0)+1e-6   # V1统计
Fh3=np.hstack([Fh,(rep-rm)/rs])
print(f'特征就绪 Fh={Fh.shape} Fh3={Fh3.shape} {time.time()-t0:.0f}s',flush=True)
# ---- 标签 ----
def make_label(delta):
    cross=np.zeros(nA,dtype=bool); lead=np.full(nA,np.nan)
    for j,i in enumerate(AV):
        path=pv[i+1:i+1+HOR]-pv[i]
        w=np.nonzero(path<=-delta)[0]
        if len(w): cross[j]=True; lead[j]=w[0]+1
    return cross,lead
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
def sw_bal(y):
    n=len(y); c=np.bincount(y.astype(int))
    w=np.where(y==1, n/(2*c[1]), n/(2*c[0])); return w
def eval_arm(name,clf,X,delta,cross,lead,balanced=False):
    sw=sw_bal(cross[V1]) if balanced else None
    clf.fit(X[V1],cross[V1],sample_weight=sw)
    p=clf.predict_proba(X[V2])[:,1] if hasattr(clf,'predict_proba') else clf.decision_function(X[V2])
    y=cross[V2]; ld=lead[V2]
    prauc=float(average_precision_score(y,p)); rocauc=float(roc_auc_score(y,p))
    out={'arm':name,'delta':delta,'label_rate':float(y.mean()),'pr_auc':prauc,'roc_auc':rocauc,'n_alarm_total':int(y.sum())}
    budget_pts=[]
    for frac in (0.05,0.10,0.15):
        m=np.argsort(-p)[:max(1,int(frac*len(p)))]
        tp=int(y[m].sum()); prec=tp/len(m); rec=tp/max(1,int(y.sum()))
        budget_pts.append({'budget':frac,'prec':float(prec),'rec':float(rec),'lead_med':float(np.nanmedian(ld[m])) if len(m) else None})
    out['budgets']=budget_pts
    for pt in (0.6,0.7,0.8):
        order=np.argsort(-p); ys=y[order]
        tp=np.cumsum(ys); k=np.arange(1,len(ys)+1)
        prec_k=tp/k
        idx=np.nonzero((prec_k>=pt)&ys)[0]
        out[f'rec@prec{pt}']=float(tp[idx.max()]/y.sum()) if len(idx) else 0.0
    return out,p
res={'sanity_r2':san,'arms':[],'criteria':{}}
best_by_delta={}
for delta in (0.15,0.22,0.30):
    cross,lead=make_label(delta)
    for name,X,clf in (('W1_hgb',Fh3[:,:-512],HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,random_state=0)),
                       ('W2_lr',Fh3[:,:-512],LogisticRegression(max_iter=500,C=1.0)),
                       ('W3_hgb_rep',Fh3,HistGradientBoostingClassifier(max_iter=300,learning_rate=0.1,random_state=0))):
        if name=='W2_lr':
            clf.set_params(class_weight='balanced')
            r,_=eval_arm(name,clf,X,delta,cross,lead)
        else:
            r,_=eval_arm(name,clf,X,delta,cross,lead,balanced=True)
        res['arms'].append(r)
        print(f"δ={delta} {name}: 标签率{r['label_rate']:.1%} PR-AUC {r['pr_auc']:.3f} ROC-AUC {r['roc_auc']:.3f} Top10%精确率{[b['prec'] for b in r['budgets'] if b['budget']==0.10][0]:.3f} 提前中位{[b['lead_med'] for b in r['budgets'] if b['budget']==0.10][0]:.0f}min {time.time()-t0:.0f}s",flush=True)
    d=res['arms'][-3:]
    w1=[a for a in d if a['arm']=='W1_hgb'][0]; w2=[a for a in d if a['arm']=='W2_lr'][0]; w3=[a for a in d if a['arm']=='W3_hgb_rep'][0]
    sys_ok = (w1['pr_auc']>=2*w1['label_rate']) and any(b['prec']>=0.6 and b['rec']>=0.25 and b['lead_med'] and b['lead_med']>=10 for b in w1['budgets'])
    claim_nl = w1['pr_auc']-w2['pr_auc']>=0.02
    claim_rep = w3['pr_auc']-w1['pr_auc']>=0.02
    res['criteria'][delta]={'system_alive_W1':bool(sys_ok),'W1-W2':round(w1['pr_auc']-w2['pr_auc'],4),'claim_nonlinear':bool(claim_nl),
                            'W3-W1':round(w3['pr_auc']-w1['pr_auc'],4),'claim_rep512':bool(claim_rep)}
    print(f"δ={delta} 判据: 系统活(W1)={sys_ok}  非线性主张={claim_nl}(Δ{w1['pr_auc']-w2['pr_auc']:+.3f})  表征增量主张={claim_rep}(Δ{w3['pr_auc']-w1['pr_auc']:+.3f})",flush=True)
alive=[d for d,v in res['criteria'].items() if v['system_alive_W1']]
verdict=f'SYSTEM ALIVE at δ∈{alive}' if alive else 'DEAD(三δ全挂)'
res['verdict']=verdict
print('判决:',verdict)
json.dump(res,open('/Users/c/v106_github/docs/analysis/warn_train_level.json','w'),indent=1)
print('落盘 warn_train_level.json')
