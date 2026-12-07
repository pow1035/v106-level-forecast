# v106_probe_teachfam.py (12/07): 教师729特征族消融(判据: 预注册_教师特征族消融_1207.md, 论文问3素材, val-only零test)
# 基座=baseline_baselines/diag_ridge_r729r_mac.py逐字管线(命名列构造,族掩码按构造精确)
# sanity: 完整729重拟合 val R2=0.7416205±0.002(教师出生值)
import json, os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
t0=time.time()
D5b=np.load('/Users/c/v106_github/data/run5b_data.npz',allow_pickle=True)
_D1=np.load('/Users/c/v106_github/data/v106_run1_data.npz',allow_pickle=True)
_D3=np.load('/Users/c/v106_github/data/v106_run3_data.npz',allow_pickle=True)
cols1=[str(c) for c in _D1['cols']]; cols3=[str(c) for c in _D3['cols']]
cols5=[str(c) for c in D5b['cols']]
pv=D5b['2203_LIC_1019B.PV'].astype(np.float64)
split=D5b['split_i']; run=D5b['run']; aok=D5b['aok']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp):
    return np.where(aok&(split==sp))[0].astype(np.int64)
AT=anchors_of(0); AV=anchors_of(1)
ntr,nva=len(AT),len(AV)
newc=[c for c in cols5 if c not in set(cols3)]
print(f'锚 tr/va={ntr}/{nva} cols1={len(cols1)} cols3={len(cols3)} newc={len(newc)}',flush=True)
HOR=30
def mt_of(alist):
    a=np.asarray(alist)
    return (pv[a[:,None]+np.arange(1,HOR+1)[None,:]]-pv[a][:,None]).mean(1)
mt_tr,mt_va=mt_of(AT),mt_of(AV)
NAMES=[]; BLOCKS=[]
def add_block(names,arr):
    NAMES.extend(names); BLOCKS.append(arr)
# ---- F126: run1核心21通道×6窗统计 ----
def win6(chans,prefix,alist):
    fs=[]; nm=[]
    for c in chans:
        a=D5b[c].astype(np.float32)
        w=sliding_window_view(a,121)[np.asarray(alist)-120].astype(np.float32)
        last=w[:,-1]
        fs+=[last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        nm+=[f'{prefix}:{c}:last',f'{prefix}:{c}:d15',f'{prefix}:{c}:d30',f'{prefix}:{c}:d60',f'{prefix}:{c}:m30',f'{prefix}:{c}:s30']
        del w
    return nm,np.stack(fs,1)
nm126,F126va=win6(cols1,'f126',AT); nm126b,F126vb=win6(cols1,'f126',AV)
nm78,F78va=win6(newc,'f78',AT); nm78b,F78vb=win6(newc,'f78',AV)
# ---- F526 全时轴构造(逐字birth管线, 命名列) ----
pv3=D5b[cols3[0]].astype(np.float64)
e_mv=D5b['2203_LIC_1019B.MV'].astype(np.float64); e_sv=D5b['2203_LIC_1019B.SV'].astype(np.float64)
e_hica=D5b['2203_HIC_1019A.MV'].astype(np.float64); e_dev=D5b['2203_LIC_1019B.DEV'].astype(np.float64)
e_ft=D5b['2203_FT_1040.PV'].astype(np.float64); e_fi=D5b['2203_FIC_1009.PV'].astype(np.float64)
Dd=2.3; h=np.clip(pv3,0.5,100)/100*Dd; ch_=2*np.sqrt(np.clip(h*(Dd-h),1e-6,None))
dp=np.diff(pv3,prepend=pv3[0]); u=dp*np.concatenate([[ch_[0]],ch_[:-1]])
def shift(a,k):
    return a.copy() if k==0 else np.concatenate([np.full(k,a[0]),a[:-k]])
def roll(a,k):
    c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a))
    o=np.empty(len(a)); fu=ii>=k-1
    o[fu]=(c[ii[fu]+1]-c[ii[fu]+1-k])/k; o[~fu]=c[ii[~fu]+1]/(ii[~fu]+1)/k
    return o
from scipy.signal import lfilter
def ema(a,k):
    a_=1.0/k
    return lfilter([a_],[1,-(1-a_)],a)
Xm=np.stack([D5b[c].astype(np.float64) for c in cols3],1)
f0_names=[]; f0_cols=[]
for j,c in enumerate(cols3):
    for g,nm in ([Xm[:,j],'level'],[shift(Xm[:,j],5),'sh5'],[shift(Xm[:,j],15),'sh15'],[shift(Xm[:,j],30),'sh30'],
                 [shift(Xm[:,j],60),'sh60'],[roll(Xm[:,j],15),'r15'],[roll(Xm[:,j],30),'r30'],[roll(Xm[:,j],60),'r60'],
                 [(Xm[:,j]-shift(Xm[:,j],15))/15,'sl15'],[(Xm[:,j]-shift(Xm[:,j],30))/30,'sl30']):
        f0_names.append(f'f0:{c}:{nm}'); f0_cols.append(g)
F0=np.stack(f0_cols,1)
g_names=[]; g_cols=[]
for v,vn in ((u,'u'),):
    for g,nm in ([shift(v,1),'sh1'],[shift(v,2),'sh2'],[shift(v,3),'sh3'],[shift(v,5),'sh5'],[shift(v,10),'sh10'],
                 [roll(v,15),'r15'],[roll(v,30),'r30'],[roll(v,60),'r60'],[(shift(v,1)-shift(v,30))/30,'sl1_30'],[roll(dp,30),'rdp30']):
        g_names.append(f'g:{vn}:{nm}'); g_cols.append(g)
for v,vn in ((e_mv,'mv'),(e_hica,'hica')):
    for g,nm in ([shift(v,1),'sh1'],[shift(v,15),'sh15'],[shift(v,30),'sh30'],[shift(v,60),'sh60'],[roll(v,30),'r30'],[(shift(v,1)-shift(v,30))/30,'sl1_30']):
        g_names.append(f'g:{vn}:{nm}'); g_cols.append(g)
for g,nm in ([shift(e_dev,1),'dev_sh1'],[roll(e_dev,5),'dev_r5'],[roll(e_dev,15),'dev_r15'],[roll(e_dev,30),'dev_r30'],
             [(shift(e_dev,1)-shift(e_dev,15))/15,'dev_sl1_15'],[(shift(e_dev,1)-shift(e_dev,30))/30,'dev_sl1_30']):
    g_names.append(f'g:{nm}'); g_cols.append(g)
G=np.stack(g_cols,1)
sat=np.clip(e_mv,0.0,100.0)/100.0
e1_names=[]; e1_cols=[]
for v,vn in ((pv3,'pv'),(e_dev,'dev'),(u,'u'),(e_mv,'mv')):
    for g,nm in ([roll(v,120),'r120'],[roll(v,240),'r240'],[(v-shift(v,60))/60,'sl60'],[(v-shift(v,120))/120,'sl120']):
        e1_names.append(f'e1:{vn}:{nm}'); e1_cols.append(g)
for v,vn in ((pv3,'pv'),(e_dev,'dev'),(u,'u')):
    for k in (10,30,60,120):
        e1_names.append(f'e1:{vn}:ema{k}'); e1_cols.append(ema(v,k))
sat_terms=[(sat,'sat'),(roll(sat,15),'sat_r15'),(roll(sat,60),'sat_r60'),(u*sat,'u_sat'),(u*(1-sat),'u_1msat'),
           (e_dev*sat,'dev_sat'),(e_dev*np.abs(e_dev)/10,'dev_abs2'),(u*np.abs(u)/10,'u_abs2'),
           (roll(np.abs(e_dev),15),'absdev_r15'),(roll(np.abs(u),30),'absu_r30'),(e_dev*e_dev/10,'dev_sq')]
for g,nm in sat_terms:
    e1_names.append(f'e1:{nm}'); e1_cols.append(g)
E1=np.stack(e1_cols,1)
e2_names=[]; e2_cols=[]
for v,vn in ((pv3,'pv'),(e_dev,'dev'),(u,'u'),(e_mv,'mv')):
    for g,nm in ([roll(v,360),'r360'],[roll(v,720),'r720'],[(v-shift(v,240))/240,'sl240']):
        e2_names.append(f'e2:{vn}:{nm}'); e2_cols.append(g)
for v,vn in ((pv3,'pv'),(e_dev,'dev'),(u,'u')):
    for k in (5,90,240):
        e2_names.append(f'e2:{vn}:ema{k}'); e2_cols.append(ema(v,k))
e2_extras=[(ema(e_sv,30),'sv_ema30'),(roll(e_sv,60),'sv_r60'),(roll(e_sv,240),'sv_r240'),(roll(e_sv,720),'sv_r720'),
           (ema(e_ft,30),'ft_ema30'),(roll(e_ft,240),'ft_r240'),(ema(e_fi,30),'fi_ema30'),(roll(e_fi,60),'fi_r60'),
           (e_dev*roll(e_dev,30),'dev_devr30'),(u*e_dev,'u_dev'),(sat*e_dev,'sat_dev'),(roll(u,5),'u_r5'),(roll(u,90),'u_r90'),(roll(u,180),'u_r180'),
           (roll(e_dev*sat,30),'devsat_r30'),(roll(u*sat,60),'usat_r60'),((sat-roll(sat,60))/60,'sat_sl60')]
for g,nm in e2_extras:
    e2_names.append(f'e2:{nm}'); e2_cols.append(g)
E2=np.stack(e2_cols,1)
print(f'块维: F0={F0.shape[1]} G={G.shape[1]} E1={E1.shape[1]} E2={E2.shape[1]}  {time.time()-t0:.0f}s',flush=True)
Xtr=np.concatenate([F126va,F0[AT],G[AT],E1[AT],E2[AT],F78va],1).astype(np.float64)
Xva=np.concatenate([F126vb,F0[AV],G[AV],E1[AV],E2[AV],F78vb],1).astype(np.float64)
all_names=nm126+f0_names+g_names+e1_names+e2_names+nm78
assert Xtr.shape[1]==len(all_names), f'名字数{len(all_names)}!=列数{Xtr.shape[1]}'
zm,zs=Xtr.mean(0),Xtr.std(0)+1e-12
Xz_tr=(Xtr-zm)/zs; Xz_va=(Xva-zm)/zs
del Xtr,Xva,F0,G,E1,E2
ALPHAS=(1,3,10,30,100,300,1000)
def fit_val(mask,tag):
    Xt=Xz_tr[:,mask]; Xv=Xz_va[:,mask]
    best=(-9,None,None)
    for al in ALPHAS:
        r=Ridge(alpha=al).fit(Xt,mt_tr)
        p=r.predict(Xv)
        tv=float(1-((p-mt_va)**2).sum()/((mt_va-mt_va.mean())**2).sum())
        if tv>best[0]: best=(tv,al,p)
    return best
full_mask=np.ones(len(all_names),dtype=bool)
tv_full,al_full,_=fit_val(full_mask,'full')
print(f'full: dim={Xz_tr.shape[1]} alpha={al_full} val={tv_full:.6f}',flush=True)
assert abs(tv_full-0.7416205)<0.002, f'SANITY FAIL: full729 val={tv_full:.6f} != 0.7416205±0.002'
res={'full':{'dim':int(Xz_tr.shape[1]),'alpha':al_full,'val':tv_full},'arms':{}}
S=lambda pref:[i for i,n in enumerate(all_names) if n.startswith(pref)]
fam_ema={i for i,n in enumerate(all_names) if ':ema' in n}
fam_sat={i for i,n in enumerate(all_names) if any(k in n for k in ('sat','abs2','absu','absdev','dev_sq'))}
fam_long={i for i,n in enumerate(all_names) if any(k in n for k in (':r120',':r240',':r360',':r720','sv_r240','sv_r720','ft_r240','u_r180'))}
ARMS={'-F126':set(S('f126:')),'-F0':set(S('f0:')),'-G':set(S('g:')),'-E1':set(S('e1:')),'-E2':set(S('e2:')),'-F78':set(S('f78:')),
      '-EMA':fam_ema,'-SAT':fam_sat,'-LONGWIN':fam_long}
for tag,drop in ARMS.items():
    mask=np.ones(len(all_names),dtype=bool); mask[list(drop)]=False
    tv,al,_=fit_val(mask,tag)
    res['arms'][tag]={'dim':int(mask.sum()),'dropped':len(drop),'alpha':al,'val':tv,'delta':tv-tv_full}
    print(f'{tag}: dim={mask.sum()} alpha={al} val={tv:.6f} Δ={tv-tv_full:+.4f}  {time.time()-t0:.0f}s',flush=True)
order=sorted(res['arms'].items(),key=lambda kv:kv[1]['delta'])
print('边际贡献排序(最承重在前):')
for tag,v in order: print(f"  {tag}: Δ={v['delta']:+.4f}")
json.dump(res,open('/Users/c/v106_github/docs/analysis/teachfam_ablation.json','w'),indent=1)
print('落盘 teachfam_ablation.json')
