import numpy as np, time, gc
t0=time.time()
from numpy.lib.stride_tricks import sliding_window_view as _swv
from sklearn.linear_model import Ridge as _Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
f=np.load('/tmp/v106_run4_data.npz')
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f['2203_LIC_1019B.PV'].astype(np.float64)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
def _tgt(alist):
    ia=np.asarray(alist)[:,None]+np.arange(1,31)[None,:]
    return (pv[ia]-pv[np.asarray(alist)][:,None]).mean(1)
def sh_(a,k): return np.concatenate([np.full(k,a[0]),a[:-k]]) if k>0 else a
def rl_(a,k):
    c_=np.cumsum(np.concatenate([[0.0],a])); ii_=np.arange(len(a)); o_=np.empty_like(a)
    fu_=ii_>=k-1; o_[fu_]=c_[ii_[fu_]+1]-c_[ii_[fu_]+1-k]; o_[~fu_]=c_[ii_[~fu_]+1]/(ii_[~fu_]+1); return o_/k
def _r10f(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=_swv(a,121)[alist-120].astype(np.float32); last=w[:,-1]
        fs+=[last,(last-w[:,-6])/5,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,(w[:,-16:]).mean(1),w[:,-31:].mean(1),w[:,-61:].mean(1),(last-w[:,-16])/15,(last-w[:,-31])/30]
        del w
    return np.stack(fs,axis=1)
def _a126(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=_swv(a,121)[alist-120].astype(np.float32); last=w[:,-1]
        fs+=[last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
Dd_=2.3; h_=np.clip(pv,0.5,100)/100*Dd_
ch_=2*np.sqrt(np.clip(h_*(Dd_-h_),1e-6,None))
dp_=np.diff(pv,prepend=pv[0]); u_=dp_*np.concatenate([[ch_[0]],ch_[:-1]])
mv_=f['2203_LIC_1019B.MV'].astype(np.float64); hi_=f['2203_HIC_1019A.MV'].astype(np.float64)
dv_=f['2203_LIC_1019B.DEV'].astype(np.float64)
def _grp(alist,with_hi=True):
    ps=[sh_(u_,1)[alist],sh_(u_,2)[alist],sh_(u_,3)[alist],sh_(u_,5)[alist],sh_(u_,10)[alist],rl_(u_,15)[alist],rl_(u_,30)[alist],rl_(u_,60)[alist],(sh_(u_,1)-sh_(u_,30))[alist]/30,rl_(dp_,30)[alist]]
    for v_ in ((mv_,hi_) if with_hi else (mv_,)):
        ps+=[sh_(v_,1)[alist],sh_(v_,15)[alist],sh_(v_,30)[alist],sh_(v_,60)[alist],rl_(v_,30)[alist],(sh_(v_,1)-sh_(v_,30))[alist]/30]
    ps+=[sh_(dv_,1)[alist],rl_(dv_,5)[alist],rl_(dv_,15)[alist],rl_(dv_,30)[alist],(sh_(dv_,1)-sh_(dv_,15))[alist]/15,(sh_(dv_,1)-sh_(dv_,30))[alist]/30]
    return np.stack(ps,1)
pv64=pv.astype(np.float64)
def _slf(alist):
    fs=[]
    for wnd in (5,10,15,30,60,120):
        k=np.arange(wnd,dtype=np.float64); k0=k-k.mean(); den=(k0**2).sum()
        sw=_swv(pv64,wnd)[alist-wnd+1].astype(np.float64)
        fs.append((sw*k0[None,:]).sum(1)/den)
    return np.stack(fs,axis=1)
def _specfeat(alist):
    W=_swv(pv64,120)[np.asarray(alist)-119]
    W=W-W.mean(1,keepdims=True)
    F=np.abs(np.fft.rfft(W,axis=1))
    kk=np.arange(1,F.shape[1]+1); per=120.0/kk
    edges=[2,4,8,15,30,60,120,720]
    feats=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(per>=lo)&(per<hi)
        feats.append(np.log1p((F[:,m]**2).sum(1)) if m.any() else np.zeros(F.shape[0]))
    return np.stack(feats,1)
W6=[_a126(x) for x in (AT,AV,A)]; G=[_grp(x) for x in (AT,AV,A)]; GH=[_grp(x,False) for x in (AT,AV,A)]
S=[_slf(x) for x in (AT,AV,A)]; P=[_specfeat(x) for x in (AT,AV,A)]
R=[_r10f(x) for x in (AT,AV,A)]
print(f'feats {time.time()-t0:.0f}s',flush=True)
m=[_tgt(x) for x in (AT,AV,A)]
rm_,rs_=R[0].mean(0),R[0].std(0)+1e-12
Fz=np.concatenate([((x-rm_)/rs_) for x in R],0)
gm,gs=G[0].mean(0),G[0].std(0)+1e-12
Gz=np.concatenate([((x-gm)/gs) for x in G],0)
Xall=np.concatenate([Fz,Gz],1)
tb_=(-9,None,None)
for al_ in (1,3,10,30):
    r_=_Ridge(alpha=al_).fit(Xall[:len(AT)],m[0])
    p_=r_.predict(Xall[len(AT):len(AT)+len(AV)])
    tv_=float(1-((p_-m[1])**2).sum()/((m[1]-m[1].mean())**2).sum())
    if tv_>tb_[0]: tb_=(tv_,r_,al_)
tep=tb_[1].predict(Xall); print(f'teacher val={tb_[0]:.7f}',flush=True)
off=[0,len(AT),len(AT)+len(AV)]
rtr=m[0]-tep[off[0]:off[0]+len(AT)]; rva=m[1]-tep[off[1]:off[1]+len(AV)]; rte=m[2]-tep[off[2]:off[2]+len(A)]
def r2(p,t): return float(1-((p-t)**2).sum()/((t-t.mean())**2).sum())
def zscore(blocks):
    X=[np.concatenate([b[i] for b in blocks],1) for i in range(3)]
    m0,s0=X[0].mean(0),X[0].std(0)+1e-9
    return [ ((x-m0)/s0).astype(np.float32) for x in X ]
SET={'STUD':[W6,G,S,P],'STUD_H(noHi)':[W6,GH,S,P]}
for nm,key in (('STUD','STUD'),('STUD_H','STUD_H(noHi)')):
    seeds=(0,1,2) if nm=='STUD' else (0,)
    X=zscore(SET[key])
    for sd in seeds:
        h=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.06,max_leaf_nodes=31,l2_regularization=1.0,random_state=sd)
        h.fit(X[0],rtr)
        pva=h.predict(X[1]); pte=h.predict(X[2])
        vn=r2(tep[off[1]:off[1]+len(AV)]+pva,m[1]); tn=r2(tep[off[2]:off[2]+len(A)]+pte,m[2])
        print(f'{nm} seed{sd}: val gain {vn-0.7282815:+.4f} test gain {tn-0.7272717 if False else tn-r2(tep[off[2]:off[2]+len(A)],m[2]):+.4f} | total val {vn:.4f} test {tn:.4f}',flush=True)
        if nm=='STUD' and sd==1:
            np.save('/tmp/audit_v106/pva_stud_s1.npy',pva)
print(f'DONE {time.time()-t0:.0f}s',flush=True)
