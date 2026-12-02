#!/usr/bin/env python
# 残差天花板探针 (复读机病因判决): 用最强特征组直接回归 真值mt−教师tep, 看残差方差可解释多少
# 判决规则(预注册,先于数字):
#   A(复读=最优/信息墙):   val 总R²增益 <+0.005
#   B弱(轻度欠拟合):       +0.005 ~ +0.02
#   B强(学生偷懒实锤):     > +0.02
# 纪律: 教师须与训练器逐位同款(alpha sweep val选); 特征train-only z-score; test单发=诊断口径不入主表
import numpy as np, time, os, json
t0=time.time()
DATA='/tmp/v106_run4_data.npz'
TGT='2203_LIC_1019B.PV'; HOR=30; LOOK=120
f=np.load(DATA)
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT].astype(np.float64)
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
Z=np.stack([(f[c].astype(np.float64)-st[c]['mean'])/st[c]['std'] for c in cols],axis=1).astype(np.float32)
mu,sd=st[TGT]['mean'],st[TGT]['std']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
def _tgt(alist):
    ia=np.asarray(alist)[:,None]+np.arange(1,HOR+1)[None,:]
    return (pv[ia]-pv[np.asarray(alist)][:,None]).mean(1)
def sh_(a,k): return np.concatenate([np.full(k,a[0]),a[:-k]]) if k>0 else a
def rl_(a,k):
    c_=np.cumsum(np.concatenate([[0.0],a])); ii_=np.arange(len(a)); o_=np.empty_like(a)
    fu_=ii_>=k-1; o_[fu_]=c_[ii_[fu_]+1]-c_[ii_[fu_]+1-k]; o_[~fu_]=c_[ii_[~fu_]+1]/(ii_[~fu_]+1); return o_/k
from numpy.lib.stride_tricks import sliding_window_view as _swv
# ---- R10 特征 (RICH10 同款: 10列×52通道) ----
def _r10f(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=_swv(a,121)[alist-120].astype(np.float32); last=w[:,-1]
        fs+=[last,(last-w[:,-6])/5,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,(w[:,-16:]).mean(1),w[:,-31:].mean(1),w[:,-61:].mean(1),(last-w[:,-16])/15,(last-w[:,-31])/30]
        del w
    return np.stack(fs,axis=1)
# ---- 机理组 G (TEACH 同款) ----
Dd_=2.3; h_=np.clip(pv,0.5,100)/100*Dd_
ch_=2*np.sqrt(np.clip(h_*(Dd_-h_),1e-6,None))
dp_=np.diff(pv,prepend=pv[0]); u_=dp_*np.concatenate([[ch_[0]],ch_[:-1]])
mv_=f['2203_LIC_1019B.MV'].astype(np.float64); hi_=f['2203_HIC_1019A.MV'].astype(np.float64)
dv_=f['2203_LIC_1019B.DEV'].astype(np.float64)
def _grp(alist):
    ps=[sh_(u_,1)[alist],sh_(u_,2)[alist],sh_(u_,3)[alist],sh_(u_,5)[alist],sh_(u_,10)[alist],rl_(u_,15)[alist],rl_(u_,30)[alist],rl_(u_,60)[alist],(sh_(u_,1)-sh_(u_,30))[alist]/30,rl_(dp_,30)[alist]]
    for v_ in (mv_,hi_):
        ps+=[sh_(v_,1)[alist],sh_(v_,15)[alist],sh_(v_,30)[alist],sh_(v_,60)[alist],rl_(v_,30)[alist],(sh_(v_,1)-sh_(v_,30))[alist]/30]
    ps+=[sh_(dv_,1)[alist],rl_(dv_,5)[alist],rl_(dv_,15)[alist],rl_(dv_,30)[alist],(sh_(dv_,1)-sh_(dv_,15))[alist]/15,(sh_(dv_,1)-sh_(dv_,30))[alist]/30]
    return np.stack(ps,1)
# ---- LSQ 斜率 6 维 (SLOPE 同款) ----
pv64=pv.astype(np.float64)
def _slf(alist):
    fs=[]
    for wnd in (5,10,15,30,60,120):
        k=np.arange(wnd,dtype=np.float64); k0=k-k.mean(); den=(k0**2).sum()
        sw=_swv(pv64,wnd)[alist-wnd+1].astype(np.float64)
        fs.append((sw*k0[None,:]).sum(1)/den)
    return np.stack(fs,axis=1)
# ---- 频谱 8 维 (SPEC 同款) ----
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
print('特征构建中...',flush=True)
Rtr,Rva,Rte=_r10f(AT),_r10f(AV),_r10f(A)
Gtr,Gva,Gte=_grp(AT),_grp(AV),_grp(A)
Str_,Sva_,Ste_=_slf(AT),_slf(AV),_slf(A)
Ptr_,Pva_,Pte_=_specfeat(AT),_specfeat(AV),_specfeat(A)
# ---- 检索 32 维 (v2 cache: 加权路径30+质量1+死行1) ----
mc=np.load('/tmp/v106_newresearch/slope_run/mret_cache.npz')
_pos=-np.ones(len(pv),np.int64); _pos[mc['roworder']]=np.arange(len(mc['roworder']))
rAT,rAV,rTe=_pos[AT],_pos[AV],_pos[A]
def _ret(w):
    P=mc['nb_path']; mw=mc['nb_w']
    return np.concatenate([(mw[w,:,None]*P[w]).sum(1),mw[w].sum(1,keepdims=True),(mw[w].sum(1,keepdims=True)==0).astype(np.float32)],1).astype(np.float32)
Qtr,Qva,Qte=_ret(rAT),_ret(rAV),_ret(rTe)
print(f'特征齐 R{Rtr.shape[1]} G{Gtr.shape[1]} 斜率{Str_.shape[1]} 谱{Ptr_.shape[1]} 检索{Qtr.shape[1]} {time.time()-t0:.0f}s',flush=True)
# ---- 教师 (与训练器 TEACH 块逐位同款) ----
from sklearn.linear_model import Ridge as _Ridge
mtr,mva,mte=_tgt(AT),_tgt(AV),_tgt(A)
rm_,rs_=Rtr.mean(0),Rtr.std(0)+1e-12
Fz=np.concatenate([((Rtr-rm_)/rs_),((Rva-rm_)/rs_),((Rte-rm_)/rs_)],0)
gm,gs=Gtr.mean(0),Gtr.std(0)+1e-12
Gz=np.concatenate([((Gtr-gm)/gs),((Gva-gm)/gs),((Gte-gm)/gs)],0)
Xall=np.concatenate([Fz,Gz],1)
tb_=(-9,None,None)
for al_ in (1,3,10,30):
    r_=_Ridge(alpha=al_).fit(Xall[:len(AT)],mtr)
    p_=r_.predict(Xall[len(AT):len(AT)+len(AV)])
    tv_=float(1-((p_-mva)**2).sum()/((mva-mva.mean())**2).sum())
    if tv_>tb_[0]: tb_=(tv_,r_,al_)
tval,tridge,tal=tb_
tep=tridge.predict(Xall)
print(f'教师重建: alpha={tal} val={tval:.4f} (应为0.7385系) {time.time()-t0:.0f}s',flush=True)
# ---- 残差目标与探针特征 ----
rtr=rva=rte=None
rtr,rva,rte=mtr-tep[:len(AT)],mva-tep[len(AT):len(AT)+len(AV)],mte-tep[len(AT)+len(AV):]
Xp_tr=np.concatenate([Rtr,Gtr,Str_,Ptr_,Qtr],1)
Xp_va=np.concatenate([Rva,Gva,Sva_,Pva_,Qva],1)
Xp_te=np.concatenate([Rte,Gte,Ste_,Pte_,Qte],1)
pm_,ps_=Xp_tr.mean(0),Xp_tr.std(0)+1e-9
Xp_tr=((Xp_tr-pm_)/ps_).astype(np.float32); Xp_va=((Xp_va-pm_)/ps_).astype(np.float32); Xp_te=((Xp_te-pm_)/ps_).astype(np.float32)
print(f'探针特征 {Xp_tr.shape[1]} 维 {time.time()-t0:.0f}s',flush=True)
def r2(p,t): return float(1-((p-t)**2).sum()/((t-t.mean())**2).sum())
# Ridge 残差回归 (alpha val 选)
best=(-9,None,None)
for al_ in (0.3,1,3,10,30,100):
    rr_=_Ridge(alpha=al_).fit(Xp_tr,rtr)
    v_=r2(rr_.predict(Xp_va),rva)
    if v_>best[0]: best=(v_,rr_,al_)
rr=best[1]
print(f'Ridge残差: alpha={best[2]} 残差R² val={best[0]:.4f} test={r2(rr.predict(Xp_te),rte):.4f}',flush=True)
# HGB 非线性残差回归
from sklearn.ensemble import HistGradientBoostingRegressor
hgb=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.06,max_leaf_nodes=31,l2_regularization=1.0,random_state=0)
hgb.fit(Xp_tr,rtr)
hv=r2(hgb.predict(Xp_va),rva); ht=r2(hgb.predict(Xp_te),rte)
print(f'HGB残差:  残差R² val={hv:.4f} test={ht:.4f}',flush=True)
# ---- 总R²翻译 (判决口径: 均值Δy30) ----
use=hgb if hv>best[0] else rr
for name,pv_a,rhat,basis in (('val',AV,None,None),):
    pass
def total(alist,tep_seg,rhat):
    tt=_tgt(alist); base=tep_seg
    pred=base+rhat
    return r2(pred,tt),r2(base,tt)
v_new,v_base=total(AV,tep[len(AT):len(AT)+len(AV)],use.predict(Xp_va))
t_new,t_base=total(A,tep[len(AT)+len(AV):],use.predict(Xp_te))
print(f'=== 判决口径 总R² ===',flush=True)
print(f'val:  教师 {v_base:.4f} → 教师+残差 {v_new:.4f}  增益 {v_new-v_base:+.4f}',flush=True)
print(f'test: 教师 {t_base:.4f} → 教师+残差 {t_new:.4f}  增益 {t_new-t_base:+.4f}',flush=True)
# 块级 (test)
pb=np.stack([run[A],(tep[len(AT)+len(AV):]+use.predict(Xp_te)-mte)],1)
import collections
blk=collections.defaultdict(list)
blk_base=collections.defaultdict(list)
for b,e in pb: blk[b].append(e)
tb_arr=tep[len(AT)+len(AV):]
for b in sorted(blk):
    m=run[A]==b
    print(f'  test blk{b}: n={m.sum()} 基线ΔR² {r2(tb_arr[m],mte[m]):.4f} +残差 {r2(tb_arr[m]+use.predict(Xp_te)[m],mte[m]):.4f}',flush=True)
verdict=('A 复读=最优' if v_new-v_base<0.005 else ('B弱 轻度欠拟合' if v_new-v_base<0.02 else 'B强 学生偷懒实锤'))
print(f'=== 判决(预注册规则, val增益口径): {verdict} ===',flush=True)
json.dump({'ridge_val_r2':best[0],'hgb_val_r2':hv,'hgb_test_r2':ht,'teacher_val':tval,'alpha':tal,
           'total_val_gain':v_new-v_base,'total_test_gain':t_new-t_base,'verdict':verdict},
          open('/tmp/v106_newresearch/slope_run/residual_ceiling_result.json','w'),ensure_ascii=False,indent=1)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
