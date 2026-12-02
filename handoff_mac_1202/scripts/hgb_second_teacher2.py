#!/usr/bin/env python
# HGB 第二教师 v2: 审查员精确配方(STUD353=学生精确312+机理28+斜率6+谱7), 3种子选val最优, 落盘逐锚残差预测
import numpy as np, time
t0=time.time()
exec(open('/tmp/audit_v106/stud_seeds.py').read().split("W6=[_a126(x)")[0])  # 复用审查员头部定义(_a126/_grp/_slf/_specfeat/_r10f/教师)
W6=[_a126(x) for x in (AT,AV,A)]; G=[_grp(x) for x in (AT,AV,A)]
S=[_slf(x) for x in (AT,AV,A)]; P=[_specfeat(x) for x in (AT,AV,A)]
m=[_tgt(x) for x in (AT,AV,A)]
# 教师重建(同审查员: R10 z + G z)
from numpy.lib.stride_tricks import sliding_window_view as _swv
R=[_r10f(x) for x in (AT,AV,A)]
rm_,rs_=R[0].mean(0),R[0].std(0)+1e-12
Fz=np.concatenate([((x-rm_)/rs_) for x in R],0)
gm,gs=G[0].mean(0),G[0].std(0)+1e-12
Gz=np.concatenate([((x-gm)/gs) for x in G],0)
from sklearn.linear_model import Ridge as _Ridge
Xall=np.concatenate([Fz,Gz],1)
tb_=(-9,None,None)
for al_ in (1,3,10,30):
    r_=_Ridge(alpha=al_).fit(Xall[:len(AT)],m[0])
    p_=r_.predict(Xall[len(AT):len(AT)+len(AV)])
    tv_=float(1-((p_-m[1])**2).sum()/((m[1]-m[1].mean())**2).sum())
    if tv_>tb_[0]: tb_=(tv_,r_,al_)
tep=tb_[1].predict(Xall)
rtr=m[0]-tep[:len(AT)]; rva=m[1]-tep[len(AT):len(AT)+len(AV)]; rte=m[2]-tep[len(AT)+len(AV):]
X=[]
for i in range(3):
    X.append(np.concatenate([W6[i],G[i],S[i],P[i]],1))
m0,s0=X[0].mean(0),X[0].std(0)+1e-9
X=[((x-m0)/s0).astype(np.float32) for x in X]
print(f'特征 {X[0].shape[1]}维 教师 alpha={tb_[2]} {time.time()-t0:.0f}s',flush=True)
from sklearn.ensemble import HistGradientBoostingRegressor
def r2(p,t): return float(1-((p-t)**2).sum()/((t-t.mean())**2).sum())
best=None
preds={}
for sd in (0,1,2):
    h=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.06,max_leaf_nodes=31,l2_regularization=1.0,random_state=sd)
    h.fit(X[0],rtr)
    pva=h.predict(X[1]); pte=h.predict(X[2]); ptr=h.predict(X[0])
    vn=r2(tep[len(AT):len(AT)+len(AV)]+pva,m[1]); tn=r2(tep[len(AT)+len(AV):]+pte,m[2])
    print(f'种子{sd}: total val={vn:.4f} test={tn:.4f} {time.time()-t0:.0f}s',flush=True)
    preds[sd]=(ptr,pva,pte)
    if best is None or vn>best[0]: best=(vn,sd)
vn,sd=best
ptr,pva,pte=preds[sd]
print(f'选中种子{sd} val={vn:.4f}',flush=True)
# 中心化披露(P1-2): 残差均值结构
print(f'r̂均值: train {ptr.mean():+.4f} val {pva.mean():+.4f} test {pte.mean():+.4f} | 真残差均值: train {rtr.mean():+.4f} val {rva.mean():+.4f} test {rte.mean():+.4f}',flush=True)
pred_all=np.concatenate([ptr,pva,pte]).astype(np.float32)
np.savez_compressed('/tmp/v106_newresearch/slope_run/hgb_teacher.npz',roworder=np.concatenate([AT,AV,A]).astype(np.int64),
    hgb_resid=pred_all,seed=sd,val_total=vn,teacher_alpha=tb_[2])
print(f'落盘 hgb_teacher.npz 总耗时 {time.time()-t0:.0f}s',flush=True)
