#!/usr/bin/env python
# 冻结探针头部训练器: 在冻结表示上训小MLP预测教师残差, 回答"表示里有→读出没接(读出问题) vs 表示本身缺(表示问题)"
# 特征组: S1=tp(编码器内部读数512) / S2=ft学生312+tch / S3=tp⊕ft⊕tch(825)
# 参照: 教师ridge val 0.7283 | 学生ctrl_s0 val 0.7297/test 0.7441 | HGB STUD353 s0 val 0.7541/test 0.7514
import numpy as np, time, torch, torch.nn as nn
t0=time.time()
torch.manual_seed(0)
exec(open('/tmp/audit_v106/stud_seeds.py').read().split("W6=[_a126(x)")[0])  # 审查员头部:AT/AV/A/_r10f/_grp/_tgt
from numpy.lib.stride_tricks import sliding_window_view as _swv
R=[_r10f(x) for x in (AT,AV,A)]; G=[_grp(x) for x in (AT,AV,A)]
m=[_tgt(x) for x in (AT,AV,A)]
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
n1,n2=len(AT),len(AV)
d=np.load('/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1/probe_tp_ctrl_s0.npz')
assert np.array_equal(d['roworder'],np.concatenate([AT,AV,A])), 'roworder错位(P1-2)'
sd=float(d['sd'])
rt=(np.concatenate([m[0]-tep[:n1],m[1]-tep[n1:n1+n2],m[2]-tep[n1+n2:]])/sd).astype(np.float32)  # z单位残差, roworder=concat
tp=[d[k].astype(np.float32) for k in ('tp_tr','tp_va','tp_te')]
fts=[np.concatenate([d[k].astype(np.float32)[:,:-1],d[t][...,None]],1) for k,t in
     (('ft_tr','tch_tr'),('ft_va','tch_va'),('ft_te','tch_te'))]  # 312学生视图+tch(去掉ft里重复的教师列)
def r2(p,t): return float(1-((p-t)**2).sum()/((t-t.mean())**2).sum())
def run_set(name,feats):
    tr,va,te=[x.astype(np.float32) for x in feats]
    mu,sg=tr.mean(0),tr.std(0)+1e-9
    tr,va,te=((tr-mu)/sg),((va-mu)/sg),((te-mu)/sg)
    Din=tr.shape[1]; res=[]
    for sdm in (0,1,2):
        torch.manual_seed(sdm)
        net=nn.Sequential(nn.Linear(Din,128),nn.GELU(),nn.Linear(128,1))
        opt=torch.optim.Adam(net.parameters(),lr=1e-3,weight_decay=1e-5)
        Xtr=torch.from_numpy(tr); ytr=torch.from_numpy(rt[:n1])
        Xva=torch.from_numpy(va); yva=torch.from_numpy(rt[n1:n1+n2])
        Xte=torch.from_numpy(te); yte=torch.from_numpy(rt[n1+n2:])
        best=(-9,None)
        for ep in range(40):
            net.train(); perm=torch.randperm(n1)
            for k in range(0,n1,4096):
                idx=perm[k:k+4096]
                loss=((net(Xtr[idx]).squeeze(-1)-ytr[idx])**2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pv_=net(Xva).squeeze(-1).numpy()
            tot=r2(tep[n1:n1+n2]+pv_*sd,m[1])
            if tot>best[0]: best=(tot,net.state_dict())
        net.load_state_dict(best[1]); net.eval()
        with torch.no_grad():
            pte_=net(Xte).squeeze(-1).numpy()
        vt=best[0]  # best时刻已算过val total(冗余重算删)
        tt=r2(tep[n1+n2:]+pte_*sd,m[2])
        res.append((vt,tt))
        print(f'{name} 种子{sdm}: total val={vt:.4f} test={tt:.4f} {time.time()-t0:.0f}s',flush=True)
    vs=[x[0] for x in res]; ts=[x[1] for x in res]
    print(f'== {name}: val均值 {np.mean(vs):.4f} test均值 {np.mean(ts):.4f} (教师0.7283/学生s0 0.7297|0.7441/HGB 0.7541|0.7514)',flush=True)
    return np.mean(vs),np.mean(ts)
run_set('S1=tp冻结内部读数',tp)
run_set('S2=ft学生312+tch',fts)
run_set('S3=tp⊕ft⊕tch',[np.concatenate([a,b],1) for a,b in zip(tp,fts)])
print(f'冻结探针完成 {time.time()-t0:.0f}s',flush=True)
