# tphys 温度富构造定价探针 (12-03): 在塔正典729维ft(逐位同管线转储)之上, 对温度物理候选族做 val 增量定价
# 口径: 与 csanc_solve 闭式锚同协议(中心化+岭α), 判据=val pooled Δy30 R²(物理mt), test 永不触碰(定价→过线才上刀)
# 候选族(严格因果, 右端对齐τ, 数据=run5b填充版):
#   G1 梯度族: 温度簇两两差(空间梯度→密度梯度→液位几何)
#   G2 动力学族: dT/dt@{5,15,30,60,120} + 加速度(d5-d30) — e1b只有6统计的d15/d30/d60, 5/120分钟与加速度是新的
#   G3 慢均值族: m60/m120/m240 — e1b的roll120/240只给pv/dev/u/mv, 温度通道从未有长窗均值
#   G4 耦合族: TT×FT_1040(热焓通量代理), TT×DEV — 跨族乘积交互
# 用法: python -I scripts/v106_tphys_probe.py (env: DUMP/GATE)
import json, os, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

t0=time.time()
OUT=os.environ.get('OUTDIR','results_baseline/ftx_logs')
DUMP=os.path.join(OUT,os.environ.get('DUMP','ftdump_base729.npz'))
D=np.load('data/v106_run1_data.npz')
pv=D['2203_LIC_1019B.PV']; HOR=30
Z=np.load(DUMP)
Ftr,Fva,Zt_AT,Zt_AV=Z['Ftr'],Z['Fva'],Z['AT'],Z['AV']  # 已train-only z-score(塔同管线)
AT,AV=Zt_AT,Zt_AV
def mt_of(alist):
    a=np.asarray(alist)
    ia=a[:,None]+np.arange(1,HOR+1)[None,:]
    return (pv[ia]-pv[a][:,None]).mean(1)
mtr,mva=mt_of(AT),mt_of(AV)
print(f'基座 {Ftr.shape[1]} 维 / train {len(AT)} / val {len(AV)}',flush=True)

D5=np.load('data/run5b_data.npz',allow_pickle=True)
c5=[str(c) for c in D5['cols']]
TT=[c for c in c5 if ('TT_' in c or 'TIC_' in c) and '.MV' not in c]  # 温度簇(PV口径)
print(f'温度簇 {len(TT)}: {TT}',flush=True)
LOOK=120
def chan_win(a):  # [N, LOOK+1] 窗(回绕修复语义与主脚本一致: 前端零填)
    a=np.asarray(a,dtype=np.float32)
    ii=AT-LOOK; W=sliding_window_view(a,LOOK+1)[np.clip(ii,0,None)].astype(np.float32)
    bad=np.where(ii<0)[0]
    for j in bad:
        i=int(AT[j]); wj=np.zeros(LOOK+1,dtype=np.float32); wj[LOOK+1-(i+1):]=a[:i+1]; W[j]=wj
    ii=AV-LOOK; Wv=sliding_window_view(a,LOOK+1)[np.clip(ii,0,None)].astype(np.float32)
    bad=np.where(ii<0)[0]
    for j in bad:
        i=int(AV[j]); wj=np.zeros(LOOK+1,dtype=np.float32); wj[LOOK+1-(i+1):]=a[:i+1]; Wv[j]=wj
    return W,Wv
def ztr(Xv,Xva):
    m,s=Xv.mean(0),Xv.std(0)+1e-6
    return ((Xv-m)/s).astype(np.float32),((Xva-m)/s).astype(np.float32)  # float32存储(内存纪律), ridge_val分块升float64

last_tr=[];last_va=[];wins={}
for c in TT:
    a=D5[c].astype(np.float32); W,Wv=chan_win(a); wins[c]=(W,Wv)
    last_tr.append(W[:,-1]); last_va.append(Wv[:,-1])
last_tr=np.stack(last_tr,1).astype(np.float64); last_va=np.stack(last_va,1).astype(np.float64)
n=len(TT)

def fam_G1():  # 两两差
    tr=[];va=[]
    for i in range(n):
        for j in range(i+1,n):
            tr.append(last_tr[:,i]-last_tr[:,j]); va.append(last_va[:,i]-last_va[:,j])
    return np.stack(tr,1),np.stack(va,1)
def fam_G2():  # dT/dt@{5,15,30,60,120}+accel
    tr=[];va=[]
    for c in TT:
        W,Wv=wins[c]
        d5=(W[:,-1]-W[:,-6])/5; d15=(W[:,-1]-W[:,-16])/15; d30=(W[:,-1]-W[:,-31])/30
        d60=(W[:,-1]-W[:,-61])/60; d120=(W[:,-1]-W[:,-121])/120
        tr.append(np.stack([d5,d15,d30,d60,d120,d5-d30],1));
        d5v=(Wv[:,-1]-Wv[:,-6])/5; d15v=(Wv[:,-1]-Wv[:,-16])/15; d30v=(Wv[:,-1]-Wv[:,-31])/30
        d60v=(Wv[:,-1]-Wv[:,-61])/60; d120v=(Wv[:,-1]-Wv[:,-121])/120
        va.append(np.stack([d5v,d15v,d30v,d60v,d120v,d5v-d30v],1))
    return np.concatenate(tr,1),np.concatenate(va,1)
def fam_G3():  # m60/m120/m240
    tr=[];va=[]
    for c in TT:
        W,Wv=wins[c]
        tr.append(np.stack([W[:,-61:].mean(1),W[:,-121:].mean(1),W.mean(1)],1))
        va.append(np.stack([Wv[:,-61:].mean(1),Wv[:,-121:].mean(1),Wv.mean(1)],1))
    return np.concatenate(tr,1),np.concatenate(va,1)
def fam_G4():  # TT×FT_1040, TT×DEV
    ft_=D5['2203_FT_1040.PV'].astype(np.float32); dv_=D5['2203_LIC_1019B.DEV'].astype(np.float32)
    Wf,Wfv=chan_win(ft_); Wd,Wdv=chan_win(dv_)
    fl=Wf[:,-1].astype(np.float64); flv=Wfv[:,-1].astype(np.float64)
    dl=Wd[:,-1].astype(np.float64); dlv=Wdv[:,-1].astype(np.float64)
    tr=np.concatenate([last_tr*fl[:,None],last_tr*dl[:,None]],1)
    va=np.concatenate([last_va*flv[:,None],last_va*dlv[:,None]],1)
    return tr,va

def ridge_val(Xtr,Xva,alpha=1.0):
    # 内存安全版(12-03重写): 分块正规方程, 不物化全量float64设计矩阵(首版全量拼接+中心化副本≈2GB被系统OOM哨兵掐掉)
    N,d=Xtr.shape
    Xtr32=Xtr.astype(np.float32) if Xtr.dtype!=np.float32 else Xtr
    Xva32=Xva.astype(np.float32) if Xva.dtype!=np.float32 else Xva
    Xm=np.zeros(d); Tm=0.0
    CH=16384
    for k in range(0,N,CH):
        Xc=Xtr32[k:k+CH].astype(np.float64); Xm+=Xc.sum(0); Tm+=mtr[k:k+CH].sum()
    Xm/=N; Tm/=N
    A=np.zeros((d,d)); B=np.zeros(d)
    for k in range(0,N,CH):
        Xc=Xtr32[k:k+CH].astype(np.float64)-Xm; Tc=mtr[k:k+CH]-Tm
        A+=Xc.T@Xc; B+=Xc.T@Tc
    Wd=np.linalg.solve(A+alpha*np.eye(d),B)
    pr=np.empty(len(mva))
    for k in range(0,len(mva),CH):
        Xc=Xva32[k:k+CH].astype(np.float64)-Xm
        pr[k:k+CH]=(Xc@Wd+Tm)
    return float(1-((pr-mva)**2).sum()/((mva-mva.mean())**2).sum())

fams={}
for _k,_fn in (('G1',fam_G1),('G2',fam_G2),('G3',fam_G3),('G4',fam_G4)):
    _a,_b=_fn()
    _az,_bz=ztr(_a,_b)  # ★12-03口径修复: 候选族必须train-only z-score后并入(塔管线对全特征统一z; 首版漏z→G4原始乘积量纲1e4+把岭解打爆val=-10, G1-G3量纲混杂不可信)
    fams[_k]=(_az,_bz)
for k,(a,b) in fams.items(): print(f'{k}: {a.shape[1]}维 (z-scored)',flush=True)
res={'base_dim':Ftr.shape[1],'fams':{k:v[0].shape[1] for k,v in fams.items()}}
r_base=ridge_val(Ftr,Fva)
res['val_base']=round(r_base,4); print(f'基座729 val R²={r_base:.4f} ({time.time()-t0:.0f}s)',flush=True)
alltr=np.concatenate([Ftr]+[fams[k][0] for k in ('G1','G2','G3','G4')],1)
allva=np.concatenate([Fva]+[fams[k][1] for k in ('G1','G2','G3','G4')],1)
for k in ('G1','G2','G3','G4'):
    Xtr=np.concatenate([Ftr,fams[k][0]],1)
    Xva=np.concatenate([Fva,fams[k][1]],1)
    r=ridge_val(Xtr,Xva); res[f'val_base+{k}']=round(r,4)
    print(f'基座+{k}: val R²={r:.4f} (Δ{r-r_base:+.4f}, {time.time()-t0:.0f}s)',flush=True)
r_all=ridge_val(alltr,allva); res['val_base+all']=round(r_all,4)
print(f'基座+全族({alltr.shape[1]}维): val R²={r_all:.4f} (Δ{r_all-r_base:+.4f}, {time.time()-t0:.0f}s)',flush=True)
# 贪心: 按单族Δ排序逐族累加
order=sorted(('G1','G2','G3','G4'),key=lambda k:-(res[f'val_base+{k}']-r_base))
cur_tr,cur_va=Ftr,Fva; cur=r_base; chosen=[]
for k in order:
    nt=np.concatenate([cur_tr,fams[k][0]],1); nv=np.concatenate([cur_va,fams[k][1]],1)
    r=ridge_val(nt,nv)
    if r>cur: cur=r; cur_tr,cur_va=nt,nv; chosen.append(k); print(f'  贪心+{k}: {r:.4f} (Δ{r-r_base:+.4f})',flush=True)
    else: print(f'  贪心拒绝{k}: {r:.4f}',flush=True)
res['val_greedy']=round(cur,4); res['greedy_chosen']=chosen
json.dump(res,open('results_baseline/tphys_定价探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('→ results_baseline/tphys_定价探针.json',flush=True)
