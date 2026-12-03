# M1 因果残差记忆定价探针 v2 (12-03晚): 同块过去已实现Δy30的记忆是否含可榨信号
# ①val残差自相关 ②val因果EMA校正模拟 ③★test侧oracle诊断(Mac A4先例: 只分析已算出的test预测, 不评新模型, 披露=oracle定价非选型)
import json, time
import numpy as np
t0=time.time()
D=np.load('data/v106_run1_data.npz')
pv=D['2203_LIC_1019B.PV']; HOR=30; run=D['run']
Z=np.load('results_baseline/ftx_logs/ftdump_e1brdump.npz')
AV=Z['AV']
V=np.load('results_baseline/ftx_logs/itrfeat_e1br_s0_valpred.npz')
assert np.array_equal(V['anchors_va'],AV)
mp=(V['predva']-pv[AV][:,None]).mean(1)  # ★雷区#6: level路径减锚点
ia=AV[:,None]+np.arange(1,HOR+1)[None,:]
mt=(pv[ia]-pv[AV][:,None]).mean(1)
r=mt-mp
def r2(p): return float(1-((p-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2v=r2(mp)
print(f'塔(e1br_s0) val R²={r2v:.4f}',flush=True)
blk=run[AV]; N=len(AV)
Ot=AV.argsort(); AVs=AV[Ot]; rs=r[Ot]; blks=blk[Ot]
# ① 同块因果过去均残差 vs 当前残差
pm=np.full(N,np.nan); j0=0; bs=0
for i in range(N):
    while j0<i and AVs[j0]+31<=AVs[i]: j0+=1
    while bs<i and blks[bs]!=blks[i]: bs+=1
    lo,hi=bs,min(j0,i)
    if hi>lo: pm[i]=rs[lo:hi].mean()
ok=~np.isnan(pm)
c=float(np.corrcoef(r[ok],pm[ok])[0,1])
print(f'① val: corr={c:.3f} (n={int(ok.sum())}/{N})',flush=True)
# ② val因果EMA校正(最新已流逝锚的残差EMA)
best=None
for halflife in (3,8,20,50):
    dec=0.5**(1.0/halflife)
    arr=np.full(N,np.nan); ema=np.nan; jo=0
    for i in range(N):
        while jo<i and AVs[jo]+30<=AVs[i]:
            if blks[jo]!=blks[i]: ema=np.nan
            ema = rs[jo] if np.isnan(ema) else dec*ema+(1-dec)*rs[jo]
            jo+=1
        arr[i]=0 if np.isnan(ema) else ema
    for a in (0.3,0.6,1.0):
        rr=r2(mp-a*arr); tag=f'hl{halflife},α{a}'
        print(f'  val {tag}: {rr:.4f} ({rr-r2v:+.4f})',flush=True)
        if best is None or rr>best[0]: best=(rr,tag)
print(f'② val BEST: {best}',flush=True)
# ③ test侧oracle诊断(Mac A4先例)
OT=np.load('results_baseline/ftx_logs/itrfeat_e1br_s0.npz')
A=OT['anchors']
assert np.array_equal(A,np.load('data/official_anchors_timesfm3_run2_all.npz')['anchors'])
mpt=(OT['pred']-pv[A][:,None]).mean(1)
iat=A[:,None]+np.arange(1,HOR+1)[None,:]
mtt=(pv[iat]-pv[A][:,None]).mean(1)
rt=mtt-mpt; blkt=run[A]
r2t=float(1-((mpt-mtt)**2).sum()/((mtt-mtt.mean())**2).sum())
O2=np.argsort(A); As=A[O2]; rst=rt[O2]; bks=blkt[O2]
M=len(A); pm2=np.full(M,np.nan); j2=0; b2=0
for i in range(M):
    while j2<i and As[j2]+31<=As[i]: j2+=1
    while b2<i and bks[b2]!=bks[i]: b2+=1
    lo,hi=b2,min(j2,i)
    if hi>lo: pm2[i]=rst[lo:hi].mean()
ok2=~np.isnan(pm2)
ct=float(np.corrcoef(rt[ok2],pm2[ok2])[0,1])
pc=mpt-np.nan_to_num(pm2)
r2corr=float(1-((pc-mtt)**2).sum()/((mtt-mtt.mean())**2).sum())
print(f'③[TEST诊断] test R²={r2t:.4f}; corr={ct:.3f} (n={int(ok2.sum())}/{M}); α=1因果块均值校正oracle价={r2corr:.4f} ({r2corr-r2t:+.4f})',flush=True)
res={'tower_val':round(r2v,4),'val_resid_autocorr':round(c,3),'val_ema_best':best,
 'test_diag_r2':round(r2t,4),'test_resid_autocorr':round(ct,3),'test_oracle_blkcorr':round(r2corr,4),'test_oracle_gain':round(r2corr-r2t,4)}
json.dump(res,open('results_baseline/mem1_定价探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(f'→ results_baseline/mem1_定价探针.json ({time.time()-t0:.0f}s)',flush=True)
