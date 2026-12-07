# v106_probe_upstream_screen.py (1207深夜): 上游影响源全量筛选(用户令:影响源全量数据在桌面)
# 原始1020位号 -> keep掩码对齐run5b轴(已验证corr>=0.998) -> train锚5统计 -> 与尖谷深度|ty|的相关排序
# 纪律: 筛选只用train锚(零val/test泄漏); 特征全因果(窗右端=tau)
import pyarrow.parquet as pq
import numpy as np, json, time
t0=time.time()
RAW='/Users/c/Desktop/v106 垃圾箱/主数据_一分钟_1020位号_原始.parquet'
lab=pq.read_table('/Users/c/Desktop/v106 审阅/分钟标签_全时间轴.parquet',columns=['剔除']).column('剔除').to_pylist()
keep=np.array([not(x) if x is not None else False for x in lab])
assert keep.sum()==162013
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
pv=f['2203_LIC_1019B.PV'].astype(np.float64)
split=f['split_i']; aok=f['aok']
AT=np.where(aok&(split==0))[0].astype(np.int64)
tyAT=np.stack([pv[i+1:i+31] for i in AT]).mean(1)-pv[AT]
spk=np.abs(tyAT)>=np.quantile(np.abs(tyAT),0.9)
from numpy.lib.stride_tricks import sliding_window_view
WIDX=AT-120
cols=[c for c in pq.read_table(RAW).column_names if c!='时间'] if False else None
schema=pq.ParquetFile(RAW).schema_arrow
allc=[x.name for x in schema]
known=set(str(c) for c in f['cols'])
newc=[c for c in allc if c not in known]
print(f'全列{len(allc)}, 新候选{len(newc)}(不在55通道内)  train锚{len(AT)} 尖谷{int(spk.sum())}',flush=True)
def feats_of(aligned):
    a=aligned.astype(np.float32)
    w=sliding_window_view(a,121)[WIDX]
    last=w[:,-1].astype(np.float64)
    return np.stack([last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1)],1)
BATCH=120
rows=[]
tyS=tyAT[spk]
for bs in range(0,len(newc),BATCH):
    batch=newc[bs:bs+BATCH]
    tb=pq.read_table(RAW,columns=batch)
    for c in batch:
        col=tb.column(c).to_numpy()
        al=col[keep]
        if np.isfinite(al).mean()<0.5:   # 半程以上无效的列跳过
            continue
        F=feats_of(al)
        mu=F.mean(0); sd=F.std(0)+1e-6
        Fz=(F-mu)/sd
        ok=np.isfinite(Fz).all(1)
        if ok.sum()<len(AT)*0.9: continue
        FzA=Fz[ok]; tyok=tyAT[ok]; spok=spk[ok]
        def cc(a,b):
            s=np.std(a)+np.std(b)
            if not np.isfinite(s) or s==0: return 0.0
            v=float(np.corrcoef(a,b)[0,1])
            return abs(v) if np.isfinite(v) else 0.0
        cs=[cc(FzA[:,j],tyok) for j in range(5)]
        csS=[cc(FzA[spok][:,j],tyok[spok]) if spok.sum()>50 else 0.0 for j in range(5)]
        rows.append((max(csS),max(cs),c,int(np.argmax(csS)),int(ok.sum())))
    del tb
    print(f'批{bs//BATCH+1}/{(len(newc)+BATCH-1)//BATCH} 完成 {time.time()-t0:.0f}s',flush=True)
rows.sort(reverse=True)
print('\n== 按尖谷段|相关|排序 top30 (尖谷相关/全段相关/位号/特征列/有效锚) ==')
for r in rows[:30]:
    print(f'  {r[0]:.3f}/{r[1]:.3f}  {r[2]}  feat{r[3]}  n={r[4]}')
json.dump([{'spike_corr':r[0],'all_corr':r[1],'tag':r[2],'feat':r[3],'n':r[4]} for r in rows[:80]],
          open('/Users/c/v106_github/docs/analysis/upstream_screen.json','w'),indent=1)
print('落盘 upstream_screen.json',f'{time.time()-t0:.0f}s')
