#!/usr/bin/env python
# MRET5 缓存 v2 (SPEC_mret5.md §1): K=64 纯召回, 存 idx+sim+same_run+库锚清单/路径/特征, 不存全路径矩阵
# 因果守卫同 v2: n+30<=q 全split; train 叠同run±150; 死槽=libAT[0]哨兵+sim=-1e30+same_run=0(trainer侧对死槽path置零)
import numpy as np, torch, os, json, time
t0=time.time(); DEV='mps'
DATA=os.environ.get('DATA','/tmp/v106_run4_data.npz')
OUT=os.environ.get('MRET5_CACHE','/tmp/v106_newresearch/slope_run/mret_cache5.npz')
TGT='2203_LIC_1019B.PV'; HOR=30; LOOK=120
RETK=int(os.environ.get('RETK5','64')); STRIDE=int(os.environ.get('RETSTRIDE','4'))
SCALES=[16,8,4]; EXCL=LOOK+HOR

f=np.load(DATA)
pv=f[TGT].astype(np.float64); run=f['run']; aok=f['aok']; split=f['split_i']
Dd=2.3
devv=f['2203_LIC_1019B.DEV'].astype(np.float64); mvv=f['2203_LIC_1019B.MV'].astype(np.float64)
if 'ENG_U' in f.files: uu=f['ENG_U'].astype(np.float64)
else:
    _h=np.clip(pv,0.5,100)/100*Dd; _c=2*np.sqrt(np.clip(_h*(Dd-_h),1e-6,None)); _dp=np.diff(pv,prepend=pv[0])
    uu=_dp*np.concatenate([[_c[0]],_c[:-1]])
def rollg(a,k):
    c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a)); out=np.empty_like(a)
    full=ii>=k-1; out[full]=c[ii[full]+1]-c[ii[full]+1-k]; out[~full]=c[ii[~full]+1]/(ii[~full]+1)
    return out/k
sarr=[pv,f['2203_LIC_1019B.SV'].astype(np.float64),devv,uu,mvv,rollg(devv,9),rollg(devv,18),
      f['2203_FT_1040.PV'].astype(np.float64),f['2203_FIC_1009.PV'].astype(np.float64)]
trm=(split==0); sm=np.array([a[trm].mean() for a in sarr]); ss=np.array([a[trm].std() for a in sarr])
Z=np.stack([(a-m)/(s+1e-12) for a,m,s in zip(sarr,sm,ss)],1).astype(np.float32)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
roworder=np.concatenate([AT,AV,A]).astype(np.int64); N=len(roworder)
print(f'锚 train {len(AT)} val {len(AV)} test {len(A)}',flush=True)
def make_windows(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw
def mg_keys(Xw):
    out=[]
    for g in SCALES:
        nb=LOOK//g
        cur=Xw[:,:nb*g,:].reshape(len(Xw),nb,g,Xw.shape[2]).mean(2)
        out.append(cur-cur[:,-1:,:])
    return out
def flat_norm(mg):
    out=[]
    for m in mg:
        mf=m.reshape(m.shape[0],-1); mf=mf-mf.mean(1,keepdims=True)
        out.append(torch.nn.functional.normalize(torch.from_numpy(mf),dim=1).to(DEV))
    return out
libAT=AT[::STRIDE]; runlib=run[libAT]
Xlib=make_windows(libAT); libn=flat_norm(mg_keys(Xlib))
print(f'库 {len(libAT)} 行 K={RETK} {time.time()-t0:.0f}s',flush=True)
# 库锚特征 lib_feat[L,5]: 末端水平z / LSQ斜率(z/步) / 主周期log10 / 窗口std / 近30步std比
Xp=Xlib[:,:,0]; kk=np.arange(LOOK,dtype=np.float64); k0=kk-kk.mean(); den=(k0**2).sum()
slope=(Xp*k0[None,:]).sum(1)/den
Wd=Xp-Xp.mean(1,keepdims=True); Fp=np.abs(np.fft.rfft(Wd,axis=1))
per=np.log10(LOOK/(np.argmax(Fp[:,1:],axis=1)+1))
sdw=Xp.std(1); rec=Xp[:,-30:].std(1)/(sdw+1e-9)
lib_feat=np.stack([Xp[:,-1],slope,per,sdw,rec],1).astype(np.float32)
CH=2048; res={}
for name,alist in (('train',AT),('val',AV),('test',A)):
    Xq=make_windows(alist); qn=flat_norm(mg_keys(Xq))
    nb_idx=np.zeros((len(alist),RETK),np.int64); nb_sim=np.zeros((len(alist),RETK),np.float32)
    for s in range(0,len(alist),CH):
        qs=slice(s,min(s+CH,len(alist)))
        simsum=None
        for gidx in range(len(SCALES)):
            sim=qn[gidx][qs]@libn[gidx].T
            simsum=sim if simsum is None else simsum+sim
        _tm=libAT[None,:]+HOR<=alist[qs][:,None]
        simsum=simsum.masked_fill(torch.from_numpy(~_tm).to(DEV),float('-inf'))
        if name=='train':
            qb=alist[qs]; rb=run[qb]
            mask=torch.zeros(simsum.shape,dtype=torch.bool,device=DEV)
            for b in np.unique(rb):
                li_np=np.where(runlib==b)[0]; qi_np=np.where(rb==b)[0]
                d=np.abs(libAT[li_np][None,:]-qb[qi_np][:,None])<EXCL
                qi=torch.from_numpy(qi_np).to(DEV); li=torch.from_numpy(li_np).to(DEV)
                mask[qi.unsqueeze(1),li.unsqueeze(0)]=torch.from_numpy(d).to(DEV)
            simsum=simsum.masked_fill(mask,float('-inf'))
        v,i=torch.topk(simsum,RETK,dim=1)
        nb_idx[qs]=libAT[i.cpu().numpy()]; nb_sim[qs]=v.cpu().numpy()
    same_run=(run[nb_idx]==run[alist][:,None]).astype(np.int8)
    dead=nb_sim<=-1e30
    nb_idx[dead]=libAT[0]  # 哨兵行(trainer对死槽path置零,保零信息)
    same_run[dead]=0
    live=nb_sim>-1e30
    res[name]=(nb_idx,nb_sim.astype(np.float32),same_run)
    print(f'{name} 检索完 {len(alist)} 行 0邻居行 {(live.sum(1)==0).sum()} ({(live.sum(1)==0).mean()*100:.2f}%) sim中位 {np.median(nb_sim[live]) if live.any() else float("nan"):.3f} {time.time()-t0:.0f}s',flush=True)
nb_idx_all=np.concatenate([res['train'][0],res['val'][0],res['test'][0]])
nb_sim_all=np.concatenate([res['train'][1],res['val'][1],res['test'][1]])
sr_all=np.concatenate([res['train'][2],res['val'][2],res['test'][2]])
# 库路径 (z单位; 死行=零行)
lib_path=np.zeros((len(libAT),HOR),np.float32)
ia=np.clip(libAT[:,None]+np.arange(1,HOR+1)[None,:],0,len(pv)-1)
lib_path=Z[ia,0].astype(np.float32)-Z[libAT,0][:,None].astype(np.float32)
np.savez_compressed(OUT,roworder=roworder,nb_idx=nb_idx_all.astype(np.int32),nb_sim=nb_sim_all,
    same_run=sr_all,libAT=libAT.astype(np.int64),lib_path=lib_path,lib_feat=lib_feat)
print(f'落盘 {OUT} ({os.path.getsize(OUT)/1e6:.1f}MB) 总耗时 {time.time()-t0:.0f}s',flush=True)
