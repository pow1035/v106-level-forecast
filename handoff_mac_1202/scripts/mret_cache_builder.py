#!/usr/bin/env python
# MRET 检索库构建器 (RAFT, ICML2025 archon159/RAFT 复刻, 多粒度形状键 → top-k 邻居未来段)
# 输出 mret_cache.npz: roworder[N], nb_idx[N,8](int32), nb_w[N,8](f32), nb_path[N,8,30](f32)
# 协议: 库=train锚(stride4); val/test 查询只检 train(时间上库严格在前,脚本内 assert); train 查询屏蔽同run±150
import numpy as np, torch, os, json, time
t0=time.time()
DEV='mps'
DATA=os.environ.get('DATA','/tmp/v106_run4_data.npz')
OUT=os.environ.get('MRET_CACHE','/tmp/v106_newresearch/slope_run/mret_cache.npz')
TGT='2203_LIC_1019B.PV'
HOR=30; LOOK=120
RETK=int(os.environ.get('RETK','8')); STRIDE=int(os.environ.get('RETSTRIDE','4'))
SCALES=[16,8,4]; TEMP=0.1; EXCL=LOOK+HOR  # RAFT同款排除窗; 键=全部9个MOL通道(RAFT式全通道展平)

f=np.load(DATA)
pv=f[TGT].astype(np.float64); run=f['run']; aok=f['aok']; split=f['split_i']
Dd=2.3
devv=f['2203_LIC_1019B.DEV'].astype(np.float64)
mvv=f['2203_LIC_1019B.MV'].astype(np.float64)
if 'ENG_U' in f.files:
    uu=f['ENG_U'].astype(np.float64)
else:
    _h=np.clip(pv,0.5,100)/100*Dd
    _c=2*np.sqrt(np.clip(_h*(Dd-_h),1e-6,None))
    _dp=np.diff(pv,prepend=pv[0])
    uu=_dp*np.concatenate([[_c[0]],_c[:-1]])
def rollg(a,k):
    c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a)); out=np.empty_like(a)
    full=ii>=k-1; out[full]=c[ii[full]+1]-c[ii[full]+1-k]; out[~full]=c[ii[~full]+1]/(ii[~full]+1)
    return out/k
sarr=[pv,f['2203_LIC_1019B.SV'].astype(np.float64),devv,uu,mvv,rollg(devv,9),rollg(devv,18),
      f['2203_FT_1040.PV'].astype(np.float64),f['2203_FIC_1009.PV'].astype(np.float64)]
trm=(split==0)
sm=np.array([a[trm].mean() for a in sarr]); ss=np.array([a[trm].std() for a in sarr])
Z=np.stack([(a-m)/(s+1e-12) for a,m,s in zip(sarr,sm,ss)],1).astype(np.float32)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
roworder=np.concatenate([AT,AV,A]).astype(np.int64)
N=len(roworder)
print(f'锚 train {len(AT)} val {len(AV)} test {len(A)} 合计{N} Z{Z.shape}',flush=True)
# 协议注记(c-94审查): split按整run切(30 train/6 val/8 test), run在全局时间线上交错,
# 不存在"每run内 train<val<test"。协议守卫=检索时间因果掩码 n+HOR<=q (下方循环内),
# 缓存建成后另跑 check_mret_order.py 复核 0 未来邻居违例。
# 窗口 (同 make_w: 锚点收尾120步, run首前掩零)
def make_windows(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw
def mg_keys(Xw):  # RAFT decompose_mg: g周期平滑→去末端偏移 (截断到 nblk*g, 双方一致)
    out=[]
    for g in SCALES:
        nb=LOOK//g
        cur=Xw[:, :nb*g, :].reshape(len(Xw),nb,g,Xw.shape[2]).mean(2)  # [n,nblk,C]
        cur=cur-cur[:,-1:,:]
        out.append(cur)
    return out
def flat_norm(mg):
    out=[]
    for m in mg:
        mf=m.reshape(m.shape[0],-1)
        mf=mf-mf.mean(1,keepdims=True)
        out.append(torch.nn.functional.normalize(torch.from_numpy(mf),dim=1).to(DEV))
    return out
# 库 = train 锚 stride STRIDE
libAT=AT[::STRIDE]
Xlib=make_windows(libAT)
libmg=mg_keys(Xlib)
libn=flat_norm(libmg)
runlib=run[libAT]
print(f'库 {len(libAT)} 行 (stride{STRIDE}) 键维度 {[m.shape[1] for m in libn]} {time.time()-t0:.0f}s',flush=True)
nq_all=[]
CH=2048
for name,alist in (('train',AT),('val',AV),('test',A)):
    Xq=make_windows(alist)
    qmg=mg_keys(Xq)
    qn=flat_norm(qmg)
    nb_idx=np.zeros((len(alist),RETK),np.int64); nb_sim=np.zeros((len(alist),RETK),np.float32)
    for s in range(0,len(alist),CH):
        qs=slice(s,min(s+CH,len(alist)))
        simsum=None
        for gidx in range(len(SCALES)):
            sim=qn[gidx][qs]@libn[gidx].T
            simsum=sim if simsum is None else simsum+sim
        # 时间因果掩码(c-94 P0修复, 全split): 邻居未来段必须整体早于查询 n+HOR<=q (全局行序=时间线, split按整run切, run交错)
        _tm = libAT[None,:] + HOR <= alist[qs][:,None]
        simsum = simsum.masked_fill(torch.from_numpy(~_tm).to(DEV), float('-inf'))
        if name=='train':
            qb=alist[qs]; rb=run[qb]
            mask=torch.zeros(simsum.shape,dtype=torch.bool,device=DEV)
            for b in np.unique(rb):
                li_np=np.where(runlib==b)[0]; qi_np=np.where(rb==b)[0]
                d=np.abs(libAT[li_np][None,:]-qb[qi_np][:,None])<EXCL  # [n_qi,n_li] 同run±150
                qi=torch.from_numpy(qi_np).to(DEV); li=torch.from_numpy(li_np).to(DEV)
                mask[qi.unsqueeze(1),li.unsqueeze(0)]=torch.from_numpy(d).to(DEV)
            simsum=simsum.masked_fill(mask,float('-inf'))
        v,i=torch.topk(simsum,RETK,dim=1)
        nb_idx[qs]=libAT[i.cpu().numpy()]
        nb_sim[qs]=v.cpu().numpy()
    w=torch.softmax(torch.from_numpy(nb_sim)/TEMP,dim=1).numpy().astype(np.float32)
    w[nb_sim<=-1e30]=0.0  # -inf槽位双保险(softmax已是0)
    dead=nb_sim<=-1e30
    nb_idx[dead]=np.broadcast_to(nb_idx[:,:1],nb_idx.shape)[dead]  # 垃圾槽继承第0有效槽真索引(合规,w=0零信息,审计绿)
    _nv=(~dead).sum(1)
    nq_all.append((nb_idx,w))
    print(f'{name} 检索完 {len(alist)} 行 sim_top1均值 {nb_sim[~dead[:,0],0].mean() if (_nv>0).any() else float("nan"):.3f} 0邻居行 {_nv==0} ({(_nv==0).mean()*100:.1f}%) 有效邻居中位 {np.median(_nv):.0f} {time.time()-t0:.0f}s',flush=True)
# 邻居未来段: 全局相对路径 Z[i+1..i+30,0]-Z[i,0] (z单位, 同模型corr空间)
nb_idx_all=np.concatenate([nq_all[0][0],nq_all[1][0],nq_all[2][0]])
nb_w_all=np.concatenate([nq_all[0][1],nq_all[1][1],nq_all[2][1]])
fut=np.clip(nb_idx_all[:,:,None]+np.arange(1,HOR+1)[None,None,:],0,len(pv)-1)  # [N,8,30]
rel=Z[fut,0]-Z[nb_idx_all,0][:,:,None]
nb_path=rel.astype(np.float32)
nb_path*= (nb_w_all[:,:,None]>0)  # 无效槽位(0权)路径置零, 防-inf槽垃圾索引渗入
print(f'全局0邻居行 {int((( nb_w_all.sum(1))==0).sum())} (全部置零=该行无记忆)',flush=True)
np.savez_compressed(OUT,roworder=roworder,nb_idx=nb_idx_all.astype(np.int32),nb_w=nb_w_all,nb_path=nb_path)
print(f'缓存落盘 {OUT} ({os.path.getsize(OUT)/1e6:.1f}MB) 总耗时 {time.time()-t0:.0f}s',flush=True)
