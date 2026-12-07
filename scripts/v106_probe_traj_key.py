# v106_probe_traj_key.py (12/07): 第四轮轨迹键RAG复活探针(val域,零test)
# 判据(冻结): docs/audit/预注册_动作键检索探针_1207.md 第四轮
#   键=近30min轨迹形状(PV/LIC_1008.MV/FT_1037三通道, 5min间隔6点/通道, 逐锚逐通道z归一, 18维)
#   记忆=V1(val前半), 查询=V2(val后半), K=100, 余弦
#   判活: 轨迹键尖谷MAE<=0.12 -> 键不足证实,RAG以动力轨迹键复活升训练级
#   封棺: >=0.17 -> 敏感解释成立,正式封棺
#   附报: 邻域内深度std(轨迹 vs 摘要 vs 组合), 组合键(轨迹+摘要拼接)一并报
import json, time
import numpy as np

DATA='/Users/c/v106_github/data/run5b_data.npz'
HOR=30
TGT='2203_LIC_1019B.PV'
TRAJ_CH=['2203_LIC_1019B.PV','2203_LIC_1008.MV','2203_FT_1037.PV']  # 预注册冻结三通道
OFFS=[-25,-20,-15,-10,-5,0]   # 近30min, 5min间隔, 6点/通道(终点=锚时刻)
K=100

t0=time.time()
f=np.load(DATA)
cols=list(f['cols'])
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT].astype(np.float64)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp):
    return np.where(aok&(split==sp))[0].astype(np.int64)
AV=anchors_of(1)
assert len(AV)==23793, f'val锚数{len(AV)}!=23793'

# ---- 真值(变化量口径: 未来30min逐分钟均值-当前液位) ----
def truth_dy30(alist):
    return np.stack([pv[i+1:i+1+HOR] for i in alist]).mean(1)-pv[alist]
ty=truth_dy30(AV)

# ---- sanity 锚(第一步, 不过即停) ----
pred=np.load('/tmp/action_probe_mainpred.npy')   # 主模型val pred缓存(全AV序)
assert len(pred)==len(AV), f'缓存pred长度{len(pred)}!=val锚{len(AV)}'
san=float(1-((pred-ty)**2).sum()/((ty-ty.mean())**2).sum())
assert abs(san-0.7586)<0.005, f'SANITY FAIL: 主模型val R2={san:.4f} 偏离锚0.7586'
thr=float(np.quantile(np.abs(ty),0.9))
dip=np.abs(ty)>=thr
n_dip=int(dip.sum())
assert abs(n_dip-2380)<=5, f'尖谷段n={n_dip}!=2380'
mae_main_dip=float(np.abs(pred-ty)[dip].mean())
assert 0.098<=mae_main_dip<=0.100, f'SANITY FAIL: 主模型尖谷MAE={mae_main_dip:.4f} 出[0.098,0.100]'
print(f'sanity ✓  R2={san:.4f}  尖谷n={n_dip}(阈|Δy30|={thr:.3f})  主模型尖谷MAE={mae_main_dip:.4f}  {time.time()-t0:.0f}s',flush=True)

# ---- V1/V2 时间对半 ----
half=len(AV)//2
V1=AV[:half]; V2=AV[half:]
q0=half  # V2 在 AV 序里的起始下标
assert V2[0]>V1[-1], 'V1/V2 时间交错?!'
tr_v1=truth_dy30(V1)          # 记忆库标签(邻居已实现深度)
ty2=ty[q0:]; pred2=pred[q0:]
dip2=dip[q0:]
n2=len(V2)
print(f'V1(记忆)={len(V1)}  V2(查询)={n2}  V2尖谷n={int(dip2.sum())}  {time.time()-t0:.0f}s',flush=True)

# ---- 键1: 轨迹形状键(18维, 逐锚逐通道z归一) ----
# 块边界护栏: 全体val锚轨迹6点(最深-25min)必须仍在锚自身块内
hist=AV-np.array([starts[run[a]] for a in AV])
assert hist.min()>=25, f'最浅历史{hist.min()}min<25'
def traj_keys(alist):
    out=np.empty((len(alist),18),dtype=np.float32)
    for j,c in enumerate(TRAJ_CH):
        a=f[c].astype(np.float64)
        seg=np.stack([a[alist+o] for o in OFFS],axis=1)   # (n,6)
        m=seg.mean(1,keepdims=True); s=seg.std(1,keepdims=True)+1e-6
        z=((seg-m)/s).astype(np.float32)
        out[:,j*6:(j+1)*6]=z
    return out
Xq_tr=traj_keys(V2); Xm_tr=traj_keys(V1)

# ---- 键2: 摘要键(330维, 同build_feats口径, 记忆V1统计标准化) ----
from numpy.lib.stride_tricks import sliding_window_view
def build_feats(alist):
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=sliding_window_view(a,121)[alist-120].astype(np.float32)
        last=w[:,-1]
        fs += [last,(w[:,-1]-w[:,-16])/15,(w[:,-1]-w[:,-31])/30,(w[:,-1]-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
Fq=build_feats(V2); Fm=build_feats(V1)
fm,fs_=Fm.mean(0),Fm.std(0)+1e-6   # 记忆V1统计(检索键空间标准化, 零test)
Fq_z=((Fq-fm)/fs_).astype(np.float32); Fm_z=((Fm-fm)/fs_).astype(np.float32)
print(f'两族键建好 {time.time()-t0:.0f}s',flush=True)

# ---- 键3: 组合键(拼接; 两个变体: 原样拼接 / 逐块等范数) ----
def l2(x):
    return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-8)
comb_raw=np.concatenate([Xq_tr,Fq_z],1), np.concatenate([Xm_tr,Fm_z],1)
nrm_q=np.linalg.norm(Xq_tr,axis=1,keepdims=True); nrm_m=np.linalg.norm(Xm_tr,axis=1,keepdims=True)
scale_q=(nrm_q.mean()/ (np.linalg.norm(Fq_z,axis=1,keepdims=True).mean()+1e-12))
scale_m=(nrm_m.mean()/ (np.linalg.norm(Fm_z,axis=1,keepdims=True).mean()+1e-12))
comb_bal=(np.concatenate([Xq_tr,Fq_z*scale_q],1), np.concatenate([Xm_tr,Fm_z*scale_m],1))

KEYS={'traj':(Xq_tr,Xm_tr),'summary':(Fq_z,Fm_z),
      'combo_raw':comb_raw,'combo_bal':comb_bal}

# ---- 主模型同子集口径(V2尖谷), 判活判据的对照基线 ----
mae_main_v2=float(np.abs(pred2[dip2]-ty2[dip2]).mean())
r2_main_v2=float(1-((pred2-ty2)**2).sum()/((ty2-ty2.mean())**2).sum())
print(f'主模型(V2子集): 尖谷MAE {mae_main_v2:.4f}  R2 {r2_main_v2:.4f}  {time.time()-t0:.0f}s',flush=True)

def retrieve(kq,km,k=K):
    kq=l2(kq.astype(np.float32)); km=l2(km.astype(np.float32))
    ret=np.empty((n2,k),dtype=np.int64)
    nb_std=np.empty(n2,dtype=np.float64)
    for s in range(0,n2,2048):
        e=min(s+2048,n2)
        sim=kq[s:e]@km.T
        idx=np.argpartition(-sim,k,axis=1)[:,:k]
        ret[s:e]=idx
        nb_std[s:e]=tr_v1[idx].std(1)
        del sim
    return tr_v1[ret].mean(1), nb_std, ret

res={}
for name,(kq,km) in KEYS.items():
    r,nbstd,_=retrieve(kq,km)
    mae_all=float(np.abs(r-ty2).mean())
    mae_dip=float(np.abs(r[dip2]-ty2[dip2]).mean())
    mae_flat=float(np.abs(r[~dip2]-ty2[~dip2]).mean())
    r2r=float(1-((r-ty2)**2).sum()/((ty2-ty2.mean())**2).sum())
    acc=float((np.sign(r[dip2])==np.sign(ty2[dip2])).mean())
    base=float(max((ty2[dip2]<0).mean(),(ty2[dip2]>0).mean()))
    corr=float(np.corrcoef(pred2[dip2]-ty2[dip2],r[dip2]-ty2[dip2])[0,1])
    best=(1.0,float(np.abs(pred2[dip2]-ty2[dip2]).mean()))
    for w in np.linspace(0,1,21):
        m=float(np.abs(w*pred2[dip2]+(1-w)*r[dip2]-ty2[dip2]).mean())
        if m<best[1]: best=(round(float(w),2),m)
    res[name]={'mae_all':mae_all,'mae_dip':mae_dip,'mae_flat':mae_flat,'r2':r2r,
        'acc_dip':acc,'base_dip':base,'err_corr_dip':corr,'blend_w':best[0],'blend_mae_dip':best[1],
        'nbhd_depth_std_mean':float(nbstd.mean()),'nbhd_depth_std_med':float(np.median(nbstd)),
        'nbhd_depth_std_spike_mean':float(nbstd[dip2].mean()),'nbhd_depth_std_spike_med':float(np.median(nbstd[dip2]))}
    rel=(mae_dip/mae_main_v2-1)*100
    print(f"{name}: 尖谷MAE {mae_dip:.4f}({rel:+.1f}%)  R2 {r2r:.4f}  全段MAE {mae_all:.4f}  方向一致{acc:.3f}(基线{base:.3f})  误差相关{corr:+.3f}  混合w*={best[0]}  邻域深度std均值 {nbstd.mean():.4f}",flush=True)

print(f'全val口径: 主模型尖谷MAE {mae_main_dip:.4f}')
verdict='ALIVE(升训练级)' if res['traj']['mae_dip']<=0.12 else ('DEAD(封棺)' if res['traj']['mae_dip']>=0.17 else 'GRAY(0.12~0.17之间,判据未覆盖)')
print(f'判决: {verdict}  (冻结判据: <=0.12活 / >=0.17封棺)')
out={'sanity':{'r2':san,'mae_main_dip_fullval':mae_main_dip,'n_dip_fullval':n_dip,'thr':thr},
 'protocol':{'memory':'V1(val前半)','query':'V2(val后半)','K':K,'metric':'cosine','n_query':n2,'n_dip_v2':int(dip2.sum())},
 'mae_main_v2_dip':mae_main_v2,'r2_main_v2':r2_main_v2,
 'criteria':{'alive_max':0.12,'seal_min':0.17,'traj_mae_dip':res['traj']['mae_dip'],'verdict':verdict},
 'results':res}
json.dump(out,open('/Users/c/v106_github/docs/analysis/probe_traj_key_r4.json','w'),indent=1)
print('落盘 probe_traj_key_r4.json')
