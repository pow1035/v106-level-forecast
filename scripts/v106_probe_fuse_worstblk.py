# v106_probe_fuse_worstblk.py (1207夜): 臂F块稳健选权融合(判据: 预注册_真正改善三杠杆_1207.md臂F修订)
# 池=8正典+3noenc+3split3+3drvaux+教师r729r=18成员; 4规则×(val选权→冻结校准None/20)→4次test读数全留痕
import numpy as np, json, time
from scipy.optimize import nnls, minimize
t0=time.time()
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
TGT='2203_LIC_1019B.PV'; HOR=30
pv=f[TGT].astype(np.float64)
split=f['split_i']; run=f['run']; aok=f['aok']
AV=np.where(aok&(split==1))[0].astype(np.int64)
_c=np.load(f'{OUT}/itrfeat_itfhq_s0.npz')
A=_c['anchors']; blk_te=_c['block']
_off=np.load('/Users/c/v106_github/data/official_anchors_timesfm3_run2_all.npz')
assert np.array_equal(A,_off['anchors'].astype(int)),'test锚!=官方20152'
mtv=(((np.stack([pv[i+1:i+1+HOR] for i in AV])-pv[AV][:,None]).mean(1)))
mtt=(((np.stack([pv[i+1:i+1+HOR] for i in A])-pv[A][:,None]).mean(1)))
blk_val=run[AV]
TAGS=[('itfhq_s%d'%i,[]) for i in range(8)]+[('itfnoenc_s%d'%i,['NOENC=1']) for i in range(3)]\
    +[('itfsplit3_s%d'%i,['FTSPLIT=3']) for i in range(3)]+[('itfdrvaux_s%d'%i,['DRVAUX=1']) for i in range(3)]
Mval=[]; Mte=[]; names=[]; envs={}
for tag,extra in TAGS:
    vp=np.load(f'{OUT}/valpred_{tag}.npz')
    assert np.array_equal(vp['anchors'],AV), f'{tag} val锚不齐'
    tp=np.load(f'{OUT}/itrfeat_{tag}.npz')
    assert np.array_equal(tp['anchors'],A), f'{tag} test锚不齐'
    mpte=(tp['pred'].astype(np.float64)-pv[A][:,None]).mean(1)
    Mval.append(vp['mp'].astype(np.float64)); Mte.append(mpte); names.append(tag); envs[tag]=','.join(extra) if extra else 'canon'
    print(f'{tag}[{envs[tag]}]: val_r2={float(vp["val_r2"]):.4f}',flush=True)
_b=np.load('/Users/c/v106_github/baseline_baselines/r729r_born.npz')
mpv_t=_b['pred_va'].astype(np.float64); mpte_t=_b['pred_te'].astype(np.float64)
r2t=float(1-((mpv_t-mtv)**2).sum()/((mtv-mtv.mean())**2).sum())
assert abs(r2t-0.7416205)<0.002, f'教师val sanity FAIL {r2t:.4f}'
Mval.append(mpv_t); Mte.append(mpte_t); names.append('teacher_r729r'); envs['teacher_r729r']='born'
Xval=np.stack(Mval,1); Xte=np.stack(Mte,1); K=Xval.shape[1]
print(f'池建好 K={K}  {time.time()-t0:.0f}s',flush=True)
def r2(p,y): return float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
def calibrate(mp_v_,anchors_,blocks_,min_hist):   # fuse3_final.py逐字
    mt_=mtt if len(mp_v_)==len(A) else None
    assert mt_ is not None
    out=mp_v_.copy(); d=mp_v_-mt_
    for b in sorted(set(blocks_)):
        idx=np.where(blocks_==b)[0]
        t=anchors_[idx]; dd=d[idx]
        for k,tau in enumerate(t):
            ok=t<=tau-31
            if ok.sum()<min_hist: continue
            out[idx[k]]=mp_v_[idx[k]]-dd[ok].mean()
    return out
def block_mse(w):
    res=Xval@w-mtv
    return np.array([res[blk_val==b].var()+ (res[blk_val==b].mean()**2) if (blk_val==b).sum()>1 else 0.0 for b in np.unique(blk_val)])
def sel_mean():
    w,_=nnls(Xval,mtv); s=w.sum()
    return w/s if s>0 else np.ones(K)/K
def sel_robust(kind):
    def obj(w):
        bm=block_mse(w)
        if kind=='worst':
            m=bm.max(); return np.log(np.sum(np.exp(0.1*(bm-m))))/0.1+m   # soft-max温度0.1
        return np.percentile(bm,75)
    w0=np.ones(K)/K
    r=minimize(obj,w0,method='SLSQP',bounds=[(0,1)]*K,
               constraints=[{'type':'eq','fun':lambda w: w.sum()-1}])
    return np.clip(r.x,0,None)
RULES={'ens8_equal':np.concatenate([np.ones(8)/8,np.zeros(K-8)]),
       'mean_nnls':sel_mean(),'worst_block':sel_robust('worst'),'median_block':sel_robust('median')}
res={'pool':{n:{'env':envs[n],'val_r2_solo':r2(Xval[:,i],mtv),'test_r2_solo':r2(Xte[:,i],mtt)} for i,n in enumerate(names)},
     'val_block_R2_sel':{},'rules':{}}
for name,w in RULES.items():
    w=w/w.sum()
    pv_sel=Xval@w
    br2=[r2(pv_sel[blk_val==b],mtv[blk_val==b]) for b in np.unique(blk_val)]
    res['val_block_R2_sel'][name]={'min':float(min(br2)),'median':float(np.median(br2)),'mean':float(np.mean(br2)),'n_blocks':len(br2)}
    raw=Xte@w
    t_bare=r2(raw,mtt)
    cal=calibrate(raw,A,blk_te,20)
    t_cal=r2(cal,mtt)
    res['rules'][name]={'w_nonzero':int((w>1e-6).sum()),'test_bare':t_bare,'test_cal':t_cal,
                        'w':{names[i]:round(float(w[i]),4) for i in range(K) if w[i]>1e-6}}
    print(f'{name}: 裸{t_bare:.4f} 校准{t_cal:.4f} (val块R2 min/med/mean={res["val_block_R2_sel"][name]["min"]:.3f}/{res["val_block_R2_sel"][name]["median"]:.3f}/{res["val_block_R2_sel"][name]["mean"]:.3f})  {time.time()-t0:.0f}s',flush=True)
json.dump(res,open('/Users/c/v106_github/docs/analysis/fuse_worstblk.json','w'),indent=1)
print('落盘 fuse_worstblk.json')
