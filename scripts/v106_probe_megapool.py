# v106_probe_megapool.py (1207夜): 臂I大池鲁棒选权(判据: 预注册_真正改善三杠杆_1207.md臂I)
# 133候选 -> env重构(mods串+tag模式) -> 逐个VALONLY(strict load=结构仲裁, 失败试SSB=1, 再败弃) -> 多样性过滤(上限40) -> 四规则+校准 -> test≤4读
import numpy as np, json, glob, os, subprocess, sys, time
t0=time.time()
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
DATA='/Users/c/v106_github/data/run5b_data.npz'
TEACHER='/Users/c/v106_github/baseline_baselines/r729r_born.npz'
PY='/Users/c/V106_venv/bin/python'
TR='/Users/c/v106_github/scripts/v106_itf_tokmech.py'
POISON=('cova','tfp','dsf','traj','dist','hd16','look90')  # env错位四族(审计判决) + tokmech无法重构的HD/LOOK
f=np.load(DATA)
TGT='2203_LIC_1019B.PV'; HOR=30
pv=f[TGT].astype(np.float64)
split=f['split_i']; run=f['run']; aok=f['aok']
AV=np.where(aok&(split==1))[0].astype(np.int64)
mtv=np.stack([pv[i+1:i+1+HOR] for i in AV]).mean(1)-pv[AV]
blk_val=run[AV]
def env_for(tag,mods):
    e={}
    if 'NOENC去编码器' in mods: e['NOENC']='1'
    if 'FTSPLIT165x2' in mods: e['FTSPLIT']='2'
    if 'FTSPLIT110x3' in mods: e['FTSPLIT']='3'
    if 'UNIENC均匀编码器' in mods: e['UNIENC']='1'
    if 'MERGE5变量窗合并' in mods: e['MERGE5']='1'
    if 'C1机理残差头' in mods: e['PHYS']='1'
    if '331维' in mods: e['TEACH']='1'
    if 'd256' in mods: e['D_MODEL']='256'
    if 'd768' in mods: e['D_MODEL']='768'
    tl=tag.lower()
    if 'ssb' in tl: e['SSB']='1'
    if tl.endswith('_mu') or 'ssb_mu' in tl: e['SSBPART']='mu'
    if 'ssb_sd' in tl: e['SSBPART']='sd'
    if 'do15' in tl: e['DO']='0.15'
    return e
def valonly(tag,env):
    vp=f'{OUT}/valpred_{tag}.npz'
    if os.path.exists(vp): return True
    cmd=[PY,'-I',TR]
    base={'FLOOR':'1','HQRY':'2','VALONLY':'1','TAG':tag,'DEV':'mps','DATA':DATA,'TEACHER_NPZ':TEACHER,'OUTDIR':OUT}
    base.update(env)
    try:
        r=subprocess.run(cmd,env={**os.environ,**base},capture_output=True,text=True,timeout=600)
        return os.path.exists(vp)
    except Exception as ex:
        print(f'  {tag} VALONLY异常 {ex}',flush=True); return False
cands=[]
for p in sorted(glob.glob(OUT+'/itrfeat_*_结果.json')):
    tag=os.path.basename(p)[8:-8]
    if any(x in tag for x in POISON): continue
    if not os.path.exists(p.replace('_结果.json','.pt')): continue
    if not os.path.exists(p.replace('_结果.json','.npz')): continue
    try: d=json.load(open(p))
    except: continue
    r2=d.get('mean_dy30_R2')
    if r2 is None or r2<0.74: continue
    cands.append((r2,tag,d.get('model','')))
cands.sort(reverse=True)
print(f'候选{len(cands)}个, 开始VALONLY(strict仲裁)',flush=True)
ok_tags=[]; env_map={}
for i,(r2t,tag,mods) in enumerate(cands):
    e=env_for(tag,mods)
    if valonly(tag,e):
        ok_tags.append(tag); env_map[tag]=e
        print(f'  [{i+1}/{len(cands)}] {tag} OK {e}',flush=True)
    elif 'ssb' in tag.lower() and 'SSB' not in e and valonly(tag,{**e,'SSB':'1'}):
        ok_tags.append(tag); env_map[tag]={**e,'SSB':'1'}
        print(f'  [{i+1}/{len(cands)}] {tag} OK(SSB回退)',flush=True)
    else:
        print(f'  [{i+1}/{len(cands)}] {tag} 弃(load失败)',flush=True)
print(f'VALONLY成功{len(ok_tags)}个  {time.time()-t0:.0f}s',flush=True)
# ---- 池组装+多样性过滤 ----
Xv=[]; Xt=[]; names=[]
for tag in ok_tags:
    vp=np.load(f'{OUT}/valpred_{tag}.npz'); tp=np.load(f'{OUT}/itrfeat_{tag}.npz')
    if not np.array_equal(vp['anchors'],AV): continue
    Xv.append(vp['mp'].astype(np.float64))
    Xt.append((tp['pred'].astype(np.float64)-pv[tp['anchors']][:,None]).mean(1))
    names.append(tag)
_b=np.load(TEACHER)
Xv.append(_b['pred_va'].astype(np.float64)); Xt.append(_b['pred_te'].astype(np.float64)); names.append('teacher_r729r')
Xv=np.stack(Xv,1); Xt=np.stack(Xt,1); K=Xv.shape[1]
def r2(p,y): return float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
r2s=np.array([r2(Xv[:,i],mtv) for i in range(K)])
canon_idx=[j for j,n in enumerate(names) if n.startswith('itfhq_s')]
canon_idx=[j for j in canon_idx if r2s[j]>=0.70]
rest=[i for i in np.argsort(-r2s) if i not in canon_idx and r2s[i]>=0.70]
keep=list(canon_idx)
for i in rest:
    if all(abs(float(np.corrcoef(Xv[:,i]-mtv,Xv[:,j]-mtv)[0,1]))<0.995 for j in keep):
        keep.append(i)
    if len(keep)>=40: break
keep=sorted(keep)
Xv,Xt=Xv[:,keep],Xt[:,keep]; kn=[names[i] for i in keep]; K2=len(keep)
print(f'多样性过滤(正典8种子豁免): {K}->{K2}成员  {time.time()-t0:.0f}s',flush=True)
_c=np.load(f'{OUT}/itrfeat_itfhq_s0.npz'); A0=_c['anchors']; blk_te=_c['block']
mtt=np.stack([pv[i+1:i+1+HOR] for i in A0]).mean(1)-pv[A0]
from scipy.optimize import nnls, minimize
blkms=lambda w,res: np.array([res[blk_val==b].var()+(res[blk_val==b].mean()**2) if (blk_val==b).sum()>1 else 0.0 for b in np.unique(blk_val)])
def sel_mean():
    w,_=nnls(Xv,mtv); s=w.sum(); return w/s if s>0 else np.ones(K2)/K2
def sel_robust(kind):
    def obj(w):
        bm=blkms(w,Xv@w-mtv)
        if kind=='worst':
            m=bm.max(); return np.log(np.sum(np.exp(0.1*(bm-m))))/0.1+m
        return np.percentile(bm,75)
    r=minimize(obj,np.ones(K2)/K2,method='SLSQP',bounds=[(0,1)]*K2,constraints=[{'type':'eq','fun':lambda w: w.sum()-1}])
    return np.clip(r.x,0,None)
EQ=np.zeros(K2)
ci=[j for j,n in enumerate(kn) if n.startswith('itfhq_s')]
if ci: EQ[ci]=1.0/len(ci)
RULES={'ens8_equal':EQ,
       'mean_nnls':sel_mean(),'worst_block':sel_robust('worst'),'median_block':sel_robust('median')}
def cal_scan(mp,anchors,blocks,mt):
    out=mp.copy(); d=mp-mt
    for b in sorted(set(blocks)):
        idx=np.where(blocks==b)[0]; t=anchors[idx]; dd=d[idx]
        for k,tau in enumerate(t):
            ok=t<=tau-31
            if ok.sum()>=20: out[idx[k]]=mp[idx[k]]-dd[ok].mean()
    return out
res={'pool':{n:{'env':env_map.get(n,{}),'val_r2':float(r2(Xv[:,i],mtv)),'test_r2_solo':float(r2(Xt[:,i],mtt))} for i,n in enumerate(kn)},
     'rules':{}}
for name,w in RULES.items():
    w=w/w.sum(); raw=Xt@w
    cal=cal_scan(raw,A0,blk_te,mtt)
    tb=r2(raw,mtt); tc=r2(cal,mtt)
    res['rules'][name]={'test_bare':tb,'test_cal':tc,'K_nonzero':int((w>1e-6).sum()),
        'w_top':{kn[i]:round(float(w[i]),3) for i in np.argsort(-w)[:8] if w[i]>1e-6}}
    print(f'{name}: 裸{tb:.4f} 校准{tc:.4f}  {time.time()-t0:.0f}s',flush=True)
best=max(v['test_cal'] for v in res['rules'].values())
res['best']=best; res['alive']=bool(best>=0.7956); res['alive_line']=0.7956
print(f'判决: best={best:.4f} 判活线0.7956 -> {"活!" if res["alive"] else "死"}')
json.dump(res,open('/Users/c/v106_github/docs/analysis/megapool_fuse.json','w'),indent=1)
print('落盘 megapool_fuse.json')
