# v106_probe_calib_scan.py (1207夜): 臂H校准超参val选型(判据: 预注册_真正改善三杠杆_1207.md臂H)
# 16格: min_hist{20,40,80,160}×池{同块,同块+更早块}×加权{均值,EWMA tau=60}; val模拟因果律t<=tau-31(与fuse3逐字同源)
# 判活: val最优格!=现状格 -> test单发该格, 判活线0.7941; 现状格最优 -> 不读test, 方向关闭
import numpy as np, json, time
t0=time.time()
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
TGT='2203_LIC_1019B.PV'; HOR=30
pv=f[TGT].astype(np.float64)
split=f['split_i']; run=f['run']; aok=f['aok']
AV=np.where(aok&(split==1))[0].astype(np.int64)
mtv=np.stack([pv[i+1:i+1+HOR] for i in AV]).mean(1)-pv[AV]
blk_val=run[AV]
fr=json.load(open('/Users/c/v106_github/docs/analysis/fuse_worstblk.json'))
w=fr['rules']['worst_block']['w']
names=list(fr['pool'].keys())
Xval=[]; Xte=[]
for n in names:
    if n=='teacher_r729r':
        _b=np.load('/Users/c/v106_github/baseline_baselines/r729r_born.npz')
        Xval.append(_b['pred_va'].astype(np.float64)); Xte.append(_b['pred_te'].astype(np.float64))
    else:
        vp=np.load(f'{OUT}/valpred_{n}.npz'); tp=np.load(f'{OUT}/itrfeat_{n}.npz')
        Xval.append(vp['mp'].astype(np.float64))
        Xte.append((tp['pred'].astype(np.float64)-pv[tp['anchors']][:,None]).mean(1))
W=np.array([w.get(n,0.0) for n in names]); W=W/W.sum()
base_val=sum(Wi*x for Wi,x in zip(W,Xval)); base_te=sum(Wi*x for Wi,x in zip(W,Xte))
A=np.load(f'{OUT}/itrfeat_itfhq_s0.npz')['anchors']
blk_te=run[A]
mtt=np.stack([pv[i+1:i+1+HOR] for i in A]).mean(1)-pv[A]
def r2(p,y): return float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
def cal_scan(mp,anchors,blocks,mt,mh,pool,ewma):
    # 同fuse3因果律: 历史残差=同块内t<=tau-31; pool='+prior'追加全部更早块内t<=tau-31的残差
    # 加权: ewma=None逐点均值(=fuse3); ewma=tau按时间序指数加权(最近权最大)
    out=mp.copy(); d=mp-mt
    blocks_sorted=sorted(set(blocks))
    border={b:i for i,b in enumerate(blocks_sorted)}
    for b in blocks_sorted:
        idx=np.where(blocks==b)[0]; t=anchors[idx]
        dd=d[idx]
        pt=np.array([]); pd=np.array([])
        if pool=='+prior':
            tmin=t.min(); pl_t=[]; pl_d=[]
            for b2 in blocks_sorted:
                if border[b2]>=border[b]: continue
                i2=np.where(blocks==b2)[0]; t2=anchors[i2]
                ok2=t2<=tmin-31
                if ok2.sum(): pl_t.append(t2[ok2]); pl_d.append(d[i2][ok2])
            if pl_t: pt=np.concatenate(pl_t); pd=np.concatenate(pl_d)
        for k,tau in enumerate(t):
            ok=t<=tau-31
            if ewma is None:
                if ok.sum()>=mh:
                    out[idx[k]]=mp[idx[k]]-dd[ok].mean()
                elif pool=='+prior' and len(pd)>=mh:
                    out[idx[k]]=mp[idx[k]]-pd.mean()
            else:
                tt=np.concatenate([pt,t[ok]]) if len(pt) else t[ok]
                dd2=np.concatenate([pd,dd[ok]]) if len(pt) else dd[ok]
                if len(dd2)<mh: continue
                o=np.argsort(tt,kind='stable'); dd2=dd2[o]
                a_=1.0/ewma
                wgt=(1.0-a_)**np.arange(len(dd2))[::-1]   # 最新残差权=1, 越旧越衰减
                out[idx[k]]=mp[idx[k]]-float((dd2*wgt).sum()/wgt.sum())
    return out
GRID=[(mh,pl,ew) for mh in (20,40,80,160) for pl in ('same','+prior') for ew in (None,60.0)]
CUR=(20,'same',None)
vres={}
for cf in GRID:
    cv=cal_scan(base_val,AV,blk_val,mtv,*cf)
    vres[str(cf)]=r2(cv,mtv)
best_cf=max(vres,key=vres.get)
print('val校准超参扫描(16格), 基向量裸val R2=%.4f:'%r2(base_val,mtv))
for k,v in sorted(vres.items(),key=lambda kv:-kv[1]): print(f'  {k}: val R2={v:.4f}')
print(f'现状格val={vres[str(CUR)]:.4f}  最优格={best_cf} val={vres[best_cf]:.4f}')
out={'val_grid':vres,'best_cfg':best_cf,'cur_cfg':str(CUR),'base_bare_val_r2':r2(base_val,mtv),
     'decision':'TEST读数' if best_cf!=str(CUR) else '现状格最优,不读test,校准方向关闭'}
if best_cf!=str(CUR):
    cf=eval(best_cf)
    cal=cal_scan(base_te,A,blk_te,mtt,*cf)
    out['test_r2_selected_cfg']=r2(cal,mtt)
    out['judgement_line']=0.7941
    alive=out['test_r2_selected_cfg']>=0.7941
    out['alive']=bool(alive)
    print(f"TEST单发 最优格{best_cf}: test R2={out['test_r2_selected_cfg']:.4f} (参照池内最优cal20=0.7919, 判活线0.7941) -> {'活' if alive else '死'}")
else:
    print('决策: 现状格(20/同块/逐点均值)已是val最优, 不读test')
json.dump(out,open('/Users/c/v106_github/docs/analysis/calib_scan.json','w'),indent=1)
print('落盘 calib_scan.json',f'{time.time()-t0:.0f}s')
