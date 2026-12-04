# SSB vs s0 配对块CI(判决口径): test 20,152锚, 逐块配对差+池化CI — 0.7806立论检验
import numpy as np, json
from numpy.lib.stride_tricks import sliding_window_view
D='/Users/c/v106_github/data/run5b_data.npz'
TGT='2203_LIC_1019B.PV'
f=np.load(D)
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT]
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
idx=np.where(aok&(split==2))[0]
A=np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=288],dtype=np.int64)
blocks=run[A]
w=sliding_window_view(pv,31)[A]; mt=(w[:,1:].mean(1)-w[:,0]).astype(np.float64)
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
z=np.load(f'{OUT}/itrfeat_itfssb.npz'); assert np.array_equal(z['anchors'],A)
s0=np.load(f'{OUT}/itrfeat_itfhq_s0.npz'); assert np.array_equal(s0['anchors'],A)
mp=z['pred'].mean(1)-pv[A]; mr=s0['pred'].mean(1)-pv[A]
def r2(a,c): return 1-((a-c)**2).sum()/((c-c.mean())**2).sum()
print(f'总体: s0={r2(mr,mt):.4f}  SSB={r2(mp,mt):.4f}  Δ={r2(mp,mt)-r2(mr,mt):+.4f}')
ub=np.unique(blocks)
def br2(m): return np.array([r2(m[blocks==u],mt[blocks==u]) for u in ub])
pb,rb=br2(mp),br2(mr)
d=pb-rb
n=len(ub); m_=d.mean(); s_=d.std(ddof=1); ci=1.96*s_/np.sqrt(n)
print(f'池化块级差: {m_:+.4f}  95%CI=[{m_-ci:+.4f},{m_+ci:+.4f}]  正块={int((d>0).sum())}/{n}')
print('分块明细(Δ=SSB−s0):')
for i,u in enumerate(ub): print(f'  blk{int(u):<3} n={int((blocks==u).sum()):<6} Δ={d[i]:+.4f}')
json.dump({'overall_delta':float(r2(mp,mt)-r2(mr,mt)),'pooled_mean':float(m_),'ci':[float(m_-ci),float(m_+ci)],'pos_blocks':int((d>0).sum())},open('/tmp/v106_ssb_ci.json','w'))
