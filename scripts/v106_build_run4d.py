# run4d 建包器 (二棒 12/01): 2号e1b_refill.py配方逐字 + run4 npz 全键保存 + 填充通道mu/sd重算(split_i==0)
import numpy as np, pandas as pd, time
t0=time.time()
D=np.load('/tmp/v106_run4_data.npz', allow_pickle=True)
cols=[str(c) for c in D['cols']]; N=len(D['split_i'])
core20=['2203_LIC_1019B.PV','2203_LIC_1019B.SV','2203_FIC_1009.PV','2203_PIC_1023.PV',
'2203_TIC_1285.PV','2203_FT_1040.PV','2203_FT_1003.PV','2203_FT_1004.PV','2203_FT_1005.PV',
'2203_FT_1037.PV','2203_TIC_1025.PV','2203_PIC_1028A.PV','2203_LIC_1019B.MV','2203_HIC_1019A.MV',
'2203_HIC_1019B.MV','2203_LIC_1008.PV','2203_LIC_1008.MV','2203_PIC_1004.PV','2203_PIC_1044.PV','2203_PIC_1025.PV']
def kind(c):
    if c in core20: return 'core'
    if ('ENG_U' in c) or ('SPLIT' in c) or c.endswith('.DEV'): return 'derived'
    return 'wide'
wide_idx=[j for j,c in enumerate(cols) if kind(c)=='wide']
kept_ts=pd.DatetimeIndex(np.load('/tmp/v106_widescan/aligned_162k.npz', allow_pickle=True)['kept_ts'].astype('datetime64[s]'))
wcols=[cols[j] for j in wide_idx]
raw_w=pd.read_parquet('/Users/c/Desktop/v106 垃圾箱/主数据_一分钟_1020位号_原始.parquet', columns=wcols)
in_tr=(D['split_i']==0)
mu=D['mu'].copy().astype(np.float64); sd=D['sd'].copy().astype(np.float64)
out={}
fills=0; touched=[]
for i,j in enumerate(wide_idx):
    c=cols[j]; v=D[c].astype(np.float64)
    nan=np.isnan(raw_w[wcols[i]].loc[kept_ts].astype(float).values)  # 二号配方line37逐字: isnan包裹
    m=nan & (v==0.0)
    if m.sum()==0:
        out[c]=D[c]; continue
    tr_mean=v[(~nan) & in_tr].mean()
    v[m]=tr_mean; out[c]=v; fills+=int(m.sum()); touched.append(c)
    mu[j]=v[in_tr].mean(); sd[j]=v[in_tr].std(ddof=0)
for c in cols:
    if c not in out: out[c]=D[c]
for k in ['ENG_U','aok','cols','mu','run','sd','split_i']:
    if k=='mu': out[k]=mu
    elif k=='sd': out[k]=sd
    else: out[k]=D[k]
np.savez('/tmp/v106_run4d_data.npz', **out)
print(f'run4d 建包完成: 填充{fills}位置/{len(touched)}通道 {time.time()-t0:.0f}s')
print('被填充通道:', touched)
# 验证: 核心通道bitwise不动
D2=np.load('/tmp/v106_run4d_data.npz', allow_pickle=True)
ok=all(np.array_equal(D[c],D2[c]) for c in cols if kind(c)!='wide')
print('核心+派生通道bitwise不变:', ok)
c='2203_TT_107A.PV'; j=cols.index(c)
print(f'示例统计({c}): 旧mu/sd={D["mu"][j]:.6f}/{D["sd"][j]:.6f} 新mu/sd={D2["mu"][j]:.6f}/{D2["sd"][j]:.6f} 被填充={c in touched}')
