# v106_probe_newch_sidecar.py (1207深夜): 臂L新通道6统计侧车builder(判据: 预注册_新通道臂L_1207.md)
# 6条真新通道×6统计 -> assets/newch36.npz; 布局=[train锚行; val锚行; test锚行](152531,36), z统计=train块, 块头护栏零填
import numpy as np, json, time
from numpy.lib.stride_tricks import sliding_window_view
import pyarrow.parquet as pq
t0=time.time()
RAW='/Users/c/Desktop/v106 垃圾箱/主数据_一分钟_1020位号_原始.parquet'
NEWCH=['2203_PT_1023.PV','2203_PT_1024.PV','2203_FT_1021.PV','2203_FT_1022.PV','2203_PT_1025.PV','2203_LT_1009A.PV']
lab=pq.read_table('/Users/c/Desktop/v106 审阅/分钟标签_全时间轴.parquet',columns=['剔除']).column('剔除').to_pylist()
keep=np.array([not(x) if x is not None else False for x in lab])
assert keep.sum()==162013
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
run=f['run']; aok=f['aok']; split=f['split_i']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)   # 与正典tokmech逐字同定义
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
tb=pq.read_table(RAW,columns=NEWCH)
S=[]
for c in NEWCH:
    al=tb.column(c).to_numpy()[keep].astype(np.float32)   # 全时轴162013
    assert np.isfinite(al).mean()>0.99, f'{c}有效率不足'
    al=np.nan_to_num(al,nan=0.0)
    w=sliding_window_view(al,121)
    last=w[:,-1]
    fs=np.zeros((len(al),6),np.float32)
    fs[120:]=np.stack([last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)],1).astype(np.float32)
    S.append(fs)
    print(f'{c}: 特征就绪 量级[{np.nanmin(al):.3f},{np.nanmax(al):.3f}]',flush=True)
S=np.concatenate(S,1)   # (162013,36) 全时轴绝对索引
assert S.shape==(162013,36)
assert np.isfinite(S).all()
import os
os.makedirs('/Users/c/v106_github/assets',exist_ok=True)
np.savez('/Users/c/v106_github/assets/newch36.npz',S=S,cols=np.array(NEWCH))
print(f'落盘 assets/newch36.npz {S.shape} 绝对索引布局  {time.time()-t0:.0f}s')
