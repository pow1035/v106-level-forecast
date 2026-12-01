# run2 npz: run1 + 工程通道 (2026-11-29)
# ENG_U      = ΔPV(t)·chord(h(t-1))  净失衡代理 (SVM01 质量守恒, chord=2√(h(D-h)), D=2.3, 严格因果)
# ENG_U_AREA = ΔPV(t)·A(h(t-1))      弓形面积权重版 (对照)
# 其余键(split_i/run/aok/cols/mu/sd)原样继承并扩列; train-only 统计
import numpy as np, os
D=np.load('/tmp/v106_run1_data.npz',allow_pickle=True)
cols=[str(c) for c in D['cols']]
pv=D[cols[0]].astype(np.float64); si=D['split_i']
Dd=2.3; h=np.clip(pv,0.5,100)/100*Dd
chord=2*np.sqrt(np.clip(h*(Dd-h),1e-6,None))
def area(h):
    th=2*np.arccos(np.clip(1-2*h/Dd,0,1)); return Dd*Dd/8*(th-np.sin(th))
A=area(h)
dpv=np.diff(pv,prepend=pv[0])
chu=np.concatenate([[chord[0]],chord[:-1]])
au=np.concatenate([[A[0]],A[:-1]])
U=dpv*chu; UA=dpv*au
tr=(si==0); tr0=tr&(np.arange(len(si))>=120)  # 锚点覆盖范围
um,us=float(U[tr].mean()),float(U[tr].std())
am,as_=float(UA[tr].mean()),float(UA[tr].std())
print(f'ENG_U train mean {um:.3e} std {us:.3e}; ENG_U_AREA {am:.3e}/{as_:.3e}')
nc=cols+['ENG_U','ENG_U_AREA']
mu=np.concatenate([D['mu'],[um,am]]); sd=np.concatenate([D['sd'],[us,as_]])
kw={c:D[c] for c in D.files if c not in ('cols','mu','sd')}
np.savez_compressed('/tmp/v106_run2_data.npz',**kw,ENG_U=U.astype(np.float64),ENG_U_AREA=UA.astype(np.float64),
    mu=mu,sd=sd,cols=np.array(nc))
print('run2 npz ready',len(nc),'通道')
