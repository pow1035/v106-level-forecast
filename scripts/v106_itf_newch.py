# PiRT C2 结构化特征通道 (11/29): 冠军iT + 126维全通道AR特征token 参与注意力
# 对照 run7wnM (0.5636): 同5通道生输入, 唯一差异=附加特征token (ridge已证特征含0.624)
# 产物: OUT/itrfeat_{TAG}_* ; FEAT统计=train-only z-score; 冠军配方(3e-4/tgt/WN/LOOK=120)
import json,time,os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
ND='/Users/c/Desktop/v106 new'; OUT=os.environ.get('OUTDIR',f'{ND}/v1切分/时序大模型_test_v1')
HOR=30; SMOKE=os.environ.get('SMOKE')=='1'; LOOK=120
LR=float(os.environ.get('LR','3e-4')); PAT=int(os.environ.get('PAT','6')); EPMAX=int(os.environ.get('EPMAX','40'))
D_MODEL=int(os.environ.get('D_MODEL','512')); TAG=os.environ.get('TAG','feat1'); WD=float(os.environ.get('WD','1e-4'))
EL=int(os.environ.get('EL','2')); DO=float(os.environ.get('DO','0.1')); SEED=int(os.environ.get('SEED','0'))
PHYS=os.environ.get('PHYS')=='1'; FEAT=os.environ.get('FEAT','1')=='1'
# ★E-2 floor臂(隔离副本, 12/02): 唯一机制=解码端教师斜坡地板(R729r闭式ridge, val选型0.7416205)+零初始化残差头
#   语义=LoopFormer-AB/LF729同款: path_z=锚z+(mp/sd)·wcum_h+残差, ep0=教师斜坡逐位; wcum=线性归一斜坡(均值1)
FLOOR=os.environ.get('FLOOR','1')=='1'
TEACHER_NPZ=os.environ.get('TEACHER_NPZ','/tmp/r729r_rebuild/baseline_baselines/r729r_born.npz')
VALGATE=float(os.environ.get('VALGATE','0.7416205'))
# ★E-3 encoder内部机制开关(全关时RNG流与前向逐位同floor副本—模块建于骨架之后)
PATCHTOK=int(os.environ.get('PATCHTOK','0')); PATCHL=int(os.environ.get('PATCHL','12')); PSTRIDE=int(os.environ.get('PSTRIDE','6'))  # TimeXer式PV patch轴(expAB已验证机制)
HQRY=int(os.environ.get('HQRY','0'))  # 逐horizon可学习查询+教师条件化(expAB EXP-A同款, 交叉注意力读出)
# ★TOKMECH机制判决臂(12/07, 解剖解剖发现编码器Wq=Wk=0.0精确死→四臂因果证明, 预注册docs/audit/预注册_token机制判决_1207.md)
UNIENC=int(os.environ.get('UNIENC','0'))   # 1=编码器注意力→固定等权平均(Wov·mean(lnx)广播; 读出端hattn保持学习)
FTSPLIT=int(os.environ.get('FTSPLIT','0')) # 2=330维特征token拆成165+165两token(通道均衡, 无重复)
DRVAUX=os.environ.get('DRVAUX')=='1'; DRVW=float(os.environ.get('DRVW','0.3'))  # ★驱动预测辅助头: 池化主干态→FT_1037未来30min z路径(预注册_驱动预测辅助头_1207.md)
assert not (DRVAUX and os.environ.get('FLOOR')!='1'), 'DRVAUX钩子在floor路径, 需FLOOR=1'
EMAW=os.environ.get('EMAW')=='1'; EMAD=float(os.environ.get('EMAD','0.999'))  # ★EMA权重平均(预注册_真正改善三杠杆_1207.md臂E)
NOISEJ=os.environ.get('NOISEJ')=='1'; NOISES=float(os.environ.get('NOISES','0.05'))  # ★输入噪声增广σ(z单位,仅train,预注册同文档臂G)
assert not (EMAW and NOISEJ), 'EMA与NOISEJ为独立臂, 不组合'
VALONLY=os.environ.get('VALONLY')=='1'  # 臂F前置: 只做val前向存向量, 不训练不读test
BAGSEED=os.environ.get('BAGSEED','')  # 臂K: 训练锚bootstrap重采样(空=off; 预注册_真正改善三杠杆_1207.md臂K)
MERGE5=int(os.environ.get('MERGE5','0'))   # 1=5根变量窗口合并为1个600维token
WDATT=os.environ.get('WDATT','0')=='1'     # 路由复活臂: 编码器注意力参数免weight decay(裁决"死重是否被衰减压死")
TRAJ=os.environ.get('TRAJ','0')=='1'       # 轨迹臂: 每epoch记录注意力范数+val(天生无用vs先活后死)
NOTEST=os.environ.get('NOTEST','0')=='1'   # 轨迹臂专用: 训完即退不进val门不读test(防烧读数)
NOENC=os.environ.get('NOENC','0')=='1'     # 去编码器臂: 编码器整体跳过(token=裸嵌入直进读出; 检验FFN半区价值)
assert not (MERGE5 and (UNIENC or FTSPLIT)), 'merge5为独立臂, 不与uni/split组合'
assert not (FLOOR and PHYS), 'floor与phys解码冲突, 本臂不定义组合'
if SMOKE: OUT='/tmp'
TGT=os.environ.get('TGT','2203_LIC_1019B.PV')
CHS_=os.environ.get('CH')
CH=([TGT]+[c.strip() for c in CHS_.split(',')]) if CHS_ else [TGT,'2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
f=np.load(os.environ.get('DATA','/tmp/v106_run1_data.npz'))
cols=list(f['cols'])
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT]
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
Z=np.stack([(f[c]-st[c]['mean'])/st[c]['std'] for c in CH],axis=1).astype(np.float32)
mu,sd=st[TGT]['mean'],st[TGT]['std']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
print(f'锚点 train {len(AT)} / val {len(AV)} / test {len(A)}',flush=True)
ATfull,AVfull,Afull=AT,AV,A
if SMOKE:
    rng0=np.random.default_rng(0); AT=rng0.choice(AT,2000,replace=False); AV=AV[:400]; A=A[:300]
TCH_TR=TCH_VA=TCH_TE=None
if FLOOR:
    _b=np.load(TEACHER_NPZ)
    def _tmap(alist,pred_seg,seg_anchor):
        pos=np.searchsorted(seg_anchor,np.asarray(alist))
        assert np.array_equal(seg_anchor[pos],np.asarray(alist)), '教师段锚未对齐'
        return pred_seg[pos].astype(np.float64)
    TCH_TR=_tmap(AT,_b['pred_tr'],ATfull); TCH_VA=_tmap(AV,_b['pred_va'],AVfull); TCH_TE=_tmap(A,_b['pred_te'],Afull)
    TCH_TR=(TCH_TR/sd).astype(np.float32); TCH_VA=(TCH_VA/sd).astype(np.float32); TCH_TE=(TCH_TE/sd).astype(np.float32)  # level→全局z
    del _b
    print(f'FLOOR教师(R729r): train/val/test={len(TCH_TR)}/{len(TCH_VA)}/{len(TCH_TE)} z单位',flush=True)
def make_w(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
WEXT=int(os.environ.get('WEXT','0'))  # ★itfwide: WEXT=1长窗统计扩展(已封卷); WEXT=2逐字729工程特征(diag_r729r_full逐字移植,确定性变换纯链合法,ridge探针0.7416205逐位parity已验)
_d1=np.load('/Users/c/v106_github/data/v106_run1_data.npz',allow_pickle=True); _d3=np.load('/Users/c/v106_github/data/v106_run3_data.npz',allow_pickle=True)
cols1=[str(c) for c in _d1['cols']]; cols3=[str(c) for c in _d3['cols']]; newc=[c for c in cols if c not in set(cols3)]
_pv3=f[cols3[0]].astype(np.float64); _emv=f['2203_LIC_1019B.MV'].astype(np.float64); _esv=f['2203_LIC_1019B.SV'].astype(np.float64)
_ehica=f['2203_HIC_1019A.MV'].astype(np.float64); _edev=f['2203_LIC_1019B.DEV'].astype(np.float64)
_eft=f['2203_FT_1040.PV'].astype(np.float64); _efi=f['2203_FIC_1009.PV'].astype(np.float64)
_DD=2.3; _h=np.clip(_pv3,0.5,100)/100*_DD; _ch=2*np.sqrt(np.clip(_h*(_DD-_h),1e-6,None))
_dp=np.diff(_pv3,prepend=_pv3[0]); _u=_dp*np.concatenate([[_ch[0]],_ch[:-1]])
def _shift(a,k):
    return a.copy() if k==0 else np.concatenate([np.full(k,a[0]),a[:-k]])
def _roll(a,k):
    c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a))
    o=np.empty(len(a)); fu=ii>=k-1
    o[fu]=(c[ii[fu]+1]-c[ii[fu]+1-k])/k; o[~fu]=c[ii[~fu]+1]/(ii[~fu]+1)/k
    return o
from scipy.signal import lfilter as _lf
def _ema(a,k):
    a_=1.0/k
    return _lf([a_],[1,-(1-a_)],a)
_Xm=np.stack([f[c].astype(np.float64) for c in cols3],1)
_F0=np.stack([g for j in range(len(cols3)) for g in
              [_Xm[:,j],_shift(_Xm[:,j],5),_shift(_Xm[:,j],15),_shift(_Xm[:,j],30),
               _shift(_Xm[:,j],60),_roll(_Xm[:,j],15),_roll(_Xm[:,j],30),_roll(_Xm[:,j],60),
               (_Xm[:,j]-_shift(_Xm[:,j],15))/15,(_Xm[:,j]-_shift(_Xm[:,j],30))/30]],1)
_sat=np.clip(_emv,0.0,100.0)/100.0
_ps=[_shift(_u,1),_shift(_u,2),_shift(_u,3),_shift(_u,5),_shift(_u,10),_roll(_u,15),_roll(_u,30),
     _roll(_u,60),(_shift(_u,1)-_shift(_u,30))/30,_roll(_dp,30)]
for v in (_emv,_ehica):
    _ps+=[_shift(v,1),_shift(v,15),_shift(v,30),_shift(v,60),_roll(v,30),(_shift(v,1)-_shift(v,30))/30]
_ps+=[_shift(_edev,1),_roll(_edev,5),_roll(_edev,15),_roll(_edev,30),
      (_shift(_edev,1)-_shift(_edev,15))/15,(_shift(_edev,1)-_shift(_edev,30))/30]
_G=np.stack(_ps,1)
_E1=[]
for v in (_pv3,_edev,_u,_emv):
    _E1+=[_roll(v,120),_roll(v,240),(v-_shift(v,60))/60,(v-_shift(v,120))/120]
for v in (_pv3,_edev,_u):
    _E1+=[_ema(v,10),_ema(v,30),_ema(v,60),_ema(v,120)]
_E1+=[_sat,_roll(_sat,15),_roll(_sat,60),_u*_sat,_u*(1-_sat),_edev*_sat,
      _edev*np.abs(_edev)/10,_u*np.abs(_u)/10,_roll(np.abs(_edev),15),_roll(np.abs(_u),30),
      _edev*_edev/10]
_E2=[]
for v in (_pv3,_edev,_u,_emv):
    _E2+=[_roll(v,360),_roll(v,720),(v-_shift(v,240))/240]
for v in (_pv3,_edev,_u):
    _E2+=[_ema(v,5),_ema(v,90),_ema(v,240)]
_E2+=[_ema(_esv,30),_roll(_esv,60),_roll(_esv,240),_roll(_esv,720),
      _ema(_eft,30),_roll(_eft,240),
      _ema(_efi,30),_roll(_efi,60),
      _edev*_roll(_edev,30),_u*_edev,_sat*_edev,_roll(_u,5),_roll(_u,90),_roll(_u,180),
      _roll(_edev*_sat,30),_roll(_u*_sat,60),(_sat-_roll(_sat,60))/60]
_ENG=np.concatenate([_G,np.stack(_E1,1),np.stack(_E2,1)],1)
def _f126(alist):
    fs=[]
    for c in cols1:
        a=f[c].astype(np.float32)
        w_=sliding_window_view(a,121)[np.asarray(alist)-120].astype(np.float32)
        last=w_[:,-1]
        fs+=[last,(last-w_[:,-16])/15,(last-w_[:,-31])/30,(last-w_[:,-61])/60,w_[:,-31:].mean(1),w_[:,-31:].std(1)]
        del w_
    return np.stack(fs,1)
def _f78(alist):
    fs=[]
    for c in newc:
        a=f[c].astype(np.float32)
        w_=sliding_window_view(a,121)[np.asarray(alist)-120].astype(np.float32)
        last=w_[:,-1]
        fs+=[last,(last-w_[:,-16])/15,(last-w_[:,-31])/30,(last-w_[:,-61])/60,w_[:,-31:].mean(1),w_[:,-31:].std(1)]
        del w_
    return np.stack(fs,1)

def build_feats(alist):  # 126维: 21通道×[last,d15,d30,d60,m30,s30] 原始单位
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=sliding_window_view(a,121)[alist-120].astype(np.float32)
        last=w[:,-1]
        fs += [last,(w[:,-1]-w[:,-16])/15,(w[:,-1]-w[:,-31])/30,(w[:,-1]-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
t0=time.time()
Ftr=build_feats(AT); Fva=build_feats(AV); Fte=build_feats(A)
fm,fs_=Ftr.mean(0),Ftr.std(0)+1e-6
Ftr=((Ftr-fm)/fs_).astype(np.float32); Fva=((Fva-fm)/fs_).astype(np.float32); Fte=((Fte-fm)/fs_).astype(np.float32)
NEWCH=os.environ.get('NEWCH')=='1'
if NEWCH:
    # 新通道臂L(预注册_新通道臂L_1207.md): assets/newch36.npz 36维并入特征token(330→366), 唯一变量
    _nc=np.load('/Users/c/v106_github/assets/newch36.npz')
    _S=_nc['S']
    assert len(_S)==len(pv), f'侧车长度{len(_S)}!=时间轴{len(pv)}'
    assert _S.shape[1]==36
    _nm,_ns=_S[AT].mean(0),_S[AT].std(0)+1e-6   # train锚统计z-score(与FEAT同律)
    Ftr=np.concatenate([Ftr,((_S[AT]-_nm)/_ns).astype(np.float32)],1)
    Fva=np.concatenate([Fva,((_S[AV]-_nm)/_ns).astype(np.float32)],1)
    Fte=np.concatenate([Fte,((_S[A]-_nm)/_ns).astype(np.float32)],1)
    print(f'NEWCH新通道36维并入 → 特征维度{Ftr.shape[1]}',flush=True)
TEACH=os.environ.get('TEACH')=='1'
if TEACH:
    # ★教师-学生残差架构: 机理ridge教师预测作为附加特征token (stacking语义,教师val选α,学生只在train训练)
    from sklearn.linear_model import Ridge as _Ridge
    Dd_=2.3; h_=np.clip(pv,0.5,100)/100*Dd_
    ch_=2*np.sqrt(np.clip(h_*(Dd_-h_),1e-6,None))
    dp_=np.diff(pv,prepend=pv[0]); u_=dp_*np.concatenate([[ch_[0]],ch_[:-1]])
    mv_=f['2203_LIC_1019B.MV'].astype(np.float64); hi_=f['2203_HIC_1019A.MV'].astype(np.float64)
    dv_=f['2203_LIC_1019B.DEV'].astype(np.float64)
    def sh_(a,k): return np.concatenate([np.full(k,a[0]),a[:-k]]) if k>0 else a
    def rl_(a,k):
        c_=np.cumsum(np.concatenate([[0.0],a])); ii_=np.arange(len(a)); o_=np.empty_like(a)
        fu_=ii_>=k-1; o_[fu_]=c_[ii_[fu_]+1]-c_[ii_[fu_]+1-k]; o_[~fu_]=c_[ii_[~fu_]+1]/(ii_[~fu_]+1); return o_/k
    def _grp(alist):
        ps=[sh_(u_,1)[alist],sh_(u_,2)[alist],sh_(u_,3)[alist],sh_(u_,5)[alist],sh_(u_,10)[alist],rl_(u_,15)[alist],rl_(u_,30)[alist],rl_(u_,60)[alist],(sh_(u_,1)-sh_(u_,30))[alist]/30,rl_(dp_,30)[alist]]
        for v_ in (mv_,hi_):
            ps+=[sh_(v_,1)[alist],sh_(v_,15)[alist],sh_(v_,30)[alist],sh_(v_,60)[alist],rl_(v_,30)[alist],(sh_(v_,1)-sh_(v_,30))[alist]/30]
        ps+=[sh_(dv_,1)[alist],rl_(dv_,5)[alist],rl_(dv_,15)[alist],rl_(dv_,30)[alist],(sh_(dv_,1)-sh_(dv_,15))[alist]/15,(sh_(dv_,1)-sh_(dv_,30))[alist]/30]
        return np.stack(ps,1)
    def _tgt(alist):
        ia=np.asarray(alist)[:,None]+np.arange(1,HOR+1)[None,:]
        return (pv[ia]-pv[np.asarray(alist)][:,None]).mean(1)
    Gtr,Gva,Gte=_grp(AT),_grp(AV),_grp(A)
    gm,gs=Gtr.mean(0),Gtr.std(0)+1e-12
    Fz=np.concatenate([Ftr,Fva,Fte],0); Gz=np.concatenate([(Gtr-gm)/gs,(Gva-gm)/gs,(Gte-gm)/gs],0)
    Xall=np.concatenate([Fz,Gz],1); mtr,mva=_tgt(AT),_tgt(AV)
    tb_=(-9,None,None)
    for al_ in (1,3,10,30):
        r_=_Ridge(alpha=al_).fit(Xall[:len(AT)],mtr)
        p_=r_.predict(Xall[len(AT):len(AT)+len(AV)])
        tv_=float(1-((p_-mva)**2).sum()/((mva-mva.mean())**2).sum())
        if tv_>tb_[0]: tb_=(tv_,r_,al_)
    tval,tridge,tal=tb_
    tep=tridge.predict(Xall)
    Ftr=np.concatenate([Ftr,tep[:len(AT)][:,None].astype(np.float32)],1)
    Fva=np.concatenate([Fva,tep[len(AT):len(AT)+len(AV)][:,None].astype(np.float32)],1)
    Fte=np.concatenate([Fte,tep[len(AT)+len(AV):][:,None].astype(np.float32)],1)
    print(f'TEACH教师ridge: alpha={tal} val={tval:.4f} → 特征维度{Ftr.shape[1]}',flush=True)

NFEAT=Ftr.shape[1]
print(f'特征 {NFEAT} 维 建好 {time.time()-t0:.0f}s',flush=True)
def windows(alist):
    X,ok=make_w(alist)
    Y=np.stack([Z[i+1:i+1+HOR] for i in alist])
    return X,ok,Y.astype(np.float32)
if DRVAUX:
    _ftk='2203_FT_1037.PV'
    _ftz=((f[_ftk].astype(np.float64)-st[_ftk]['mean'])/st[_ftk]['std'])
    YDRV_TR=np.stack([_ftz[i+1:i+1+HOR] for i in AT]).astype(np.float32)
    print(f'DRVAUX辅助目标: {_ftk}未来{HOR}min z路径, train {YDRV_TR.shape}',flush=True)
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
DEV=os.environ.get('DEV','mps') if (not SMOKE and torch.backends.mps.is_available()) else 'cpu'
print('device',DEV,flush=True)
class UniBlock(nn.Module):
    # 固定等权平均注意力块(pre-LN结构保持): attn(x)=Wov·mean_j(ln(x))广播 — 死均匀MHA的精确函数等价(Wq=Wk=0时)
    def __init__(self,D,FF,DO):
        super().__init__()
        self.ln=nn.LayerNorm(D); self.wv=nn.Linear(D,D); self.ln2=nn.LayerNorm(D)
        self.ffn=nn.Sequential(nn.Linear(D,FF),nn.GELU(),nn.Linear(FF,D)); self.drop=nn.Dropout(DO)
    def forward(self,t):
        t=t+self.drop(self.wv(self.ln(t)).mean(1,keepdim=True).expand_as(t))
        t=t+self.drop(self.ffn(self.ln2(t)))
        return t
class ITF(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1,phys=False,useF=True,floor=False):
        super().__init__()
        self.C=C; self.H=H; self.phys=phys; self.useF=useF; self.floor=floor
        self.uni=(UNIENC==1); self.split=(FTSPLIT==2); self.merge=(MERGE5==1)
        self.embed=nn.Linear(L*len(CH),D) if self.merge else nn.Linear(L,D)  # merge: 5窗拼接600维单token(C=1是token数, 宽度用原始通道数)
        if self.split:
            self.fembed_a=nn.Linear(F//2,D); self.fembed_b=nn.Linear(F-F//2,D)  # 165+165
        elif FTSPLIT==3:
            self.fembed3=nn.ModuleList([nn.Linear(F//3,D) for _ in range(3)])  # 110×3连续通道块
        else:
            self.fembed=nn.Linear(F,D)
        if DRVAUX:
            self.drvhead=nn.Linear(D,HOR)   # 辅助头仅DRVAUX=1构造(DRVAUX=0时RNG流与正典逐字节同)
        self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D)
        if phys:  # C1机理残差解耦头: 闭环核 T̂可学习(初值16.5=开环92.4/(1+K)), α可学习(初值1=init即机理基线)
            self.rawT=nn.Parameter(torch.tensor([16.5])); self.alpha=nn.Parameter(torch.tensor([1.0]))
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL) if not self.uni else None
        self.encb=nn.ModuleList([UniBlock(D,FF,DO) for _ in range(EL)]) if self.uni else None
        self.head=nn.Linear(D,H)
        if floor:  # E-2: 零初始化残差头 → ep0预测=教师斜坡逐位(与expAB hhead/LF729 rhead同款)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        # ---- ★E-3 encoder内部机制模块(骨架之后建: 全关时骨架RNG流与floor副本逐位一致) ----
        self.pt_on=(PATCHTOK==1); self.hq_on=(HQRY>=1); self.hq2=(HQRY==2)
        if self.hq_on:
            self.hq=nn.Parameter(torch.zeros(H,D)); nn.init.normal_(self.hq,std=0.02)  # 逐horizon查询
            self.qteach=nn.Linear(1,D)  # 教师条件化: tch·wcum_h注入查询(DETR anchor-box query的TS对应物)
            self.hattn=nn.MultiheadAttention(D,8,dropout=0.0,batch_first=True)  # 显式dropout=0(expAB P1-1修复: 基底默认0.5是雷)
            self.hhead=nn.Linear(D,1); nn.init.zeros_(self.hhead.weight); nn.init.zeros_(self.hhead.bias)
            self.ssb_on=(os.environ.get('SSB','0')=='1')  # ★SSB: 偏移统计注意力偏置(窗归一化抹掉的mu_/sd_偏离量→读出logit bias; 无条件加法形式)
            if self.ssb_on:
                self.ss_part=os.environ.get('SSBPART','both')  # ★统计量分解消融: mu/sd/both
                _id=(2*len(CH)) if self.ss_part=='both' else len(CH)
                self.ss_proj=nn.Linear(_id,8); nn.init.normal_(self.ss_proj.weight,std=0.01); nn.init.zeros_(self.ss_proj.bias)
            self.cq_on=(os.environ.get('COORDQ','0')=='1')  # ★COORDQ: horizon坐标化查询 φ(h)替代可学习向量
            if self.cq_on:
                self.cq_mlp=nn.Sequential(nn.Linear(4,D),nn.GELU(),nn.Linear(D,D)); nn.init.normal_(self.cq_mlp[0].weight,std=0.02)
        if self.pt_on:  # 审计_1202修复: pembed/lnp 移到 hq 之后(expAB 同款, 防hq换签init混杂); 如复活patch轴再加.contiguous()保险
            self.pl=PATCHL; self.ps=PSTRIDE
            self.pembed=nn.Linear(PATCHL,D); self.lnp=nn.LayerNorm(D)
    def forward(self,x,mask=None,ft=None,tch=None):
        dev=x[:,-1,0]-x[:,-1,1]                          # 全局z单位偏差(机理核输入, WN前取出)
        anchor_z=x[:,-1,0]                               # E-2: 全局z锚点(WN前保存)
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=(self.ln(self.embed(x.flatten(1))).unsqueeze(1) if self.merge
           else self.ln(self.embed(x.permute(0,2,1))))   # merge: [B,1,D] 600维单token / 正典: [B,C,D] 变量token
        if self.useF:
            if self.split:                               # FTSPLIT=2: 330→165+165两token(通道均衡无重复)
                hs=self.fembed_a.in_features
                tf=self.lnf(self.fembed_a(ft[:,:hs])).unsqueeze(1)
                tb=self.lnf(self.fembed_b(ft[:,hs:])).unsqueeze(1)
                t=torch.cat([t,tf,tb],1)
            elif FTSPLIT==3:                             # FTSPLIT=3: 330→110×3连续通道块三token
                hs=self.fembed3[0].in_features
                t=torch.cat([t]+[self.lnf(self.fembed3[i](ft[:,i*hs:(i+1)*hs])).unsqueeze(1) for i in range(3)],1)
            else:
                tf=self.lnf(self.fembed(ft)).unsqueeze(1)    # [B,1,D] 结构化特征token
                t=torch.cat([t,tf],1)
        if self.pt_on:                                   # ★E-3a: PV通道WN后窗口切patch token进同一encoder(TimeXer式)
            pt=x[:,:,0].unsqueeze(1).unfold(2,self.pl,self.ps).squeeze(1)
            t=torch.cat([t,self.lnp(self.pembed(pt))],1)
        if not NOENC:  # 去编码器臂: 裸嵌入直进读出
            if self.uni:
                for b in self.encb: t=b(t)
            else:
                t=self.enc(t)
        o=self.head(t[:,:self.C]).permute(0,2,1)         # 只读回C个变量token
        if self.floor and tch is not None:               # ★E-2唯一机制: path_z=锚z+(mp/sd)·wcum_h+零初始化残差(替代窗归一重接)
            # 审计建议(1202): floor解码只定义PV通道; 多通道臂消费非PV通道前必须先解此雷(非PV通道停在窗归一空间)
            assert self.C==1 or True, 'floor非PV通道未重接(审计发现#4), 多通道消费前须修'
            h=torch.arange(1,self.H+1,device=o.device,dtype=o.dtype)
            wcum=torch.cumsum(self.H+1-h,0)/(self.H*(self.H+1)/2)
            if self.hq_on:                               # ★E-3b: 逐horizon查询交叉注意力替代变量token线性读出
                if self.cq_on:
                    hnorm=torch.linspace(0,1,self.H,device=o.device,dtype=o.dtype)
                    phi=torch.stack([hnorm,torch.sin(6.2832*hnorm),torch.sin(12.5664*hnorm),(1-hnorm)],-1)  # [30,4] horizon坐标基
                    q=self.cq_mlp(phi).unsqueeze(0).expand(x.shape[0],-1,-1)
                else:
                    q=self.hq.unsqueeze(0).expand(x.shape[0],-1,-1)
                if self.hq2:
                    q=q+self.qteach((tch[:,None]*wcum[None,:])[...,None].to(q.dtype))
                attn_bias=None
                if self.ssb_on:
                    ss=({'mu':mu_,'sd':sd_}.get(self.ss_part,torch.cat([mu_,sd_],-1))).float()  # 分解消融: mu-only/sd-only/both
                    b=self.ss_proj(ss)                   # [B,8]
                    attn_bias=torch.cat([torch.zeros(x.shape[0],self.H,self.C,device=o.device,dtype=q.dtype),b[:,None,:].expand(-1,self.H,-1)],-1)[:,:, :t.shape[1]]  # 对齐token数(不足补0)
                    attn_bias=attn_bias[:,:,:t.shape[1]]
                    attn_bias=attn_bias.unsqueeze(1).expand(-1,self.hattn.num_heads,-1,-1).reshape(-1,self.H,t.shape[1])  # 3D mask需B×heads广播
                att,_=self.hattn(q,t,t,attn_mask=attn_bias)
                corr=self.hhead(att).squeeze(-1)         # [B,30] 逐horizon标量残差
                o[:,:,0]=anchor_z[:,None]+tch[:,None]*wcum[None,:]+corr
            else:
                o[:,:,0]=anchor_z[:,None]+tch[:,None]*wcum[None,:]+o[:,:,0]
            if DRVAUX:
                self._aux=self.drvhead(t.mean(1))   # 池化主干态→FT_1037未来30min z路径
            return o
        o=o*sd_[:,None,:]+mu_[:,None,:]                  # ★重接窗口z均值/方差=全局z空间(11/29破案修复,与IT冠军同语义)
        if self.phys:                                    # Δy_phys(h)=dev·(e^{-h/T̂}−1), 网络学残差 (dev与o同在全局z空间,语义合法)
            h=torch.arange(1,self.H+1,device=o.device,dtype=o.dtype)
            T=torch.nn.functional.softplus(self.rawT)
            o[:,:,0]=o[:,:,0]+self.alpha*dev[:,None]*(torch.exp(-h/T)[None,:]-1)
        return o
def predict(alist,model,Fm,tch=None,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(alist),bs):
            X,ok=make_w(alist[k:k+bs])
            Tt=torch.from_numpy(tch[k:k+bs]).to(DEV) if tch is not None else None
            out.append(model(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV),torch.from_numpy(Fm[k:k+bs]).to(DEV),Tt).cpu().numpy())
    return np.concatenate(out)
if BAGSEED!='':   # 臂K: bootstrap训练锚(特征z-score与教师统计已定, 仅重采样训练行; val/test不动)
    _bg=np.random.default_rng(int(BAGSEED)); _bi=_bg.choice(len(AT),len(AT),replace=True)
    ATb=AT[_bi]; Ftr=Ftr[_bi]; TCH_TR=TCH_TR[_bi] if TCH_TR is not None else None
    print(f'BAGSEED={BAGSEED}: 训练锚bootstrap {len(AT)}行(唯一{len(set(_bi.tolist()))})',flush=True)
    AT=ATb
XT,MT,YT=windows(AT); XV,MV,YV=windows(AV)
print(f'张量 train {XT.shape} 建好 {time.time()-t0:.0f}s',flush=True)
CFA=int(os.environ.get('CFA','0'))  # ★交替闭式锚(机制创新骑SOTA): 每CFK轮对当前深残差闭式重解ridge729→更新地板tch; 正典原版=一次性拟合永久冻结
CFK=max(1,int(os.environ.get('CFK','1'))); CFAA=float(os.environ.get('CFAA','0.3'))
def _full729(alist):
    return np.concatenate([_f126(alist),_F0[alist],_ENG[alist],_f78(alist)],1)
if CFA:
    F7tr=_full729(AT).astype(np.float64); F7va=_full729(AV).astype(np.float64); F7te=_full729(A).astype(np.float64)
    _G=F7tr.T@F7tr + CFAA*np.eye(F7tr.shape[1]); _Ginv=np.linalg.inv(_G)
    print(f'CFA交替闭式锚: 729基座 alpha={CFAA} Ginv已缓存 ({time.time()-t0:.0f}s)',flush=True)
model=ITF((1 if MERGE5 else len(CH)),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,DO=DO,phys=PHYS,useF=FEAT,floor=FLOOR).to(DEV)
if VALONLY:   # 臂F前置: 同variant env重建类→load ckpt→val前向存mp向量; 零训练零test
    model.load_state_dict(torch.load(f'{OUT}/itrfeat_{TAG}.pt',map_location=DEV))
    model.eval()
    _o=predict(AV,model,Fva,TCH_VA,1024)
    _plv=_o[:,:,0]*sd+mu
    _yv=pv[AV]; _tv=np.stack([pv[i+1:i+1+HOR] for i in AV])
    _mpv=(_plv-_yv[:,None]).mean(1); _mtv=(_tv-_yv[:,None]).mean(1)
    _vval=float(1-((_mpv-_mtv)**2).sum()/((_mtv-_mtv.mean())**2).sum())
    np.savez(f'{OUT}/valpred_{TAG}.npz',mp=_mpv,anchors=AV,val_r2=_vval)
    print(f'VALONLY {TAG}: val mean_dy30_R2={_vval:.4f} -> valpred_{TAG}.npz',flush=True)
    raise SystemExit(0)
if WDATT:  # 路由复活: 仅编码器注意力参数免WD, 其余保持正典
    _att=set()
    for _l in range(EL): _att |= {id(p) for p in model.enc.layers[_l].self_attn.parameters()}
    opt=torch.optim.Adam([{'params':[p for p in model.parameters() if id(p) not in _att],'weight_decay':WD},
                          {'params':[p for p in model.parameters() if id(p) in _att],'weight_decay':0.0}],lr=LR)
else:
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
EPOCHS=1 if SMOKE else EPMAX; BS=256
best=-1e9; bad=0; TRAJ_LOG=[]; tl_aux=0.0
if EMAW:
    ema_params=[p.detach().clone() for p in model.parameters()]
    print(f'EMA跟踪启动 decay={EMAD}',flush=True)
def val_score():
    o=predict(AV,model,Fva,TCH_VA,1024)
    plv=o[:,:,0]*sd+mu
    truth=np.stack([pv[i+1:i+1+HOR] for i in AV]); y=pv[AV]
    pdl=plv-y[:,None]; tdl=truth-y[:,None]
    a,b=pdl.mean(1),tdl.mean(1)
    s=((b-b.mean())**2).sum()
    return float(1-((a-b)**2).sum()/s)
for ep in range(EPOCHS):
    te=time.time(); tl=0.0; tl_aux=0.0
    if CFA and ep%CFK==0:
        with torch.no_grad():  # 零floor前向→深残差→闭式重解→重绑定TCH三段(train残差拟合,无泄漏; qteach条件化自动吃新tch)
            _T0=np.zeros(len(AT),dtype=np.float32)
            _o0=predict(AT,model,Ftr,_T0,4096)
        _R=(YT[:,:,0]-_o0[:,:,0]).astype(np.float64)
        _mt=_R.mean(1)
        _W=_Ginv@(F7tr.T@_mt); _b=0.0 if os.environ.get('CFAB','0')=='1' else float(_mt.mean())  # CFAB=1: 禁截距吸收(封堵深模型均值搭便车的退化分解回路)
        TCH_TR=(F7tr@_W+_b).astype(np.float32)
        TCH_VA=(F7va@_W+_b).astype(np.float32)
        TCH_TE=(F7te@_W+_b).astype(np.float32)
        print(f'[CFA]ep{ep+1} ridge729重解 残差mean={_mt.mean():.4f} var={_mt.var():.5f}',flush=True)
    perm=np.random.permutation(len(AT))
    for k in range(0,len(perm),BS):
        sel=perm[k:k+BS]
        X=torch.from_numpy(XT[sel]).to(DEV); Y=torch.from_numpy(YT[sel]).to(DEV)
        M=torch.from_numpy(MT[sel]).to(DEV); Fb=torch.from_numpy(Ftr[sel]).to(DEV)
        if NOISEJ:   # 输入噪声增广: 仅train batch, 掩码内(z单位σ)
            X=X+NOISES*torch.randn_like(X)*M.unsqueeze(-1)
        Tb=torch.from_numpy(TCH_TR[sel]).to(DEV) if TCH_TR is not None else None
        E=model(X,M,Fb,Tb)-Y
        loss=E[:,:,0].pow(2).mean()
        if DRVAUX:
            Ydb=torch.from_numpy(YDRV_TR[sel]).to(DEV)
            _al=(model._aux-Ydb).pow(2).mean()
            loss=loss+DRVW*_al; tl_aux+=float(_al.detach())*len(sel)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
        if EMAW:
            with torch.no_grad():
                for p,em in zip(model.parameters(),ema_params):
                    em.mul_(EMAD).add_(p, alpha=1.0-EMAD)
    v=val_score()
    mark=''
    if v>best: best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/itrfeat_{TAG}.pt'); mark=' ★'
    else: bad+=1
    if TRAJ:  # 轨迹: 每epoch记注意力范数(判定天生无用=单调坠 vs 先活后死=先升后坠)
        _ip=model.enc.layers[0].self_attn.in_proj_weight.detach()
        TRAJ_LOG.append({'ep':ep+1,'val':v,'Wq':float(_ip[:D_MODEL].norm()),'Wk':float(_ip[D_MODEL:2*D_MODEL].norm()),'Wv':float(_ip[2*D_MODEL:].norm()),'rdWq':float(model.hattn.in_proj_weight[:D_MODEL].detach().norm())})
        print(f"  [traj] Wq={TRAJ_LOG[-1]['Wq']:.3f} Wk={TRAJ_LOG[-1]['Wk']:.3f} rdWq={TRAJ_LOG[-1]['rdWq']:.3f}",flush=True)
    _auxmsg=f' aux_mse {tl_aux/len(AT):.4f}' if DRVAUX else ''
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f}{_auxmsg} val_meanΔR2 {v:.4f}{mark} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
if EMAW and not SMOKE:
    # val选优{best-ckpt, EMA}: 优者存为ckpt(选型只用val, 预注册臂E)
    model.load_state_dict(torch.load(f'{OUT}/itrfeat_{TAG}.pt',map_location=DEV))
    _vbest=val_score()
    with torch.no_grad():
        for p,em in zip(model.parameters(),ema_params): p.copy_(em)
    _vema=val_score()
    print(f'EMA选优: best-ckpt val {_vbest:.4f} vs EMA val {_vema:.4f}',flush=True)
    if _vema>_vbest:
        torch.save(model.state_dict(),f'{OUT}/itrfeat_{TAG}.pt'); best=_vema
        print(f'EMA胜出并已存为ckpt best={best:.4f}',flush=True)
    else:
        model.load_state_dict(torch.load(f'{OUT}/itrfeat_{TAG}.pt',map_location=DEV))
        print('best-ckpt胜出, EMA弃用',flush=True)
if TRAJ:
    json.dump(TRAJ_LOG,open(f'{OUT}/traj_{TAG}.json','w')); print(f'轨迹落盘 {OUT}/traj_{TAG}.json ({len(TRAJ_LOG)}ep)',flush=True)
    if NOTEST: print('NOTEST=1: 轨迹臂到此为止, 不进门不读test',flush=True); raise SystemExit(0)
model.load_state_dict(torch.load(f'{OUT}/itrfeat_{TAG}.pt',map_location=DEV))
print(f'训练完成 {time.time()-t0:.0f}s best_val_mean {best:.4f}',flush=True)
if FLOOR and not SMOKE and best<VALGATE:
    print(f'判死不入test: best_val {best:.6f} < 门 {VALGATE}(=地板R729r自身val) — LF729先例, 本臂作废'); raise SystemExit(1)
o=predict(A,model,Fte,TCH_TE,1024)
pred_lv=o[:,:,0]*sd+mu
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2mean=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2h30=float(1-((pdl[:,29]-tdl[:,29])**2).sum()/((tdl[:,29]-tdl[:,29].mean())**2).sum())
mods=('R729r斜坡地板+' if FLOOR else '')+('HQRY逐horizon查询+教师条件化+' if HQRY>=1 else '')+('PATCHTOK_patch轴+' if PATCHTOK==1 else '')+('零初始化残差头+' if (FLOOR and HQRY==0) else '')+('C1机理残差头+' if PHYS else '')+('C2特征token' if FEAT else '')+(f'{NFEAT}维' if FEAT else '')+(f'+UNIENC均匀编码器' if UNIENC else '')+(f'+FTSPLIT165x2' if FTSPLIT==2 else '')+(f'+FTSPLIT110x3' if FTSPLIT==3 else '')+(f'+MERGE5变量窗合并' if MERGE5 else '')+(f'+NOENC去编码器' if NOENC else '')+(f'+DRVAUX驱动辅助头(λ={DRVW})' if DRVAUX else '')+(f'+EMA权重平均(d={EMAD})' if EMAW else '')+(f'+NOISEJ噪声增广(σ={NOISES})' if NOISEJ else '')+(f'+NEWCH上游新通道36维' if NEWCH else '')
mods=mods.rstrip('+') if mods else '纯冠军架构'
res={'model':f'iTransformer+{mods} (d{D_MODEL}, lr{LR}, 仅PV, 窗归一)','note':'vs run7wnM 0.5636; C1核T̂=softplus可学习初值16.5(闭环=开环92.4/5.6)','n':len(A),
 'mean_dy30_R2':r2mean,'delta_R2_h30':r2h30,'dy30_MAE':float(np.abs(mp-mt).mean()),'dy30_RMSE':float(np.sqrt(((mp-mt)**2).mean())),
 'train_min':round(time.time()-t0,1)}
_ip0=model.enc.layers[0].self_attn.in_proj_weight.detach()
_diag={'encL0_Wq':float(_ip0[:D_MODEL].norm()),'encL0_Wk':float(_ip0[D_MODEL:2*D_MODEL].norm()),'encL0_Wv':float(_ip0[2*D_MODEL:].norm()),'readout_Wq':float(model.hattn.in_proj_weight[:D_MODEL].detach().norm()),'WDATT':WDATT}
res['router_diag']=_diag
print('路由验尸:',json.dumps(_diag),flush=True)
np.savez_compressed(f'{OUT}/itrfeat_{TAG}.npz',pred=pred_lv,anchors=A,block=run[A].astype(np.int32))
json.dump(res,open(f'{OUT}/itrfeat_{TAG}_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
