# ICDD 旗舰 v2: Integrator-Constrained Disturbance Decoder (11/29深夜, queue26开关版)
# 基底=/tmp/v106_loopformer.py(只读复制); 4个新开关默认全关=行为与原版逐位一致
# 物理硬约束: 液位=纯积分器(SVM01) → PV̂_z(τ+h) = anchor_z + cumsum(d̂)_h
#   INTG=1: head输出30步增量d̂(z单位), 积分出路径 (默认0=冠军直出路径)
#   ★v2 WLOSS=1: ElasTST对数视野加权(C5文献P0,治H5短窗): E²·w_h, w_h=ln(HOR/max(h,1)),0.1地板,归一均值=1
#   ★v2 SNAPK=K: 快照集成(B2拆解次选): val创新高存top-K快照,终局test预测等权平均(npz pred)
#   ★v2 KAPPA=1: SVM01 κ硬约束积分头(C2文献P0②,覆盖INTG语义): path=anchor+cumsum(κ·src), κ拼ft尾列
#   ★v2 RESID=2: MLP残差头(C6文献V1消融MLP臂,D→128→H,rscale=1.0,末层零初始化)
#   (RESID=1线性臂同步f1e的rscale修复: 原版缺rscale致forward AttributeError)
#   FEATSET=all126(全通道AR特征token,等re_feat1判决) | mech28(机理组A_u/B_mv/C_dev token) | none
#   DATA/CHS/MTAUX(均值Δ辅助损失)/DEV env; 语义=修复版(输出重接窗口z统计)
# 产物: loop_{TAG}_* (npz含pred level路径 + anchors 同20,152)
import json,time,os
import numpy as np
ND='/Users/c/Desktop/v106 new'; OUT=os.environ.get('OUTDIR',f'{ND}/v1切分/时序大模型_test_v1')
HOR=30; SMOKE=os.environ.get('SMOKE')=='1'; LOOK=int(os.environ.get('LOOK','120'))
LR=float(os.environ.get('LR','3e-4')); PAT=int(os.environ.get('PAT','6')); EPMAX=int(os.environ.get('EPMAX','40'))
D_MODEL=int(os.environ.get('D_MODEL','512')); TAG=os.environ.get('TAG','icdd1'); WD=float(os.environ.get('WD','1e-4'))
EL=int(os.environ.get('EL','2')); DO=float(os.environ.get('DO','0.1')); SEED=int(os.environ.get('SEED','0'))
INTG=int(os.environ.get('INTG','0')); MTLOSS=float(os.environ.get('MTAUX','0.3'))  # INTG: 0直出 1积分硬约束 2门控混合
LOOPN=int(os.environ.get('LOOPN','1')); MOE=int(os.environ.get('MOE','0')); ENTREG=int(os.environ.get('ENTREG','1')); RESID=int(os.environ.get('RESID','0')); RICH10=int(os.environ.get('RICH10','0')); KANH=int(os.environ.get('KANH','0')); TWEIGHT=float(os.environ.get('TWEIGHT','0'))  # 陡变样本加权(0=关)  # LOOPN: 权重绑定循环圈数; MOE: 0关/3机理异构专家
WLOSS=int(os.environ.get('WLOSS','0')); SNAPK=int(os.environ.get('SNAPK','0')); KAPPA=int(os.environ.get('KAPPA','0')); KDT=float(os.environ.get('KDT','1.0'))  # ★v2开关: 1对数视野加权 / K快照集成 / 1κ硬约束积分头(覆盖INTG); KDT=κ的Δt(单位=采样步,5min/步)
FEATSET=os.environ.get('FEATSET','all126'); SLOPE=int(os.environ.get('SLOPE','0')); SERIES_TOKEN=int(os.environ.get('SERIES_TOKEN','0')); CALIB=int(os.environ.get('CALIB','0')); HQRY=int(os.environ.get('HQRY','0')); TP_TOK=int(os.environ.get('TP_TOK','0')); SPEC_TOK=int(os.environ.get('SPEC_TOK','0')); DIFF_TOK=int(os.environ.get('DIFF_TOK','0')); CORR_ATTN=int(os.environ.get('CORR_ATTN','0')); MEM_LOOP=int(os.environ.get('MEM_LOOP','0')); PB_REG=float(os.environ.get('PB_REG','0')); PB_CBAR=float(os.environ.get('PB_CBAR','0.3')); PAXIS=int(os.environ.get('PAXIS','0')); MRET=int(os.environ.get('MRET','0')); MRETD=int(os.environ.get('MRETD','0')); MRET5=int(os.environ.get('MRET5','0')); FEATVIEW=int(os.environ.get('FEATVIEW','0')); EXPHEAD=int(os.environ.get('EXPHEAD','0')); EXLOSS=float(os.environ.get('EXLOSS','0.3')); PROBE_INTERNAL=int(os.environ.get('PROBE_INTERNAL','0')); PROBE_TAG=os.environ.get('PROBE_TAG','ctrl_s0'); HGBT=int(os.environ.get('HGBT','0')); HGBT_CACHE=os.environ.get('HGBT_CACHE','/tmp/v106_newresearch/slope_run/hgb_teacher.npz'); MRET5_CACHE=os.environ.get('MRET5_CACHE','/tmp/v106_newresearch/slope_run/mret_cache5.npz'); RETK=int(os.environ.get('RETK','8')); MRET_CACHE=os.environ.get('MRET_CACHE','/tmp/v106_newresearch/slope_run/mret_cache.npz'); DEV=os.environ.get('DEV','mps')  # SLOPE=1: 摘要token追加PV多窗LSQ斜率(5/10/15/30/60/120min)
CHS=os.environ.get('CH')
if SMOKE: OUT='/tmp'
TGT=os.environ.get('TGT','2203_LIC_1019B.PV')
CH=([TGT]+[c.strip() for c in CHS.split(',')]) if CHS else [TGT,'2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
f=np.load(os.environ.get('DATA','/tmp/v106_run2_data.npz'))
cols=[str(c) for c in f['cols']]
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT].astype(np.float64)
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
assert all(c in cols for c in CH), f'CH缺列: {set(CH)-set(cols)}'
Z=np.stack([(f[c].astype(np.float64)-st[c]['mean'])/st[c]['std'] for c in CH],axis=1).astype(np.float32)
mu,sd=st[TGT]['mean'],st[TGT]['std']
MOL=os.environ.get('MOL')=='1'; LOOPHEAD=int(os.environ.get('LOOPHEAD','0'))
if MOL:
    # ★LoopFormer机理算子层: token=闭环物理状态序列 (vs 原始通道token)
    devv=f['2203_LIC_1019B.DEV'].astype(np.float64)
    mvv=f['2203_LIC_1019B.MV'].astype(np.float64)
    if 'ENG_U' in f.files:
        uu=f['ENG_U'].astype(np.float64)
    else:
        _Dd=2.3; _h=np.clip(pv,0.5,100)/100*_Dd
        _c=2*np.sqrt(np.clip(_h*(_Dd-_h),1e-6,None))
        _dp=np.diff(pv,prepend=pv[0])
        uu=_dp*np.concatenate([[_c[0]],_c[:-1]])
    def rollg(a,k):
        c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a)); out=np.empty_like(a)
        full=ii>=k-1; out[full]=c[ii[full]+1]-c[ii[full]+1-k]; out[~full]=c[ii[~full]+1]/(ii[~full]+1)
        return out/k
    sarr=[f[TGT].astype(np.float64),f['2203_LIC_1019B.SV'].astype(np.float64),devv,uu,mvv,
          rollg(devv,9),rollg(devv,18),f['2203_FT_1040.PV'].astype(np.float64),f['2203_FIC_1009.PV'].astype(np.float64)]
    SNAMES=['PV','SV','dev','u','MV','devI9','devI18','FT1040','FIC1009']  # u token idx=3
    trm=(split==0); sm=np.array([a[trm].mean() for a in sarr]); ss=np.array([a[trm].std() for a in sarr])
    Z=np.stack([(a-m)/(s+1e-12) for a,m,s in zip(sarr,sm,ss)],1).astype(np.float32)
    CH=[TGT]+SNAMES[1:]
    print(f'MOL机理算子层: {len(CH)}个物理状态token (u-token idx=3, LOOPHEAD={LOOPHEAD})',flush=True)
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
print(f'锚点 train {len(AT)} / val {len(AV)} / test {len(A)}',flush=True)
if SMOKE:
    rng0=np.random.default_rng(0); AT=rng0.choice(AT,2000,replace=False); AV=AV[:400]; A=A[:300]
def make_w(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
t0=time.time()
# ---- 特征 token ----
def shiftg(a,k): return np.concatenate([np.full(k,a[0]),a[:-k]]) if k>0 else a
def rollg(a,k):
    c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a)); out=np.empty_like(a)
    full=ii>=k-1; out[full]=c[ii[full]+1]-c[ii[full]+1-k]; out[~full]=c[ii[~full]+1]/(ii[~full]+1)
    return out/k
if FEATSET=='all126':
    from numpy.lib.stride_tricks import sliding_window_view
    def build_feats(alist):
        fs=[]
        for c in cols:
            a=f[c].astype(np.float32)
            w=sliding_window_view(a,121)[alist-120].astype(np.float32)
            last=w[:,-1]
            fs += [last,(w[:,-1]-w[:,-16])/15,(w[:,-1]-w[:,-31])/30,(w[:,-1]-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
            del w
        if SLOPE:
            pv64=pv.astype(np.float64)
            for wnd in (5,10,15,30,60,120):
                k=np.arange(wnd,dtype=np.float64); k0=k-k.mean(); den=(k0**2).sum()
                sw=sliding_window_view(pv64,wnd)[alist-wnd+1].astype(np.float64)
                fs.append((sw*k0[None,:]).sum(1)/den)
        return np.stack(fs,axis=1)
elif FEATSET=='mech28':
    Dd=2.3; h_m=np.clip(pv,0.5,100)/100*Dd
    chord=2*np.sqrt(np.clip(h_m*(Dd-h_m),1e-6,None))
    dpv=np.diff(pv,prepend=pv[0]); u=dpv*shiftg(chord,1)
    mv=f['2203_LIC_1019B.MV'].astype(np.float64); hica=f['2203_HIC_1019A.MV'].astype(np.float64)
    dev=f['2203_LIC_1019B.DEV'].astype(np.float64)
    def build_feats(alist):
        parts=[shiftg(u,1)[alist],shiftg(u,2)[alist],shiftg(u,3)[alist],shiftg(u,5)[alist],shiftg(u,10)[alist],
               rollg(u,15)[alist],rollg(u,30)[alist],rollg(u,60)[alist],(shiftg(u,1)-shiftg(u,30))[alist]/30,rollg(dpv,30)[alist]]
        for chv in (mv,hica):
            parts+=[shiftg(chv,1)[alist],shiftg(chv,15)[alist],shiftg(chv,30)[alist],shiftg(chv,60)[alist],rollg(chv,30)[alist],(shiftg(chv,1)-shiftg(chv,30))[alist]/30]
        parts+=[shiftg(dev,1)[alist],rollg(dev,5)[alist],rollg(dev,15)[alist],rollg(dev,30)[alist],
                (shiftg(dev,1)-shiftg(dev,15))[alist]/15,(shiftg(dev,1)-shiftg(dev,30))[alist]/30]
        return np.stack(parts,axis=1)
else:
    build_feats=None
if build_feats is not None:
    Ftr=build_feats(AT); Fva=build_feats(AV); Fte=build_feats(A)
    fm,fs_=Ftr.mean(0),Ftr.std(0)+1e-6
    Ftr=((Ftr-fm)/fs_).astype(np.float32); Fva=((Fva-fm)/fs_).astype(np.float32); Fte=((Fte-fm)/fs_).astype(np.float32)
    NFEAT=Ftr.shape[1]
    print(f'特征 {NFEAT} 维 ({FEATSET}) 建好 {time.time()-t0:.0f}s',flush=True)
else:
    Ftr=Fva=Fte=None; NFEAT=0
if Ftr is None:
    Ftr=np.zeros((len(AT),0),np.float32); Fva=np.zeros((len(AV),0),np.float32); Fte=np.zeros((len(A),0),np.float32)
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
    if RICH10==1:
        from numpy.lib.stride_tricks import sliding_window_view as _swv
        def _r10f(alist):
            fs=[]
            for c in cols:
                a=f[c].astype(np.float32)
                w=_swv(a,121)[alist-120].astype(np.float32); last=w[:,-1]
                fs+=[last,(last-w[:,-6])/5,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,(w[:,-16:]).mean(1),w[:,-31:].mean(1),w[:,-61:].mean(1),(last-w[:,-16])/15,(last-w[:,-31])/30]
                del w
            return np.stack(fs,axis=1)
        Rtr,Rva,Rte=_r10f(AT),_r10f(AV),_r10f(A)
        rm_,rs_=Rtr.mean(0),Rtr.std(0)+1e-12
        Fz=np.concatenate([((Rtr-rm_)/rs_).astype(np.float32),((Rva-rm_)/rs_).astype(np.float32),((Rte-rm_)/rs_).astype(np.float32)],0)
    else:
        Fz=np.concatenate([Ftr,Fva,Fte],0)
    Gz=np.concatenate([(Gtr-gm)/gs,(Gva-gm)/gs,(Gte-gm)/gs],0)
    Xall=np.concatenate([Fz,Gz],1); mtr,mva=_tgt(AT),_tgt(AV)
    tb_=(-9,None,None)
    for al_ in (1,3,10,30):
        r_=_Ridge(alpha=al_).fit(Xall[:len(AT)],mtr)
        p_=r_.predict(Xall[len(AT):len(AT)+len(AV)])
        tv_=float(1-((p_-mva)**2).sum()/((mva-mva.mean())**2).sum())
        if tv_>tb_[0]: tb_=(tv_,r_,al_)
    tval,tridge,tal=tb_
    tep=tridge.predict(Xall)
    Ftr=np.concatenate([Ftr,(tep[:len(AT)]/sd if RESID else tep[:len(AT)])[:,None].astype(np.float32)],1)
    Fva=np.concatenate([Fva,(tep[len(AT):len(AT)+len(AV)]/sd if RESID else tep[len(AT):len(AT)+len(AV)])[:,None].astype(np.float32)],1)
    Fte=np.concatenate([Fte,(tep[len(AT)+len(AV):]/sd if RESID else tep[len(AT)+len(AV):])[:,None].astype(np.float32)],1)
    print(f'TEACH教师ridge: alpha={tal} val={tval:.4f} → 特征维度{Ftr.shape[1]}',flush=True)
if KAPPA==1:
    # ★SVM01 κ硬约束积分头(C2文献P0②): 逐锚κ标量拼ft尾列, forward里 path=anchor+cumsum(κ·src)
    # 口径: κ=ff·Δt/(ρA(h)), ρA(h)≈5.36·chord(h)/chord_ref (ρA常数5.36=1.1m口径; chord相对形状D=1.1m; chord_ref=train中位)
    # 近似: κ逐锚常数化(用锚点level代理30步内h_k递推); Δt以采样步为单位(KDT,默认1步=5min)
    _Ddk=1.1; _hk=np.clip(pv,0.5,100)/100*_Ddk
    _ck=2*np.sqrt(np.clip(_hk*(_Ddk-_hk),1e-6,None))
    _cref=float(np.median(_ck[split==0]))
    _karr=KDT/(5.36*_ck/_cref)
    Ftr=np.concatenate([Ftr,_karr[AT][:,None].astype(np.float32)],1)
    Fva=np.concatenate([Fva,_karr[AV][:,None].astype(np.float32)],1)
    Fte=np.concatenate([Fte,_karr[A][:,None].astype(np.float32)],1)
    print(f'KAPPAκ硬约束: chord_ref={_cref:.3f}m κ_train∈[{_karr[AT].min():.4f},{_karr[AT].max():.4f}] (Δt={KDT}步,ρA=5.36@1.1m口径) → 特征维度{Ftr.shape[1]}',flush=True)
if CALIB==1:
    # 校准状态特征: 教师残差 d=mt-tep 的同块因果尾窗统计(均值,标准差); 守卫 t_j<=tau-31 & min_hist=20 (与fuse3裁决同款)
    def _tgtfull(alist):
        ia=np.asarray(alist)[:,None]+np.arange(1,HOR+1)[None,:]
        return (pv[ia]-pv[np.asarray(alist)][:,None]).mean(1)
    def _calfeat(alist, mtv):
        d=mtv-tep[0:len(AT)] if alist is AT else (mtv-tep[len(AT):len(AT)+len(AV)] if alist is AV else mtv-tep[len(AT)+len(AV):])
        out=np.zeros((len(alist),3),np.float32)
        for b in np.unique(run[alist]):
            idx=alist[run[alist]==b]; order=np.argsort(idx); idx=idx[order]; dd=d[order]
            for k,tau in enumerate(idx):
                m=(idx[:k]<=tau-31)
                if m.sum()>=20:  # HANDOFF铁律3: min_hist=20
                    seg=dd[:k][m]; out[k]=(seg.mean(),seg.std(),1.0)
                # 冷启动行保持 (0,0,0), 第三维=is_cold反转
        return out
    Ctr=_calfeat(AT,_tgtfull(AT)); Cva=_calfeat(AV,_tgtfull(AV)); Cte=_calfeat(A,_tgtfull(A))
    cm_,cs_=Ctr.mean(0),Ctr.std(0)+1e-9
    Ftr=np.concatenate([Ftr,((Ctr-cm_)/cs_).astype(np.float32)],1)
    Fva=np.concatenate([Fva,((Cva-cm_)/cs_).astype(np.float32)],1)
    Fte=np.concatenate([Fte,((Cte-cm_)/cs_).astype(np.float32)],1)
    print(f'CALIB校准状态特征: 2维(train均值/std, 因果守卫31min) → 特征维度{Ftr.shape[1]}',flush=True)
if TP_TOK==1:
    # 教师路径形状token: 多输出ridge(同特征→30步路径z), 取预测路径的形状(相对首步的前/中/后段均值+总斜率)
    from sklearn.linear_model import Ridge as _R30
    Y30tr=np.stack([Z[i+1:i+31,0] for i in AT]).astype(np.float64)
    _r30=_R30(alpha=1.0).fit(Xall[:len(AT)],Y30tr)
    P30=_r30.predict(Xall)  # [N,30] z空间预测路径, 行序=位置序 concat(AT,AV,A)
    _posAT=np.arange(len(AT)); _posAV=len(AT)+np.arange(len(AV)); _posTe=len(AT)+len(AV)+np.arange(len(A))
    def _tpfeat(pos):
        p=P30[pos]
        rel=p-p[:,:1]
        return np.stack([rel[:,:10].mean(1),rel[:,10:20].mean(1),rel[:,20:].mean(1),rel[:,-1]/29.0],1).astype(np.float32)
    Ttr=_tpfeat(_posAT); Tva=_tpfeat(_posAV); Tte=_tpfeat(_posTe)
    tm_,ts_=Ttr.mean(0),Ttr.std(0)+1e-9
    Ftr=np.concatenate([Ftr,((Ttr-tm_)/ts_).astype(np.float32)],1)
    Fva=np.concatenate([Fva,((Tva-tm_)/ts_).astype(np.float32)],1)
    Fte=np.concatenate([Fte,((Tte-tm_)/ts_).astype(np.float32)],1)
    print(f'TP教师路径形状token: 4维(前/中/后段+斜率, 多输出ridge alpha=1) → 特征维度{Ftr.shape[1]}',flush=True)
if SPEC_TOK==1:
    # 频谱token特征: 去均值PV窗(120) rfft 8个对数频段功率 (周期约2-4/4-8/8-15/15-30/30-60/60-120/120-240/>240 min)
    from numpy.lib.stride_tricks import sliding_window_view as _swv
    pv64=pv.astype(np.float64)
    def _specfeat(alist):
        W=_swv(pv64,120)[np.asarray(alist)-119]
        W=W-W.mean(1,keepdims=True)
        F=np.abs(np.fft.rfft(W,axis=1))  # [n,61], bin k ↔ 周期 120/k
        kk=np.arange(1,F.shape[1]+1)
        per=120.0/kk
        edges=[2,4,8,15,30,60,120,720]
        feats=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            m=(per>=lo)&(per<hi)
            feats.append((F[:,m]**2).sum(1) if m.any() else np.zeros(F.shape[0]))
        return np.stack(feats,1).astype(np.float32)
    Str=_specfeat(AT); Sva=_specfeat(AV); Ste=_specfeat(A)
    Sl_tr=np.log1p(Str); Sl_va=np.log1p(Sva); Sl_te=np.log1p(Ste)  # log1p(功率≥0) 无NaN
    sm_,ss_=Sl_tr.mean(0),Sl_tr.std(0)+1e-9
    Ftr=np.concatenate([Ftr,((Sl_tr-sm_)/ss_).astype(np.float32)],1)
    Fva=np.concatenate([Fva,((Sl_va-sm_)/ss_).astype(np.float32)],1)
    Fte=np.concatenate([Fte,((Sl_te-sm_)/ss_).astype(np.float32)],1)
    print(f'SPEC频谱token特征: 8维(带功率log) → 特征维度{Ftr.shape[1]}',flush=True)
NFEAT=Ftr.shape[1]  # TEACH后重算(修复loopformer插入点在NFEAT之后的时序bug; v2: KAPPAκ列在此前已拼入)

def windows(alist):
    X,ok=make_w(alist)
    Y=np.stack([Z[i+1:i+1+HOR] for i in alist])
    return X,ok,Y.astype(np.float32)
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
print('device',DEV,flush=True)
class BiasEnc(nn.Module):
    # norm_first 风格自定义层: attention 可接收逐样本加性偏置 attn_mask (DO=0 时 MPS SDPA 安全)
    def __init__(self,D,HD,FF,EL):
        super().__init__()
        self.layers=nn.ModuleList()
        for _ in range(EL):
            self.layers.append(nn.ModuleDict(dict(
                mha=nn.MultiheadAttention(D,HD,dropout=0.0,batch_first=True),
                ln1=nn.LayerNorm(D), ln2=nn.LayerNorm(D),
                ff=nn.Sequential(nn.Linear(D,FF),nn.GELU(),nn.Linear(FF,D)))))
    def forward(self,x,bias=None):
        for ly in self.layers:
            h=ly['ln1'](x)
            a,_=ly['mha'](h,h,h,attn_mask=bias,need_weights=False)
            x=x+a
            x=x+ly['ff'](ly['ln2'](x))
        return x

class ICDD(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1,useF=True,intg=0,loophead=0,u_tok=3,loops=1,moe=0,resid=0,kap=0,series_token=0,hqry=0,calib=0,corr_attn=0,mem_loop=0,pb_reg=0.0,pb_cbar=0.3,n_tail=0,diff_tok=0,paxis=0,mret=0,retk=8,mret5=0,hgbt=0,exphead=0):
        super().__init__()
        self.C=C; self.H=H; self.useF=useF; self.series_token=series_token; self.hqry=hqry; self.calib=calib; self.corr_attn=corr_attn; self.mem_loop=mem_loop; self.diff_tok=diff_tok; self.paxis=paxis; self.mret=mret; self.mret5=mret5; self.hgbt=hgbt; self.use_exphead=exphead; self.last_exp=None; self.last_tp=None; self.pb_reg=pb_reg; self.pb_cbar=pb_cbar; self.last_resid=None; self.n_tail=n_tail; self.intg=intg; self.loophead=loophead; self.u_tok=u_tok; self.loops=loops; self.moe=moe; self.resid=resid; self.kap=kap
        if moe==3:
            self.experts=nn.ModuleList([nn.Linear(D,H) for _ in range(3)])
            self.gate=nn.Linear(D,3)
        if resid==1:
            if KANH==1:
                from kan import KAN as _KAN
                self.rhead=_KAN([min(D,128),16,H],grid=5,k=3,seed=SEED)
                self.rproj=nn.Linear(D,min(D,128)) if D>128 else None
                self.rscale=nn.Parameter(torch.tensor(0.1))  # KAN输出缩放门: 0.1起步近教师,不挡梯度
            else:
                self.rhead=nn.Linear(D,H)  # 显式教师残差头(零初始化→ep0=教师斜坡)
                self.rscale=nn.Parameter(torch.tensor(1.0))  # v2同步F1e修复: 原版缺rscale致RESID=1线性臂forward AttributeError
        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D) if useF else None
        if intg==2: self.gw=nn.Linear(D,1)  # 门控: 初始偏置-1(物理倾向g≈0.27)
        self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D) if useF else None
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL); self.head=nn.Linear(D,H)
        # ---- ★attention创新开关模块(P2-4: 移到骨架之后, 骨架初始化与对照同RNG流) ----
        if series_token==1:
            self.sembed=nn.Linear(C*L,D)  # 原始窗口展平→序列token
        if hqry==1:
            self.hq=nn.Parameter(torch.zeros(H,D)); nn.init.normal_(self.hq,std=0.02)
            self.hattn=nn.MultiheadAttention(D,HD,batch_first=True,dropout=0.0)  # 显式0.0(实测默认即0.0)
            self.tq_proj=nn.Linear(1,D); nn.init.zeros_(self.tq_proj.weight); nn.init.zeros_(self.tq_proj.bias)  # EXP-A教师条件化(零起步)
            self.hhead=nn.Linear(D,1); nn.init.zeros_(self.hhead.weight); nn.init.zeros_(self.hhead.bias)  # 逐查询头(零初始化,c-94审查)
        if diff_tok==1:
            self.dembed=nn.Linear(C*L,D)  # 锚点相对差分窗口→token
        if paxis==1:
            self.pembed=nn.Linear(12,D); self.ppos=nn.Parameter(torch.zeros(19,D))  # EXP-B TimeXer式patch轴(12/6→19token)
        if corr_attn==1 or mem_loop==1:
            self.benc=BiasEnc(D,HD,FF,EL)  # 自研可偏置encoder
            if corr_attn==1:
                self.gcorr=nn.Parameter(torch.tensor(0.0))  # 零初始化→ep0=普通Transformer
            with torch.no_grad():  # P0-2修复: 拷enc权重→benc, 消灭换骨干抽签效应 (DO=0等价已验证)
                for _i,_ly in enumerate(self.benc.layers):
                    _sa=self.enc.layers[_i].self_attn
                    _ly['mha'].in_proj_weight.copy_(_sa.in_proj_weight); _ly['mha'].in_proj_bias.copy_(_sa.in_proj_bias)
                    _ly['mha'].out_proj.weight.copy_(_sa.out_proj.weight); _ly['mha'].out_proj.bias.copy_(_sa.out_proj.bias)
                    _ly['ln1'].weight.copy_(self.enc.layers[_i].norm1.weight); _ly['ln1'].bias.copy_(self.enc.layers[_i].norm1.bias)
                    _ly['ln2'].weight.copy_(self.enc.layers[_i].norm2.weight); _ly['ln2'].bias.copy_(self.enc.layers[_i].norm2.bias)
                    _ly['ff'][0].weight.copy_(self.enc.layers[_i].linear1.weight); _ly['ff'][0].bias.copy_(self.enc.layers[_i].linear1.bias)
                    _ly['ff'][2].weight.copy_(self.enc.layers[_i].linear2.weight); _ly['ff'][2].bias.copy_(self.enc.layers[_i].linear2.bias)
            for _p in self.enc.parameters(): _p.requires_grad_(False)  # enc在corr/mem臂不参与forward
        if mem_loop==1:
            self.mem0=nn.Parameter(torch.zeros(1,D))  # 跨循环持久记忆(零起步)
        # ---- ★v2新开关模块(置于__init__末尾: 默认全关时RNG流与原版逐位一致) ----
        if resid==2:
            self.rhead=nn.Sequential(nn.Linear(D,128),nn.GELU(),nn.Linear(128,H))  # C6文献V1消融MLP臂(与F2b KAN头参数对齐)
            self.rscale=nn.Parameter(torch.tensor(1.0))  # 同RESID=1口径
        if mret==1:
            self.mem_proj=nn.Linear(31,D)  # 每邻居[未来段30+检索权1]→记忆token
            self.mem_attn=nn.MultiheadAttention(D,HD,batch_first=True,dropout=0.0)
            self.gret=nn.Parameter(torch.tensor(0.0))  # 零初始化门控→ep0=基线
        if hgbt==1:
            self.lam=nn.Parameter(torch.tensor(0.0))  # 第二教师λ门(零初始化→ep0=基线; 主路径标量无WD死锁形态)
        if exphead==1:  # EXPHEAD: 原始ft非线性直消费(HGB同视角), 专属aux保证梯度(WD死锁免疫)
            self.exp_in=F
            self.exphead=nn.Sequential(nn.Linear(F,128),nn.GELU(),nn.Linear(128,1)); self.ek=nn.Parameter(torch.tensor(0.0))
        if mret5==1:
            self.cproj=nn.Linear(37,D)  # 候选编码: [库特征5+同run1+sim1+路径30]→token (SPEC_mret5 §2.1)
            self.catt=nn.MultiheadAttention(D,HD,batch_first=True,dropout=0.0)  # learned 重排: query=tp
            self.ret_proj=nn.Linear(D,D); nn.init.zeros_(self.ret_proj.weight); nn.init.zeros_(self.ret_proj.bias)  # 主路径零初始化加法: 梯度δ·attᵀ第0步非零(免gret式死锁)
        if WLOSS==1:
            _w=np.log(HOR/np.maximum(np.arange(1,HOR+1),1.0)); _w=np.maximum(_w,0.1)  # w_h=ln(HOR/max(h,1)), 0.1地板
            self.register_buffer('wvec',torch.tensor((_w/_w.mean()).astype(np.float32)))  # 归一均值=1 (ElasTST ω(τ)对数视野加权)
    def forward(self,x,mask=None,ft=None,mem=None):
        anchor=x[:,-1,0]                                  # [B] 当前PV全局z (WN前保存,积分锚)
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=self.ln(self.embed(x.permute(0,2,1)))           # [B,C,D] 变量token
        if self.useF:
            tf=self.lnf(self.fembed(ft[:, :-1] if self.hgbt==1 else ft)).unsqueeze(1)  # v2: 树列只许λ门斜坡通道,禁入fembed(v1泄漏=无门注入→test崩-0.05)
            t=torch.cat([t,tf],1)
        if self.series_token==1:
            ts=self.ln(self.sembed(x.reshape(x.shape[0],-1))).unsqueeze(1)  # WN后窗口展平→序列token
            t=torch.cat([t,ts],1)
        if self.diff_tok==1:
            xd=x-x[:,-1:,:]  # 锚点相对差分(水平vs变化分离)
            td=self.ln(self.dembed(xd.reshape(x.shape[0],-1))).unsqueeze(1)
            t=torch.cat([t,td],1)
        if self.paxis==1:
            pp=x[:,:,0].unfold(1,12,6)  # [B,19,12] WN后PV patch
            pt=self.ln(self.pembed(pp)+self.ppos)
            t=torch.cat([t,pt],1)
        bias=None
        if self.corr_attn==1:
            xc=x-x.mean(1,keepdim=True)
            cov=torch.einsum('bti,btj->bij',xc,xc)/(x.shape[1]-1)
            dg=torch.sqrt(torch.diagonal(cov,dim1=1,dim2=2)+1e-5)
            corr=cov/(dg[:,:,None]*dg[:,None,:]+1e-9)     # [B,9,9] 本窗口通道相关
            off=1 if self.mem_loop==1 else 0               # mem_loop: 记忆token占位0
            n=t.shape[1]+off
            bb=torch.zeros(x.shape[0],n,n,device=x.device,dtype=x.dtype)
            bb[:,off:off+self.C,off:off+self.C]=corr*self.gcorr
            nh=self.benc.layers[0]['mha'].num_heads; bias=bb[:,None].expand(-1,nh,-1,-1).reshape(x.shape[0]*nh,n,n)
        if self.mem_loop==1:
            use_b = self.corr_attn==1
            mem=self.mem0.unsqueeze(0).expand(x.shape[0],-1,-1)
            for _k in range(self.loops):
                tt=self.benc(torch.cat([mem,t],1),bias if use_b else None)
                t=tt[:,1:]+t                               # 主token残差累积(同原loop风格)
                mem=tt[:,:1]+mem                           # 记忆每圈被注意力更新
        elif self.corr_attn==1:
            t=self.benc(t,bias)
            for _k in range(self.loops-1):
                t=t+self.benc(t,bias)
        else:
            t=self.enc(t)
            for _k in range(self.loops-1):
                t=t+self.enc(t)                               # ★Loop: 权重绑定循环精炼(末圈读出)
        if self.resid>=1:
            tch=ft[:,-2-self.n_tail] if self.kap else ft[:,-1-self.n_tail]  # 教师列; n_tail=教师之后的列数(κ/calib/tp/spec)
            if self.hgbt==1: tch=tch+self.lam*ft[:,-1]  # v2修复P0: 树残差列在ft末尾-1(v1误读-2-n_tail=学生列)
            if self.use_exphead==1:  # 斜坡级ek门: tch_eff=tch+ek·ê(ê预测Δy30_z−tch, 斜坡语义)
                ex=self.exphead(ft[:, :self.exp_in]).squeeze(-1); self.last_exp=ex
                tch=tch+self.ek*ex
            w=torch.arange(1,self.H+1,device=x.device,dtype=x.dtype)
            wcum=torch.cumsum((self.H+1-w),dim=0)/(self.H*(self.H+1)/2)
            if self.hqry==1:
                teach_steps=tch[:,None]*wcum[None,:]                      # [B,30] 教师斜坡逐步
                q=self.hq.unsqueeze(0).expand(x.shape[0],-1,-1)+self.tq_proj(teach_steps.unsqueeze(-1))  # EXP-A
                att,_=self.hattn(q,t,t)                                   # cross-attn over 全token
                corr=self.hhead(att).squeeze(-1)  # [B,30] 逐查询→逐horizon标量(c-94审查: 保逐horizon语义)
            else:
                tp=t.mean(1)
                self.last_tp=tp  # 冻结探针读数(probe_internal)
                if self.mret==1 and mem is not None:  # MRET: 头查询对k个邻居记忆token做门控cross-attn
                    _mp=self.mem_proj(mem)
                    _att,_=self.mem_attn(tp.unsqueeze(1),_mp,_mp)
                    tp=tp+self.gret*_att.squeeze(1)
                if self.mret5==1 and mem is not None:  # MRET5: 64候选learned重排, 零初始化ret_proj强迫消费
                    _ct=self.cproj(mem)
                    _att5,_=self.catt(tp.unsqueeze(1),_ct,_ct)
                    tp=tp+self.ret_proj(_att5.squeeze(1))
                rh=tp if self.resid==2 else (self.rproj(tp) if getattr(self,'rproj',None) is not None else tp)  # resid=2: rhead首层自收D维,免rproj
                corr=self.rhead(rh)
            path=anchor[:,None]+tch[:,None]*wcum[None,:]+self.rscale*corr
            self.last_resid=self.rscale*corr if self.pb_reg>0 else None
            return torch.cat([path[:,:,None],torch.zeros_like(path[:,:,None]).expand(-1,-1,self.C-1)],2)
        if self.moe==3:
            # ★机理异构MoE: E1扰动积分器 / E2自由水平头 / E3教师三角斜坡
            import math as _math
            g=torch.softmax(self.gate(t.mean(1)),dim=1)   # [B,3]
            w=torch.arange(1,self.H+1,device=x.device,dtype=x.dtype)
            wcum=torch.cumsum((self.H+1-w),dim=0)/ (self.H*(self.H+1)/2)  # 三角权重累积归一[h=H时=1]
            p1=self.experts[0](t[:,:self.C])[:,self.u_tok,:]
            path1=anchor[:,None]+torch.cumsum(p1,dim=1)
            o2=self.experts[1](t[:,:self.C]).permute(0,2,1)
            path2=o2[:,:,0]*sd_[:,0:1]+mu_[:,0:1]
            mt3=self.experts[2](t[:,:self.C]).mean(dim=1)  # [B,C]取均值→教师标量/通道
            mt3=mt3[:,0]
            path3=anchor[:,None]+mt3[:,None]*wcum[None,:]
            pv=g[:,0:1]*path1+g[:,1:2]*path2+g[:,2:3]*path3
            o=torch.cat([pv[:,:,None],o2[:,:,1:]],2)
            self._last_gate=g.detach()
            self._gate_live=g            # 非 detach: 供熵正则反传(审计#5防塌缩)
            return o
        o=self.head(t[:,:self.C]).permute(0,2,1)          # [B,H,C] 增量或路径(z空间)
        if self.intg==1:
            src=o[:,:,self.u_tok] if self.loophead else o[:,:,0]   # LOOPHEAD=1: 扰动token自己报扰动路径(语义绑定)
            if self.kap==1:
                kap=ft[:,-self.n_tail] if self.n_tail>0 else ft[:,-1]                              # 逐锚κ标量(未z-score,拼ft尾列)
                path=anchor[:,None]+torch.cumsum(kap[:,None]*src,dim=1)  # ★SVM01 κ硬约束: PV̂=锚+cumsum(κ·δ̂)
            else:
                path=anchor[:,None]+torch.cumsum(src,dim=1)   # ★积分硬约束: PV̂=锚+cumsum(d̂)
            o=torch.cat([path[:,:,None],o[:,:,1:]],2)
        elif self.intg==2:
            o1=o*sd_[:,None,:]+mu_[:,None,:]                    # 直出路径(重接,冠军语义)
            src=o[:,:,self.u_tok] if self.loophead else o[:,:,0]
            path=anchor[:,None]+torch.cumsum(src,dim=1)    # 积分路径
            g=torch.sigmoid(self.gw(t.mean(1)))                 # [B,1] 门控(batch08: 门控修复物理×学习冲突)
            pv=g*path+(1-g)*o1[:,:,0]
            o=torch.cat([pv[:,:,None],o1[:,:,1:]],2)
        else:
            o=o*sd_[:,None,:]+mu_[:,None,:]               # ★重接窗口z统计(冠军语义)
        return o
def predict(alist,model,Fm,Mm=None,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(alist),bs):
            X,ok=make_w(alist[k:k+bs])
            args=(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV))
            if NFEAT: args=args+(torch.from_numpy(Fm[k:k+bs]).to(DEV),)
            if Mm is not None and (getattr(model,'mret',0)==1 or getattr(model,'mret5',0)==1):
                args=args+(torch.from_numpy(Mm[k:k+bs]).to(DEV),)
            out.append(model(*args).cpu().numpy())
    return np.concatenate(out)
XT,MT,YT=windows(AT); XV,MVw,YV=windows(AV)
print(f'张量 train {XT.shape} val {XV.shape} 建好 {time.time()-t0:.0f}s',flush=True)
Mtr=Mva=Mte=None
if MRET==1 or MRETD==1:
    mc=np.load(MRET_CACHE); _row=mc['roworder']
    _pos=-np.ones(len(pv),np.int64); _pos[_row]=np.arange(len(_row))  # 全局锚id→缓存行 反查表(roworder非全局有序)
    rAT=_pos[AT]; rAV=_pos[AV]; rTe=_pos[A]
    assert (rAT>=0).all() and (rAV>=0).all() and (rTe>=0).all(), 'MRET缓存行序不匹配'
    _cat=lambda r:np.concatenate([mc['nb_w'][r,:,None],mc['nb_path'][r]],2).astype(np.float32)  # [n,k,31]
    Mtr,Mva,Mte=_cat(rAT),_cat(rAV),_cat(rTe)
    if MRETD==1:
        # RAFT正统直供: 加权平均检索预测(30维)+检索质量(1)+死行flag(1) → 特征token强迫消费, 免疫WD死锁
        P=mc['nb_path']; mw=mc['nb_w']
        _rf=lambda r:np.concatenate([(mw[r,:,None]*P[r]).sum(1),mw[r].sum(1,keepdims=True),(mw[r].sum(1,keepdims=True)==0).astype(np.float32)],1).astype(np.float32)
        Rtr,Rva,Rte=_rf(rAT),_rf(rAV),_rf(rTe)
        rm_,rs_=Rtr.mean(0),Rtr.std(0)+1e-9
        Ftr=np.concatenate([Ftr,((Rtr-rm_)/rs_).astype(np.float32)],1)
        Fva=np.concatenate([Fva,((Rva-rm_)/rs_).astype(np.float32)],1)
        Fte=np.concatenate([Fte,((Rte-rm_)/rs_).astype(np.float32)],1)
        NFEAT=Ftr.shape[1]
        print(f'MRETD检索直供特征: 32维(加权路径30+质量1+死行1) → NFEAT={NFEAT} {time.time()-t0:.0f}s',flush=True)

if MRET5==1:
    m5=np.load(MRET5_CACHE); _r5=m5['roworder']
    _p5=-np.ones(len(pv),np.int64); _p5[_r5]=np.arange(len(_r5))
    q5A,_q5V,_q5T=_p5[AT],_p5[AV],_p5[A]
    assert (q5A>=0).all() and (_q5V>=0).all() and (_q5T>=0).all(), 'MRET5缓存行序不匹配'
    _g2l=-np.ones(len(pv),np.int64); _g2l[m5['libAT']]=np.arange(len(m5['libAT']))
    def _m5(q):
        out=np.empty((len(q),64,37),np.float32)  # 单次分配免concat翻倍
        nb=m5['nb_idx'][q]; gl=_g2l[nb]; smq=m5['nb_sim'][q]
        out[:,:,:5]=m5['lib_feat'][gl]
        out[:,:,5]=m5['same_run'][q]
        out[:,:,6]=np.clip(smq,-3,3)  # sim当特征(SPEC②), 死槽-1e30→-3
        out[:,:,7:]=m5['lib_path'][gl]
        out[:,:,7:]*=(smq>-1e30)[:,:,None]  # 死槽path置零=零信息(v2纪律移植)
        return out
    Mtr,Mva,Mte=_m5(q5A),_m5(_q5V),_m5(_q5T)
    print(f'MRET5候选装载: K=64 候选维度{Mtr.shape[1:]} 死槽path零 信息零 {time.time()-t0:.0f}s',flush=True)
if HGBT==1:
    mh=np.load(HGBT_CACHE); _rh=mh['roworder']
    _ph=-np.ones(len(pv),np.int64); _ph[_rh]=np.arange(len(_rh))
    _cH=np.concatenate([_ph[AT],_ph[AV],_ph[A]])
    assert (_cH>=0).all(), 'HGBT缓存行序不匹配'
    _hcol=(mh['hgb_resid'][_cH]/sd)[:,None].astype(np.float32)  # z单位(同教师列 tep/sd 约定)
    Ftr=np.concatenate([Ftr,_hcol[:len(AT)]],1); Fva=np.concatenate([Fva,_hcol[len(AT):len(AT)+len(AV)]],1); Fte=np.concatenate([Fte,_hcol[len(AT)+len(AV):]],1)
    NFEAT=Ftr.shape[1]
    print(f'HGBT第二教师列: seed={int(mh["seed"])} 残差列落盘(教师val重建 {float(mh["val_total"]):.4f}) → NFEAT={NFEAT} {time.time()-t0:.0f}s',flush=True)
if FEATVIEW==1:
    # 视图补全(复读机根除·①): 残差探针证明信号在学生输入空间内, 但这些视图只经教师间接到达学生 → 直接供给
    from numpy.lib.stride_tricks import sliding_window_view as _vw
    pv64v=pv.astype(np.float64)
    def _vslf(alist):
        fs=[]
        for wnd in (5,10,15,30,60,120):
            k=np.arange(wnd,dtype=np.float64); k0=k-k.mean(); den=(k0**2).sum()
            sw=_vw(pv64v,wnd)[alist-wnd+1].astype(np.float64)
            fs.append((sw*k0[None,:]).sum(1)/den)
        return np.stack(fs,axis=1)
    def _vspec(alist):
        W=_vw(pv64v,120)[np.asarray(alist)-119]
        W=W-W.mean(1,keepdims=True)
        F=np.abs(np.fft.rfft(W,axis=1))
        kk=np.arange(1,F.shape[1]+1); per=120.0/kk
        edges=[2,4,8,15,30,60,120,720]
        feats=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            m=(per>=lo)&(per<hi)
            feats.append(np.log1p((F[:,m]**2).sum(1)) if m.any() else np.zeros(F.shape[0]))
        return np.stack(feats,1)
    Vtr=np.concatenate([Gz[:len(AT)],_vslf(AT),_vspec(AT)],1)
    Vva=np.concatenate([Gz[len(AT):len(AT)+len(AV)],_vslf(AV),_vspec(AV)],1)
    Vte=np.concatenate([Gz[len(AT)+len(AV):],_vslf(A),_vspec(A)],1)
    vm_,vs_=Vtr.mean(0),Vtr.std(0)+1e-9
    Ftr=np.concatenate([Ftr,((Vtr-vm_)/vs_).astype(np.float32)],1)
    Fva=np.concatenate([Fva,((Vva-vm_)/vs_).astype(np.float32)],1)
    Fte=np.concatenate([Fte,((Vte-vm_)/vs_).astype(np.float32)],1)
    NFEAT=Ftr.shape[1]
    print(f'FEATVIEW视图补全: 机理+斜率+频谱 {Vtr.shape[1]}维直供 → NFEAT={NFEAT} {time.time()-t0:.0f}s',flush=True)
model=ICDD(len(CH),LOOK,HOR,NFEAT-(1 if HGBT==1 else 0),D=D_MODEL,EL=EL,DO=DO,useF=NFEAT>0,intg=(1 if KAPPA==1 else INTG),loophead=LOOPHEAD,loops=LOOPN,moe=MOE,resid=RESID,kap=KAPPA,series_token=SERIES_TOKEN,hqry=HQRY,calib=CALIB,corr_attn=CORR_ATTN,mem_loop=MEM_LOOP,pb_reg=PB_REG,pb_cbar=PB_CBAR,n_tail=(1 if KAPPA==1 else 0)+(3 if CALIB==1 else 0)+(4 if TP_TOK==1 else 0)+(8 if SPEC_TOK==1 else 0)+(32 if MRETD==1 else 0)+(41 if FEATVIEW==1 else 0)+(1 if HGBT==1 else 0),diff_tok=DIFF_TOK,paxis=PAXIS,mret=MRET,retk=RETK,mret5=MRET5,hgbt=HGBT,exphead=EXPHEAD).to(DEV)  # MRETD尾列计入n_tail(修复:教师列索引被检索列顶掉→头读错斜坡)  # KAPPA=1覆盖INTG语义→intg=1+kap路径
if RESID==1 and not hasattr(model.rhead,'weight'):
    pass  # KAN头: 用rscale=0.1缩放门代替零初始化
elif RESID==1:
    nn.init.zeros_(model.rhead.weight); nn.init.zeros_(model.rhead.bias)  # ep0=教师斜坡
elif RESID==2:
    nn.init.zeros_(model.rhead[-1].weight); nn.init.zeros_(model.rhead[-1].bias)  # v2: 仅末层零初始化→ep0=教师斜坡
if MOE==3:
    nn.init.zeros_(model.gate.weight); nn.init.zeros_(model.gate.bias)  # 均匀门控起步
if INTG==2:
    nn.init.zeros_(model.gw.weight); nn.init.constant_(model.gw.bias,-1.0)  # 物理倾向初始化
_mts=np.abs(YT[:,:,0].mean(1)-XT[:,-1,0]).std()+1e-6  # TWEIGHT:训练集陡变幅度尺度
if MRET==1 or MRET5==1 or HGBT==1 or EXPHEAD==1:
    _mid={id(p) for n,p in model.named_parameters() if n.startswith(('mem_proj','mem_attn','gret','cproj','catt','ret_proj','lam','exphead','ek'))}
    opt=torch.optim.Adam([{'params':[p for p in model.parameters() if id(p) not in _mid],'weight_decay':WD},
                          {'params':[p for p in model.parameters() if id(p) in _mid],'weight_decay':0.0}],lr=LR)  # WD死锁修复(c-94会诊): 门控通路免衰减
else:
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
if PROBE_INTERNAL==1:
    import sys
    assert not SMOKE, 'PROBE_INTERNAL禁与SMOKE同开(P1-2:锚点抽样致静默错位)' 
    model.load_state_dict(torch.load(os.environ.get('PROBE_PT',f'{OUT}/loop_{PROBE_TAG}.pt'),map_location=DEV)); model.eval()
    def _tpall(alist,Fm):
        outs=[]
        with torch.no_grad():
            for k in range(0,len(alist),1024):
                X,ok=make_w(alist[k:k+1024])
                args=(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV))
                if NFEAT: args=args+(torch.from_numpy(Fm[k:k+1024]).to(DEV),)
                model(*args); outs.append(model.last_tp.cpu().numpy())
        return np.concatenate(outs).astype(np.float16)
    _tp_tr,_tp_va,_tp_te=_tpall(AT,Ftr),_tpall(AV,Fva),_tpall(A,Fte)
    _m=lambda al: (pv[np.asarray(al)[:,None]+np.arange(1,HOR+1)[None,:]].mean(1)-pv[al]).astype(np.float32)  # 均值Δy30口径(P2)
    _t=lambda Fm: Fm[:,-1-0].astype(np.float32)  # 教师列z(EXPHEAD臂无尾列)
    np.savez_compressed(f'{OUT}/probe_tp_{PROBE_TAG}.npz',tp_tr=_tp_tr,tp_va=_tp_va,tp_te=_tp_te,
        ft_tr=Ftr.astype(np.float16),ft_va=Fva.astype(np.float16),ft_te=Fte.astype(np.float16),
        m_tr=_m(AT),m_va=_m(AV),m_te=_m(A),tch_tr=_t(Ftr),tch_va=_t(Fva),tch_te=_t(Fte),
        sd=np.float32(sd),roworder=np.concatenate([AT,AV,A]).astype(np.int64))
    print(f'PROBE_INTERNAL: tp[{_tp_tr.shape[1]}]落盘 {OUT}/probe_tp_{PROBE_TAG}.npz',flush=True); sys.exit(0)
EPOCHS=1 if SMOKE else EPMAX; BS=256
best=-1e9; bad=0; SNAP_LIST=[]; VLIST=[]  # SNAPK>0: [(val, state_dict(cpu副本))] top-K
def val_score():
    o=predict(AV,model,Fva,Mva,1024)
    plv=o[:,:,0]*sd+mu
    truth=np.stack([pv[i+1:i+1+HOR] for i in AV]); y=pv[AV]
    pdl=plv-y[:,None]; tdl=truth-y[:,None]
    a,b=pdl.mean(1),tdl.mean(1)
    return float(1-((a-b)**2).sum()/((b-b.mean())**2).sum())
for ep in range(EPOCHS):
    te=time.time(); tl=0.0
    perm=np.random.permutation(len(AT))
    for k in range(0,len(perm),BS):
        sel=perm[k:k+BS]
        X=torch.from_numpy(XT[sel]).to(DEV); Y=torch.from_numpy(YT[sel]).to(DEV)
        M=torch.from_numpy(MT[sel]).to(DEV)
        args=(X,M)
        if NFEAT: args=args+(torch.from_numpy(Ftr[sel]).to(DEV),)
        if MRET==1 or MRET5==1: args=args+(torch.from_numpy(Mtr[sel]).to(DEV),)
        o=model(*args)
        E=o[:,:,0]-Y[:,:,0]
        if WLOSS==1: loss=(E.pow(2)*model.wvec).mean()  # ★ElasTST对数视野加权: 短h放大(治H5短窗弱项),MTAUX项不动
        elif TWEIGHT>0:
            _mti=(Y[:,:,0].mean(1)-X[:,-1,0]).abs()
            _w=1+TWEIGHT*_mti/(_mts+1e-6)
            loss=(E.pow(2).mean(1)*_w).sum()/_w.sum()  # ★陡变样本加权: 按未来|mt|幅值放大陡变锚点权重
        else: loss=E.pow(2).mean()
        if MTLOSS>0:
            anchor=X[:,-1,0]
            mp=o[:,:,0].mean(1)-anchor; mt_=Y[:,:,0].mean(1)-anchor
            loss=loss+MTLOSS*((mp-mt_)**2).mean()
        if EXPHEAD==1 and getattr(model,'last_exp',None) is not None:
            _tch30=torch.from_numpy(Ftr[sel][:,-1-model.n_tail]).to(DEV)  # P0-1(MPS/numpy混算即崩): numpy→DEV张量
            _ez30=Y[:,:,0].mean(1)-X[:,-1,0]  # P1-1(口径): 均值Δy30(同MTLOSS/教师列), 非端点Δ
            loss=loss+EXLOSS*((model.last_exp+_tch30-_ez30)**2).mean()  # 专属损失→专家头第0步有梯度(WD死锁根治)
        if PB_REG>0 and getattr(model,'last_resid',None) is not None:
            loss=loss+PB_REG*PB_CBAR*(model.last_resid**2).mean()  # ORCA pull-back: c_bar*||resid||^2
        if MOE==3 and hasattr(model,'_gate_live'):
            g=model._gate_live
            if ENTREG:
                loss=loss+0.02*(g*(g+1e-8).log()).sum(1).mean()  # 熵正则(ENTREG=1开)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
    v=val_score()
    VLIST.append(v)
    mark=''
    if v>best:
        best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/loop_{TAG}.pt'); mark=' ★'
        if SNAPK>0:
            SNAP_LIST.append((v,{kk:tt.detach().cpu().clone() for kk,tt in model.state_dict().items()}))
            SNAP_LIST.sort(key=lambda p:-p[0]); del SNAP_LIST[SNAPK:]  # 按val留top-K
    else: bad+=1
    gmsg=''
    if MOE==3 and hasattr(model,'_last_gate'):
        gm=model._last_gate.mean(0); gmsg=f' gate[{gm[0]:.2f},{gm[1]:.2f},{gm[2]:.2f}]'
    if hasattr(model,'gcorr'): gmsg+=f' gcorr={model.gcorr.item():+.5f}'
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f} val_meanΔR2 {v:.4f}{mark}{gmsg} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
model.load_state_dict(torch.load(f'{OUT}/loop_{TAG}.pt',map_location=DEV))
print(f'训练完成 {time.time()-t0:.0f}s best_val_mean {best:.4f}',flush=True)
print(f'val_last5_mean {float(np.mean(VLIST[-5:])):.4f} (order-statistic对策)',flush=True)
o=predict(A,model,Fte,Mte,1024)
pred_lv=o[:,:,0]*sd+mu
SNAP_R2=[]
if SNAPK>0 and SNAP_LIST:
    acc=np.zeros_like(pred_lv)
    for si,(sv,sst) in enumerate(SNAP_LIST):
        model.load_state_dict({kk:tt.to(DEV) for kk,tt in sst.items()})
        oo=predict(A,model,Fte,Mte,1024); pl=oo[:,:,0]*sd+mu  # c-94 P2: SNAPK ensemble也传mem
        acc+=pl
        truth_=np.stack([pv[i+1:i+1+HOR] for i in A]); yy=pv[A]
        _a=(pl-yy[:,None]).mean(1); _b=(truth_-yy[:,None]).mean(1)
        _r=float(1-((_a-_b)**2).sum()/((_b-_b.mean())**2).sum())
        SNAP_R2.append(round(_r,6))
        print(f'  snapshot{si+1}/{len(SNAP_LIST)} val={sv:.4f} 单快照test_R2={_r:.4f}',flush=True)
    pred_lv=acc/len(SNAP_LIST)  # 等权平均作为最终npz pred
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2mean=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2h30=float(1-((pdl[:,29]-tdl[:,29])**2).sum()/((tdl[:,29]-tdl[:,29].mean())**2).sum())
_sws=''
if WLOSS==1: _sws+=', WLOSS=1(对数视野加权)'
if SNAPK>0: _sws+=f', SNAPK={SNAPK}(快照集成)'
if KAPPA==1: _sws+=', KAPPA=1(κ硬约束积分头)'
if RESID==2: _sws+=', RESID=2(MLP残差头)'
if MRET==1: _sws+=f', MRET=1(检索增强记忆,k={RETK},RAFT式预计算)'
if MRETD==1: _sws+=', MRETD=1(检索直供特征,RAFT正统融合)'
if MRET5==1: _sws+=', MRET5=1(两段式检索,learned重排消费)'
if FEATVIEW==1: _sws+=', FEATVIEW=1(视图补全:机理28+斜率6+谱7直供)'
if HGBT==1: _sws+=', HGBT=1v2(树列禁入fembed,仅λ门斜坡通道)'
if EXPHEAD==1: _sws+=', EXPHEAD=1(残差专家头:原始ft非线性直消费,专属aux+ek门)'
res={'model':f'LoopFormer(L{LOOPN}M{MOE}R{RESID}) (d{D_MODEL}, INTG={INTG}, FEATSET={FEATSET}, MTAUX={MTLOSS}, {len(CH)}通道, 语义修复版{_sws})','note':'vs 冠军0.5636/机理ridge 0.6730','n':len(A),
 'mean_dy30_R2':r2mean,'delta_R2_h30':r2h30,'dy30_MAE':float(np.abs(mp-mt).mean()),'dy30_RMSE':float(np.sqrt(((mp-mt)**2).mean())),
 'train_min':round(time.time()-t0,1)}
if KAPPA==1: res['note']=res['note']+f' | KAPPA口径: PV̂=anchor+cumsum(κ·src), κ=Δt/(5.36·chord(h_锚)/chord_ref), ρA常数5.36(1.1m口径), Δt={KDT}采样步(5min/步), chord_ref=train中位, 近似=逐锚常数化κ(未做h_k逐步递推)'
if SNAPK>0 and SNAP_LIST: res['snapk']=len(SNAP_LIST); res['snap_test_R2']=SNAP_R2
_vp=predict(AV,model,Fva,Mva,1024)[:,:,0]*sd+mu  # val_mp: 配对分析用(c-94 analysis框架)
np.savez_compressed(f'{OUT}/loop_{TAG}.npz',pred=pred_lv,anchors=A,block=run[A].astype(np.int32),val_pred=_vp,val_anchors=AV)
json.dump(res,open(f'{OUT}/loop_{TAG}_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
