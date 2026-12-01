# ICDD 旗舰: Integrator-Constrained Disturbance Decoder (11/29深夜)
# 物理硬约束: 液位=纯积分器(SVM01) → PV̂_z(τ+h) = anchor_z + cumsum(d̂)_h
#   INTG=1: head输出30步增量d̂(z单位), 积分出路径 (默认0=冠军直出路径)
#   FEATSET=all126(全通道AR特征token,等re_feat1判决) | mech28(机理组A_u/B_mv/C_dev token) | none
#   DATA/CHS/MTAUX(均值Δ辅助损失)/DEV env; 语义=修复版(输出重接窗口z统计)
# 产物: icdd_{TAG}_* (npz含pred level路径 + anchors 同20,152)
import json,time,os
import numpy as np
ND='/Users/c/Desktop/v106 new'; OUT=os.environ.get('OUTDIR',f'{ND}/v1切分/时序大模型_test_v1')
HOR=30; SMOKE=os.environ.get('SMOKE')=='1'; LOOK=int(os.environ.get('LOOK','120'))
LR=float(os.environ.get('LR','3e-4')); PAT=int(os.environ.get('PAT','6')); EPMAX=int(os.environ.get('EPMAX','40'))
D_MODEL=int(os.environ.get('D_MODEL','512')); TAG=os.environ.get('TAG','icdd1'); WD=float(os.environ.get('WD','1e-4'))
EL=int(os.environ.get('EL','2')); DO=float(os.environ.get('DO','0.1')); SEED=int(os.environ.get('SEED','0'))
INTG=int(os.environ.get('INTG','0')); MTLOSS=float(os.environ.get('MTAUX','0.3'))  # INTG: 0直出 1积分硬约束 2门控混合
LOOPN=int(os.environ.get('LOOPN','1')); MOE=int(os.environ.get('MOE','0')); ENTREG=int(os.environ.get('ENTREG','1')); RESID=int(os.environ.get('RESID','0')); RICH10=int(os.environ.get('RICH10','0')); KANH=int(os.environ.get('KANH','0'))  # LOOPN: 权重绑定循环圈数; MOE: 0关/3机理异构专家
FEATSET=os.environ.get('FEATSET','all126'); DEV=os.environ.get('DEV','mps')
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
NFEAT=Ftr.shape[1]  # TEACH后重算(修复loopformer插入点在NFEAT之后的时序bug)

def windows(alist):
    X,ok=make_w(alist)
    Y=np.stack([Z[i+1:i+1+HOR] for i in alist])
    return X,ok,Y.astype(np.float32)
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
print('device',DEV,flush=True)
class ICDD(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1,useF=True,intg=0,loophead=0,u_tok=3,loops=1,moe=0,resid=0):
        super().__init__()
        self.C=C; self.H=H; self.useF=useF; self.intg=intg; self.loophead=loophead; self.u_tok=u_tok; self.loops=loops; self.moe=moe; self.resid=resid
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
                self.rscale=nn.Parameter(torch.tensor(1.0))  # F1e修复: rscale缺失致forward AttributeError
        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D) if useF else None
        if intg==2: self.gw=nn.Linear(D,1)  # 门控: 初始偏置-1(物理倾向g≈0.27)
        self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D) if useF else None
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL); self.head=nn.Linear(D,H)
    def forward(self,x,mask=None,ft=None):
        anchor=x[:,-1,0]                                  # [B] 当前PV全局z (WN前保存,积分锚)
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=self.ln(self.embed(x.permute(0,2,1)))           # [B,C,D] 变量token
        if self.useF:
            tf=self.lnf(self.fembed(ft)).unsqueeze(1)
            t=torch.cat([t,tf],1)
        t=self.enc(t)
        for _k in range(self.loops-1):
            t=t+self.enc(t)                               # ★Loop: 权重绑定循环精炼(末圈读出)
        if self.resid==1:
            tch=ft[:,-1]                                   # 教师z单位mt(RESID=1时该列未z-score)
            w=torch.arange(1,self.H+1,device=x.device,dtype=x.dtype)
            wcum=torch.cumsum((self.H+1-w),dim=0)/(self.H*(self.H+1)/2)
            tp=t.mean(1)
            rh=self.rproj(tp) if getattr(self,'rproj',None) is not None else tp
            path=anchor[:,None]+tch[:,None]*wcum[None,:]+self.rscale*self.rhead(rh)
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
def predict(alist,model,Fm,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(alist),bs):
            X,ok=make_w(alist[k:k+bs])
            args=(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV))
            if NFEAT: args=args+(torch.from_numpy(Fm[k:k+bs]).to(DEV),)
            out.append(model(*args).cpu().numpy())
    return np.concatenate(out)
if os.environ.get('VALPRED')=='1':
    # 弹药生成器: 载入已训 ckpt 只做 val 前向(DEV=cpu 可与 MPS 训练并行), 特征管线与本脚本逐字一致
    _m=ICDD(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,DO=DO,useF=NFEAT>0,intg=INTG,loophead=LOOPHEAD,loops=LOOPN,moe=MOE,resid=RESID).to(DEV)
    _m.load_state_dict(torch.load(f'{OUT}/loop_{TAG}.pt',map_location=DEV)); _m.eval()
    _MODE=os.environ.get('MODEPRED','val')
    _tfA = Fva if _MODE=='val' else Fte
    _anL = AV if _MODE=='val' else A
    _ov=predict(_anL,_m,_tfA,1024); _plv=_ov[:,:,0]*sd+mu
    _tv=np.stack([pv[i+1:i+1+HOR] for i in _anL]); _yv=pv[_anL]
    _mp=(_plv-_yv[:,None]).mean(1); _mt=(_tv-_yv[:,None]).mean(1)
    _r2=float(1-((_mp-_mt)**2).sum()/((_mt-_mt.mean())**2).sum())
    if _MODE in ('val','valpath'):
        np.savez_compressed(f'{OUT}/loop_{TAG}_valpred.npz',mp=_mp,anchors=_anL.astype(np.int64),r2=_r2)
        if _MODE=='valpath':
            np.savez_compressed(f'{OUT}/loop_{TAG}_valpath.npz',pred=_plv,anchors=_anL.astype(np.int64))
            print(f'VALPATH {TAG} val_R2={_r2:.4f} +路径已存 -> loop_{TAG}_valpath.npz',flush=True)
        else:
            print(f'VALPRED {TAG} val_R2={_r2:.4f} n={len(_anL)} -> loop_{TAG}_valpred.npz',flush=True)
    else:
        np.savez_compressed(f'{OUT}/loop_{TAG}.npz',pred=_plv,anchors=_anL.astype(np.int64),block=run[_anL].astype(np.int32))
        _res={'model':f'testgen回收 {TAG}','note':'训练挂死后的ckpt test前向回收(非正常完成run),如实披露','n':len(_anL),
              'mean_dy30_R2':_r2,'recovered':True,'time':__import__('time').strftime('%m-%d %H:%M')}
        import json as _json
        _json.dump(_res,open(f'{OUT}/loop_{TAG}_结果.json','w'),ensure_ascii=False,indent=1)
        print(f'TESTGEN {TAG} test_R2={_r2:.4f} n={len(_anL)} -> loop_{TAG}.npz + json(recovered披露)',flush=True)
    import sys; sys.exit(0)
XT,MT,YT=windows(AT); XV,MVw,YV=windows(AV)
print(f'张量 train {XT.shape} val {XV.shape} 建好 {time.time()-t0:.0f}s',flush=True)
model=ICDD(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,DO=DO,useF=NFEAT>0,intg=INTG,loophead=LOOPHEAD,loops=LOOPN,moe=MOE,resid=RESID).to(DEV)
if RESID==1 and not hasattr(model.rhead,'weight'):
    pass  # KAN头: 用rscale=0.1缩放门代替零初始化
elif RESID==1:
    nn.init.zeros_(model.rhead.weight); nn.init.zeros_(model.rhead.bias)  # ep0=教师斜坡
if MOE==3:
    nn.init.zeros_(model.gate.weight); nn.init.zeros_(model.gate.bias)  # 均匀门控起步
if INTG==2:
    nn.init.zeros_(model.gw.weight); nn.init.constant_(model.gw.bias,-1.0)  # 物理倾向初始化
opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
EPOCHS=1 if SMOKE else EPMAX; BS=256
best=-1e9; bad=0
def val_score():
    o=predict(AV,model,Fva,1024)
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
        o=model(*args)
        E=o[:,:,0]-Y[:,:,0]
        loss=E.pow(2).mean()
        if MTLOSS>0:
            anchor=X[:,-1,0]
            mp=o[:,:,0].mean(1)-anchor; mt_=Y[:,:,0].mean(1)-anchor
            loss=loss+MTLOSS*((mp-mt_)**2).mean()
        if MOE==3 and hasattr(model,'_gate_live'):
            g=model._gate_live
            if ENTREG:
                loss=loss+0.02*(g*(g+1e-8).log()).sum(1).mean()  # 熵正则(ENTREG=1开)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
    v=val_score()
    mark=''
    if v>best: best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/loop_{TAG}.pt'); mark=' ★'
    else: bad+=1
    gmsg=''
    if MOE==3 and hasattr(model,'_last_gate'):
        gm=model._last_gate.mean(0); gmsg=f' gate[{gm[0]:.2f},{gm[1]:.2f},{gm[2]:.2f}]'
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f} val_meanΔR2 {v:.4f}{mark}{gmsg} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
model.load_state_dict(torch.load(f'{OUT}/loop_{TAG}.pt',map_location=DEV))
print(f'训练完成 {time.time()-t0:.0f}s best_val_mean {best:.4f}',flush=True)
o=predict(A,model,Fte,1024)
pred_lv=o[:,:,0]*sd+mu
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2mean=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2h30=float(1-((pdl[:,29]-tdl[:,29])**2).sum()/((tdl[:,29]-tdl[:,29].mean())**2).sum())
res={'model':f'LoopFormer(L{LOOPN}M{MOE}R{RESID}) (d{D_MODEL}, INTG={INTG}, FEATSET={FEATSET}, MTAUX={MTLOSS}, {len(CH)}通道, 语义修复版)','note':'vs 冠军0.5636/机理ridge 0.6730','n':len(A),
 'mean_dy30_R2':r2mean,'delta_R2_h30':r2h30,'dy30_MAE':float(np.abs(mp-mt).mean()),'dy30_RMSE':float(np.sqrt(((mp-mt)**2).mean())),
 'train_min':round(time.time()-t0,1)}
np.savez_compressed(f'{OUT}/loop_{TAG}.npz',pred=pred_lv,anchors=A,block=run[A].astype(np.int32))
json.dump(res,open(f'{OUT}/loop_{TAG}_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
