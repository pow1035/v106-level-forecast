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
if SMOKE:
    rng0=np.random.default_rng(0); AT=rng0.choice(AT,2000,replace=False); AV=AV[:400]; A=A[:300]
def make_w(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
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
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
DEV=os.environ.get('DEV') or ('mps' if (not SMOKE and torch.backends.mps.is_available()) else ('cuda' if torch.cuda.is_available() else 'cpu'))  # Windows移植: DEV=cuda 环境变量生效 (Mac未设DEV时行为不变)
print('device',DEV,flush=True)
class ITF(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1,phys=False,useF=True):
        super().__init__()
        self.C=C; self.H=H; self.phys=phys; self.useF=useF
        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D); self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D)
        if phys:  # C1机理残差解耦头: 闭环核 T̂可学习(初值16.5=开环92.4/(1+K)), α可学习(初值1=init即机理基线)
            self.rawT=nn.Parameter(torch.tensor([16.5])); self.alpha=nn.Parameter(torch.tensor([1.0]))
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL); self.head=nn.Linear(D,H)
    def forward(self,x,mask=None,ft=None):
        dev=x[:,-1,0]-x[:,-1,1]                          # 全局z单位偏差(机理核输入, WN前取出)
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=self.ln(self.embed(x.permute(0,2,1)))          # [B,C,D] 变量token
        if self.useF:
            tf=self.lnf(self.fembed(ft)).unsqueeze(1)    # [B,1,D] 结构化特征token
            t=torch.cat([t,tf],1)
        t=self.enc(t)
        o=self.head(t[:,:self.C]).permute(0,2,1)         # 只读回C个变量token
        o=o*sd_[:,None,:]+mu_[:,None,:]                  # ★重接窗口z均值/方差=全局z空间(11/29破案修复,与IT冠军同语义)
        if self.phys:                                    # Δy_phys(h)=dev·(e^{-h/T̂}−1), 网络学残差 (dev与o同在全局z空间,语义合法)
            h=torch.arange(1,self.H+1,device=o.device,dtype=o.dtype)
            T=torch.nn.functional.softplus(self.rawT)
            o[:,:,0]=o[:,:,0]+self.alpha*dev[:,None]*(torch.exp(-h/T)[None,:]-1)
        return o
def predict(alist,model,Fm,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(alist),bs):
            X,ok=make_w(alist[k:k+bs])
            out.append(model(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV),torch.from_numpy(Fm[k:k+bs]).to(DEV)).cpu().numpy())
    return np.concatenate(out)
XT,MT,YT=windows(AT); XV,MV,YV=windows(AV)
print(f'张量 train {XT.shape} 建好 {time.time()-t0:.0f}s',flush=True)
model=ITF(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,DO=DO,phys=PHYS,useF=FEAT).to(DEV)
opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
EPOCHS=1 if SMOKE else EPMAX; BS=256
best=-1e9; bad=0
def val_score():
    o=predict(AV,model,Fva,1024)
    plv=o[:,:,0]*sd+mu
    truth=np.stack([pv[i+1:i+1+HOR] for i in AV]); y=pv[AV]
    pdl=plv-y[:,None]; tdl=truth-y[:,None]
    a,b=pdl.mean(1),tdl.mean(1)
    s=((b-b.mean())**2).sum()
    return float(1-((a-b)**2).sum()/s)
for ep in range(EPOCHS):
    te=time.time(); tl=0.0
    perm=np.random.permutation(len(AT))
    for k in range(0,len(perm),BS):
        sel=perm[k:k+BS]
        X=torch.from_numpy(XT[sel]).to(DEV); Y=torch.from_numpy(YT[sel]).to(DEV)
        M=torch.from_numpy(MT[sel]).to(DEV); Fb=torch.from_numpy(Ftr[sel]).to(DEV)
        E=model(X,M,Fb)-Y
        loss=E[:,:,0].pow(2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
    v=val_score()
    mark=''
    if v>best: best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/itrfeat_{TAG}.pt'); mark=' ★'
    else: bad+=1
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f} val_meanΔR2 {v:.4f}{mark} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
model.load_state_dict(torch.load(f'{OUT}/itrfeat_{TAG}.pt',map_location=DEV))
print(f'训练完成 {time.time()-t0:.0f}s best_val_mean {best:.4f}',flush=True)
o=predict(A,model,Fte,1024)
pred_lv=o[:,:,0]*sd+mu
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2mean=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2h30=float(1-((pdl[:,29]-tdl[:,29])**2).sum()/((tdl[:,29]-tdl[:,29].mean())**2).sum())
mods=('C1机理残差头+' if PHYS else '')+('C2特征token' if FEAT else '')+(f'{NFEAT}维' if FEAT else '')
mods=mods.rstrip('+') if mods else '纯冠军架构'
res={'model':f'iTransformer+{mods} (d{D_MODEL}, lr{LR}, 仅PV, 窗归一)','note':'vs run7wnM 0.5636; C1核T̂=softplus可学习初值16.5(闭环=开环92.4/5.6)','n':len(A),
 'mean_dy30_R2':r2mean,'delta_R2_h30':r2h30,'dy30_MAE':float(np.abs(mp-mt).mean()),'dy30_RMSE':float(np.sqrt(((mp-mt)**2).mean())),
 'train_min':round(time.time()-t0,1)}
np.savez_compressed(f'{OUT}/itrfeat_{TAG}.npz',pred=pred_lv,anchors=A,block=run[A].astype(np.int32))
json.dump(res,open(f'{OUT}/itrfeat_{TAG}_结果.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)  # Windows移植: utf-8 (GBK默认编码遇 '̂' 崩)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
