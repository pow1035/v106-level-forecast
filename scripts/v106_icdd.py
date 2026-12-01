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
def windows(alist):
    X,ok=make_w(alist)
    Y=np.stack([Z[i+1:i+1+HOR] for i in alist])
    return X,ok,Y.astype(np.float32)
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
print('device',DEV,flush=True)
class ICDD(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1,useF=True,intg=0):
        super().__init__()
        self.C=C; self.H=H; self.useF=useF; self.intg=intg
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
        o=self.head(t[:,:self.C]).permute(0,2,1)          # [B,H,C] 增量或路径(z空间)
        if self.intg==1:
            path=anchor[:,None]+torch.cumsum(o[:,:,0],dim=1)   # ★积分硬约束: PV̂=锚+cumsum(d̂)
            o=torch.cat([path[:,:,None],o[:,:,1:]],2)
        elif self.intg==2:
            o1=o*sd_[:,None,:]+mu_[:,None,:]                    # 直出路径(重接,冠军语义)
            path=anchor[:,None]+torch.cumsum(o[:,:,0],dim=1)    # 积分路径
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
XT,MT,YT=windows(AT); XV,MVw,YV=windows(AV)
print(f'张量 train {XT.shape} val {XV.shape} 建好 {time.time()-t0:.0f}s',flush=True)
model=ICDD(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,DO=DO,useF=NFEAT>0,intg=INTG).to(DEV)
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
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
    v=val_score()
    mark=''
    if v>best: best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/icdd_{TAG}.pt'); mark=' ★'
    else: bad+=1
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f} val_meanΔR2 {v:.4f}{mark} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
model.load_state_dict(torch.load(f'{OUT}/icdd_{TAG}.pt',map_location=DEV))
print(f'训练完成 {time.time()-t0:.0f}s best_val_mean {best:.4f}',flush=True)
o=predict(A,model,Fte,1024)
pred_lv=o[:,:,0]*sd+mu
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2mean=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2h30=float(1-((pdl[:,29]-tdl[:,29])**2).sum()/((tdl[:,29]-tdl[:,29].mean())**2).sum())
res={'model':f'ICDD (d{D_MODEL}, INTG={INTG}, FEATSET={FEATSET}, MTAUX={MTLOSS}, {len(CH)}通道, 语义修复版)','note':'vs 冠军0.5636/机理ridge 0.6730','n':len(A),
 'mean_dy30_R2':r2mean,'delta_R2_h30':r2h30,'dy30_MAE':float(np.abs(mp-mt).mean()),'dy30_RMSE':float(np.sqrt(((mp-mt)**2).mean())),
 'train_min':round(time.time()-t0,1)}
np.savez_compressed(f'{OUT}/icdd_{TAG}.npz',pred=pred_lv,anchors=A,block=run[A].astype(np.int32))
json.dump(res,open(f'{OUT}/icdd_{TAG}_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)
