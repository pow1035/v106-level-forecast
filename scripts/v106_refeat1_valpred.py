# refeat1 val+test 预测重生 (载入已存checkpoint): 供三方val选权融合
import numpy as np, torch, torch.nn as nn, json, time
t0=time.time()
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
HOR=30; LOOK=120
TGT='2203_LIC_1019B.PV'
CH=[TGT,'2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
f=np.load('/tmp/v106_run1_data.npz')
cols=list(f['cols'])
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT]
Z=np.stack([(f[c]-st[c]['mean'])/st[c]['std'] for c in CH],1).astype(np.float32)
mu,sd=st[TGT]['mean'],st[TGT]['std']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AV=anchors_of(1,0); A=anchors_of(2,288)
def make_w(alist):
    ii=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=ii>=bs
    Xw=Z[np.clip(ii,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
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
Fva=build_feats(AV); Fte=build_feats(A)
Ftr_raw=build_feats(anchors_of(0,0))
fm,fs_=Ftr_raw.mean(0),Ftr_raw.std(0)+1e-6
Fva=((Fva-fm)/fs_).astype(np.float32); Fte=((Fte-fm)/fs_).astype(np.float32)
class ITF(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1):
        super().__init__()
        self.C=C
        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D); self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D)
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL); self.head=nn.Linear(D,H)
    def forward(self,x,ft):
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=self.ln(self.embed(x.permute(0,2,1)))
        tf=self.lnf(self.fembed(ft)).unsqueeze(1)
        t=self.enc(torch.cat([t,tf],1))
        o=self.head(t[:,:self.C]).permute(0,2,1)
        return o*sd_[:,None,:]+mu_[:,None,:]
DEV='mps' if torch.backends.mps.is_available() else 'cpu'
model=ITF(len(CH),LOOK,HOR,126).to(DEV)
model.load_state_dict(torch.load(f'{OUT}/itrfeat_refeat1.pt',map_location=DEV))
model.eval()
def predict(alist,Fm):
    out=[]
    with torch.no_grad():
        for k in range(0,len(alist),1024):
            X,ok=make_w(alist[k:k+1024])
            out.append(model(torch.from_numpy(X).to(DEV),torch.from_numpy(Fm[k:k+1024]).to(DEV)).cpu().numpy())
    return np.concatenate(out)
pvv=predict(AV,Fva)[:,:,0]*sd+mu
pte=predict(A,Fte)[:,:,0]*sd+mu
# 自检: test应=0.6583
tdl=np.stack([pv[i+1:i+1+HOR] for i in A])-pv[A][:,None]
mp=(pte-pv[A][:,None]).mean(1); mt=tdl.mean(1)
r2=1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum()
np.savez_compressed(f'{OUT}/itrfeat_refeat1_valpred.npz',pred=pvv,anchors=AV)
print(f'test复核 R²={r2:.4f} (应≈0.6583); val预测已存 n={len(AV)}; 耗时{time.time()-t0:.0f}s')
