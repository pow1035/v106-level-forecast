# v106_probe_extract_enc512.py (12/07): 抽取主模型编码器末层6token均值池化512维表征(全val)
# 用途: 越限预警训练级W3臂(见预注册_越限预警训练级_1207.md)
# 正确性兜底: 同一前向的pred必须复现sanity R2=0.7586±0.005(parity已证路径逐字同源)
import numpy as np, torch, torch.nn as nn, time
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
HOR=30; LOOK=120
TGT='2203_LIC_1019B.PV'
CH=[TGT,'2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
t0=time.time()
f=np.load('/Users/c/v106_github/data/run5b_data.npz')
cols=list(f['cols'])
run=f['run']; aok=f['aok']; pv=f[TGT]
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
Z=np.stack([(f[c]-st[c]['mean'])/st[c]['std'] for c in CH],axis=1).astype(np.float32)
mu,sd=st[TGT]['mean'],st[TGT]['std']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
AV=np.where(aok&(f['split_i']==1))[0].astype(np.int64)
assert len(AV)==23793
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
AT=np.where(aok&(f['split_i']==0))[0].astype(np.int64)
Fpool=build_feats(AT); Fva=build_feats(AV)
fm,fs_=Fpool.mean(0),Fpool.std(0)+1e-6   # train统计(与正典一致, sanity已证)
del Fpool

torch.manual_seed(0)
class ITF(nn.Module):
    def __init__(self,C,L,H,F,D=512,HD=8):
        super().__init__()
        self.C=C; self.H=H
        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D); self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D)
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=512,dropout=0.1,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,2); self.head=nn.Linear(D,H)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.hq=nn.Parameter(torch.zeros(H,D)); nn.init.normal_(self.hq,std=0.02)
        self.qteach=nn.Linear(1,D)
        self.hattn=nn.MultiheadAttention(D,8,dropout=0.0,batch_first=True)
        self.hhead=nn.Linear(D,1); nn.init.zeros_(self.hhead.weight); nn.init.zeros_(self.hhead.bias)
    def forward(self,x,ft,tch):
        anchor_z=x[:,-1,0]
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=self.ln(self.embed(x.permute(0,2,1)))
        tf=self.lnf(self.fembed(ft)).unsqueeze(1)
        t=torch.cat([t,tf],1)
        t=self.enc(t)                    # (B,6,D) 编码器末层
        pooled=t.mean(1)                 # 6token均值池化 -> (B,512) 抽取目标
        h=torch.arange(1,self.H+1,device=t.device,dtype=t.dtype)
        wcum=torch.cumsum(self.H+1-h,0)/(self.H*(self.H+1)/2)
        q=self.hq.unsqueeze(0).expand(x.shape[0],-1,-1)
        q=q+self.qteach((tch[:,None]*wcum[None,:])[...,None].to(q.dtype))
        att,_=self.hattn(q,t,t); corr=self.hhead(att).squeeze(-1)
        return (anchor_z[:,None]+tch[:,None]*wcum[None,:]+corr).unsqueeze(-1), pooled

_b=np.load('/Users/c/v106_github/baseline_baselines/r729r_born.npz')
def _tmap(alist,pred_seg,seg_anchor):
    pos=np.searchsorted(seg_anchor,np.asarray(alist))
    assert np.array_equal(seg_anchor[pos],np.asarray(alist))
    return pred_seg[pos].astype(np.float64)
TCH_VA=(_tmap(AV,_b['pred_va'],AV)/sd).astype(np.float32); del _b
def make_w(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
model=ITF(len(CH),LOOK,HOR,330)
model.load_state_dict(torch.load(f'{OUT}/itrfeat_itfhq_s0.pt',map_location='cpu'),strict=True)
model=model.to('mps').eval()
o=[]; reps=[]; B=4096
with torch.no_grad():
    for k in range(0,len(AV),B):
        X,ok=make_w(AV[k:k+B])
        Ft=((build_feats(AV[k:k+B])-fm)/fs_).astype(np.float32)
        out,pl=model(torch.from_numpy(X).to('mps'),torch.from_numpy(Ft).to('mps'),torch.from_numpy(TCH_VA[k:k+B]).to('mps'))
        o.append(out[:,:,0].cpu().numpy()*sd+mu)
        reps.append(pl.cpu().numpy().astype(np.float32))
pred=np.concatenate(o).mean(axis=1)-pv[AV]
rep=np.concatenate(reps)
ty=np.stack([pv[i+1:i+1+HOR] for i in AV]).mean(1)-pv[AV]
san=float(1-((pred-ty)**2).sum()/((ty-ty.mean())**2).sum())
assert abs(san-0.7586)<0.005, f'PARITY FAIL: {san:.4f}'
assert rep.shape==(23793,512), f'rep shape {rep.shape}'
np.save('/tmp/itfhq_val_enc512.npy',rep)
print(f'抽取完成 {time.time()-t0:.0f}s  parity R2={san:.4f} ✓  rep {rep.shape} -> /tmp/itfhq_val_enc512.npy')
