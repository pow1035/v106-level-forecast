# GRU ep1 checkpoint 独立评测 (被提前终止的gru1): tt_gru1.pt → test 均值Δy30 R²
import json, numpy as np, torch, torch.nn as nn, time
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
idx=np.where(aok&(split==2))[0]
A=np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=288],dtype=np.int64)
def make_w(alist):
    ii=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=ii>=bs
    Xw=Z[np.clip(ii,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
class GRU(nn.Module):
    def __init__(self,C,L,H,D=512,EL=2,DO=0.1):
        super().__init__()
        self.wn=True
        self.rnn=nn.GRU(C,D,num_layers=EL,dropout=DO,batch_first=True)
        self.head=nn.Linear(D,H)
    def forward(self,x,mask=None):
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        o,_=self.rnn(x)
        oh=self.head(o[:,-1])
        return oh*sd_[:,0:1]+mu_[:,0:1]
DEV='mps' if torch.backends.mps.is_available() else 'cpu'
model=GRU(len(CH),LOOK,HOR).to(DEV)
model.load_state_dict(torch.load(f'{OUT}/tt_gru1.pt',map_location=DEV))
model.eval()
t0=time.time(); out=[]
with torch.no_grad():
    for k in range(0,len(A),1024):
        X,ok=make_w(A[k:k+1024])
        out.append(model(torch.from_numpy(X).to(DEV)).cpu().numpy())
pred=np.concatenate(out)*sd+mu
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
res={'model':'GRU 2x512 (ep1 best checkpoint, CPU训练被提前终止)', 'val_ep1_0.3818':'见日志', 'n':len(A),'mean_dy30_R2':r2,
     'dy30_MAE':float(np.abs(mp-mt).mean()),'eval_s':round(time.time()-t0,1)}
np.savez_compressed(f'{OUT}/grubaseline_gru1.npz',pred=pred,anchors=A,block=run[A].astype(np.int32))
json.dump(res,open(f'{OUT}/grubaseline_gru1_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False))
