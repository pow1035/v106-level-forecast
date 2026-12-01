# iTransformer v1-test 公平基线 (11/28): v1-train 正经训练, val 早停, test 与 TimesFM 完全同锚同指标
# 输入: 5通道×120min (滤波PV+SV+FT_1040+TIC_1285+FIC_1009, train-only z-score, 与TimesFM同约定)
# 输出: 未来30min逐分钟5通道; 评测取PV通道 → Δy版(主口径)+液位版(对照) 双口径
# 产出(OUT=时序大模型_test_v1/): itransformer_{TAG}.npz / _结果.json / _逐步R2.csv / _分块.csv / itr_{TAG}.pt (TAG环境变量默认run1)
# SMOKE=1 时: CPU+2000训练锚+1epoch 端到端验证, 产物写 /tmp/itr_smoke_*
import json,time,os,sys
import numpy as np
ND='/Users/c/Desktop/v106 new'; OUT=os.environ.get('OUTDIR',f'{ND}/v1切分/时序大模型_test_v1')
HOR=30; SMOKE=os.environ.get('SMOKE')=='1'; LOOK=int(os.environ.get('LOOK','120')); LOSS_MODE=os.environ.get('LOSS_MODE','all'); WN=os.environ.get('USE_NORM')=='1'
LR=float(os.environ.get('LR','1e-3')); PAT=int(os.environ.get('PAT','4')); EPMAX=int(os.environ.get('EPMAX','24'))
D_MODEL=int(os.environ.get('D_MODEL','512')); DY_TGT=os.environ.get('DY_TGT')=='1'
TAG=os.environ.get('TAG','run1'); WD=float(os.environ.get('WD','1e-4'))
MODEL=os.environ.get('MODEL','itr'); VALSEL=os.environ.get('VALSEL','h30')
CHS=os.environ.get('CH'); PFX='itransformer' if MODEL=='itr' else ('grubaseline' if MODEL=='gru' else 'ttransformer')
EL=int(os.environ.get('EL','2')); DO=float(os.environ.get('DO','0.1')); SEED=int(os.environ.get('SEED','0'))
NCLIP=float(os.environ.get('NORMCLIP','0'))  # 窗归一化后截断±NCLIP(阶跃通道防护,0=关)
WGT=float(os.environ.get('WGT','0'))         # 样本加权: w∝(|Δy30|+1e-4)^WGT 归一,聚焦大偏差(0=关)
TGT=os.environ.get('TGT','2203_LIC_1019B.PV')
CH=([TGT]+[c.strip() for c in CHS.split(',')]) if CHS else [TGT,'2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
if SMOKE: OUT='/tmp'

f=np.load(os.environ.get('DATA','/tmp/v106_run1_data.npz'))
cols=list(f['cols']); mu_all=f['mu']; sd_all=f['sd']
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,mu_all,sd_all)}
assert all(c in cols for c in CH), f'CH缺列: {set(CH)-set(cols)}'
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT]
Z=np.stack([(f[c]-st[c]['mean'])/st[c]['std'] for c in CH],axis=1).astype(np.float32)  # [N,5]
mu,sd=st[TGT]['mean'],st[TGT]['std']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0)
A=anchors_of(2,288)  # 与 TimesFM 完全一致 (20,152)
ESB=os.environ.get('ESB')=='1'  # ESB=1: 早停改用train内部每5块留1块→val成为干净held-out(为融合供val预测)
if ESB:
    trb=np.array(sorted(set(run[AT])))
    esb=set(trb[::5].tolist())
    esm=np.isin(run[AT],np.array(sorted(esb)))
    ATes=AT[esm]; AT=AT[~esm]
    print(f'ESB内部早停: fit {len(AT)} / es {len(ATes)}',flush=True)
else:
    ATes=AV
print(f'锚点 train {len(AT)} / val {len(AV)} / test {len(A)}',flush=True)
if SMOKE:
    rng0=np.random.default_rng(0); AT=rng0.choice(AT,2000,replace=False); AV=AV[:400]; A=A[:300]

def make_w(alist):  # 窗口不足LOOK时按块起点零填充; 返回mask供窗内归一化忽略padding
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32)
    Xw[~ok]=0.0
    return Xw,ok
def windows(alist):
    X,ok=make_w(alist)
    Y=np.stack([Z[i+1:i+1+HOR] for i in alist])  # 归一化未来30min水平值 [N,30,5]
    if DY_TGT: Y=(Y - Z[alist][:,None,:]).astype(np.float32)  # Δy 目标
    return X,ok,Y.astype(np.float32)
def apply_tgt(o,alist):
    if DY_TGT: o=o+(Z[alist][:,0] if o.ndim==2 else Z[alist][:,None,:])
    return o

import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
DEV=os.environ.get('DEV','mps') if (not SMOKE and torch.backends.mps.is_available()) else 'cpu'
print('device',DEV,flush=True)

class IT(nn.Module):  # iTransformer (ICLR'24): 变量为token + 官方use_norm窗内实例归一化
    def __init__(self,C,L,H,D=512,EL=2,HD=8,FF=512,DO=0.1):
        super().__init__()
        self.embed=nn.Linear(L,D); self.ln=nn.LayerNorm(D); self.wn=WN
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL)
        self.head=nn.Linear(D,H)
    def forward(self,x,mask=None):   # x [B,L,5], mask [B,L]bool(块起点padding=False)
        if self.wn:
            if mask is not None and not bool(mask.all()):
                m=mask.unsqueeze(-1).float(); cnt=torch.clamp(m.sum(1),min=1.0)
                mu=(x*m).sum(1)/cnt                                    # padding不进均值
                sd=torch.sqrt((((x-mu[:,None,:])*m)**2).sum(1)/cnt+1e-5)
            else:
                mu=x.mean(1); sd=x.std(1,unbiased=False)
            x=(x-mu[:,None,:])/(sd[:,None,:]+1e-5)
            if NCLIP: x=torch.clamp(x,-NCLIP,NCLIP)
        t=self.ln(self.embed(x.permute(0,2,1)))   # [B,5,D] 每个变量一条token
        t=self.enc(t)                             # 变量间attention
        o=self.head(t).permute(0,2,1)             # [B,30,5]
        if self.wn: o=o*sd[:,None,:]+mu[:,None,:]  # ★重接窗口z均值/方差=恢复全局z空间(11/29破案: 00:12补丁误删,冠军语义)
        return o

class TT(nn.Module):  # 时间token对照: 每分钟CH→D维token+位置编码, attention跨120步, 末token出30步PV
    def __init__(self,C,L,H,D=512,EL=2,HD=8,FF=512,DO=0.1):
        super().__init__()
        self.inp=nn.Linear(C,D); self.pos=nn.Parameter(torch.randn(1,L,D)*0.02); self.ln=nn.LayerNorm(D); self.wn=WN
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL)
        self.head=nn.Linear(D,H)
    def forward(self,x,mask=None):
        if self.wn:
            if mask is not None and not bool(mask.all()):
                m=mask.unsqueeze(-1).float(); cnt=torch.clamp(m.sum(1),min=1.0)
                mu_=(x*m).sum(1)/cnt
                sd_=torch.sqrt((((x-mu_[:,None,:])*m)**2).sum(1)/cnt+1e-5)
            else:
                mu_=x.mean(1); sd_=x.std(1,unbiased=False)
            x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
            if NCLIP: x=torch.clamp(x,-NCLIP,NCLIP)
        t=self.ln(self.inp(x)+self.pos)           # [B,120,D]
        t=self.enc(t)
        o=self.head(t[:,-1])                      # [B,30] 仅PV路径
        if self.wn: o=o*sd_[:,0:1]+mu_[:,0:1]     # ★PV通道窗口z均值/方差重接=全局z空间
        return o

class GRU(nn.Module):  # LSTM/GRU 基线(消融用): 同输入同窗归一, 2层GRU→末隐→30步PV路径
    def __init__(self,C,L,H,D=512,EL=2,HD=8,FF=512,DO=0.1):
        super().__init__()
        self.wn=WN
        self.rnn=nn.GRU(C,D,num_layers=EL,dropout=DO,batch_first=True)
        self.head=nn.Linear(D,H)
    def forward(self,x,mask=None):
        if self.wn:
            if mask is not None and not bool(mask.all()):
                m=mask.unsqueeze(-1).float(); cnt=torch.clamp(m.sum(1),min=1.0)
                mu_=(x*m).sum(1)/cnt
                sd_=torch.sqrt((((x-mu_[:,None,:])*m)**2).sum(1)/cnt+1e-5)
            else:
                mu_=x.mean(1); sd_=x.std(1,unbiased=False)
            x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
            if NCLIP: x=torch.clamp(x,-NCLIP,NCLIP)
        o,_=self.rnn(x)
        oh=self.head(o[:,-1])                     # [B,30] 仅PV路径
        if self.wn: oh=oh*sd_[:,0:1]+mu_[:,0:1]   # ★同TT: PV通道窗口重接
        return oh


def predict(alist,model,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(alist),bs):
            X,ok=make_w(alist[k:k+bs])
            out.append(apply_tgt(model(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV)).cpu().numpy(),alist[k:k+bs]))
    return np.concatenate(out)   # [N,30,5] 归一化

def dy_r2(pred_lv,alist):  # pred_lv [N,30] 已反归一化水平
    truth=np.stack([pv[i+1:i+1+HOR] for i in alist]); y=pv[alist]
    r2l=np.array([1-((pred_lv[:,h]-truth[:,h])**2).sum()/((truth[:,h]-truth[:,h].mean())**2).sum() for h in range(HOR)])
    pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
    r2d=np.array([1-((pdl[:,h]-tdl[:,h])**2).sum()/((tdl[:,h]-tdl[:,h].mean())**2).sum() for h in range(HOR)])
    return r2l,r2d,pdl,tdl

# ---------- 训练 ----------
t0=time.time()
XT,MT,YT=windows(AT); XV,MV,YV=windows(AV)
print(f'张量 train {XT.shape} val {XV.shape} 建好 {time.time()-t0:.0f}s',flush=True)
model=(IT if MODEL=='itr' else (GRU if MODEL=='gru' else TT))(len(CH),LOOK,HOR,D=D_MODEL,EL=EL,DO=DO).to(DEV)
opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
EPOCHS=1 if SMOKE else EPMAX; BS=256
best=-1e9; bad=0
def val_score():
    o=predict(ATes,model,1024)
    plv=(o if o.ndim==2 else o[:,:,0])*sd+mu
    truth=np.stack([pv[i+1:i+1+HOR] for i in ATes]); y=pv[ATes]
    pdl=plv-y[:,None]; tdl=truth-y[:,None]
    if VALSEL=='mean': a,b=pdl.mean(1),tdl.mean(1)
    else: a,b=pdl[:,29],tdl[:,29]
    s=((b-b.mean())**2).sum()
    return float(1-((a-b)**2).sum()/s)
for ep in range(EPOCHS):
    te=time.time()
    tl=0.0
    perm=np.random.permutation(len(AT))
    for k in range(0,len(perm),BS):
        sel=perm[k:k+BS]
        X=torch.from_numpy(XT[sel]).to(DEV); Y=torch.from_numpy(YT[sel]).to(DEV)
        M=torch.from_numpy(MT[sel]).to(DEV)
        E=model(X,M)-Y if MODEL=='itr' else model(X,M)-Y[:,:,0]
        if MODEL=='gru': eb=E.pow(2)  # [B] 仅PV路径
        if MODEL=='itr' and LOSS_MODE=='tgt': eb=E[:,:,0].pow(2)
        elif MODEL=='itr' and LOSS_MODE=='aux': eb=E[:,:,0].pow(2)+0.25*E[:,:,1:].pow(2).mean(-1)
        else: eb=E.pow(2).mean(-1) if E.ndim==3 else E.pow(2)
        if WGT:
            dy=(Y[:,:,0]-X[:,-1,0][:,None]).abs().mean(1)
            w=(dy+1e-4).pow(WGT); w=w/w.mean()
            loss=(eb*(w[:,None] if eb.ndim==2 else w)).mean()
        else:
            loss=eb.mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
    v=val_score()
    mark=''
    if v>best: best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/{"itr_" if MODEL=="itr" else "tt_"}{TAG}.pt'); mark=' ★'
    else: bad+=1
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f} val_{VALSEL}ΔR2 {v:.4f}{mark} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
model.load_state_dict(torch.load(f'{OUT}/{"itr_" if MODEL=="itr" else "tt_"}{TAG}.pt',map_location=DEV))
print(f'训练完成 {time.time()-t0:.0f}s best_val_h30 {best:.4f}',flush=True)

# ---------- 测试评测 (同20,152锚) ----------
t1=time.time()
o=predict(A,model,1024)                       # [N,30,5] 归一化
pred_lv=(o if o.ndim==2 else o[:,:,0])*sd+mu  # 反归一化水平
r2l,r2d,pdl,tdl=dy_r2(pred_lv,A)
res={'model':f'{"iTransformer" if MODEL=="itr" else "TimeToken-Transformer"} (d{D_MODEL} e2, lookback {LOOK}, lr{LR}, {"Δy损失" if DY_TGT else "level损失"}, {"仅PV" if LOSS_MODE=="tgt" else "5通道"}, {"窗归一" if WN else "无窗归一"}, {len(CH)}通道, wd{WD})','note':'同20,152锚公平基线','n':len(A),
 'level_R2_1_10':float(r2l[:10].mean()),'level_R2_1_30':float(r2l.mean()),
 'delta_R2_1_10':float(r2d[:10].mean()),'delta_R2_1_30':float(r2d.mean()),'delta_R2_h30':float(r2d[29]),
 'dy30_MAE':float(np.abs(pdl[:,29]-tdl[:,29]).mean()),'dy30_RMSE':float(np.sqrt(((pdl[:,29]-tdl[:,29])**2).mean())),
 'train_min':round(time.time()-t0,1)}
import pandas as pd
pd.DataFrame({'h':range(1,HOR+1),'level_R2':r2l,'delta_R2':r2d}).to_csv(f'{OUT}/{PFX}_{TAG}_逐步R2.csv',index=False,encoding='utf-8-sig')
blk=run[A]
rows=[]
for b in np.unique(blk):
    mm=np.where(blk==b)[0]
    rd=np.array([1-((pdl[mm,h]-tdl[mm,h])**2).sum()/((tdl[mm,h]-tdl[mm,h].mean())**2).sum() for h in range(HOR)])
    rows.append({'块':int(b),'n':len(mm),'a10':float(rd[:10].mean()),'a30':float(rd.mean()),'h30':float(rd[29])})
pd.DataFrame(rows).to_csv(f'{OUT}/{PFX}_{TAG}_分块.csv',index=False,encoding='utf-8-sig')
SVKEY=CH[1] if len(CH)>1 and 'SV' in CH[1] else None
svz=np.round(f[SVKEY]*2)/2 if SVKEY else None
srows=[]
for v in ([7.5,8.0,8.5,11.0,11.5] if svz is not None else []):
    mm=np.where(svz[A]==v)[0]
    if len(mm)==0: continue
    rd=np.array([1-((pdl[mm,h]-tdl[mm,h])**2).sum()/((tdl[mm,h]-tdl[mm,h].mean())**2).sum() for h in range(HOR)])
    srows.append({'SV档':float(v),'n':len(mm),'a10':float(rd[:10].mean()),'a30':float(rd.mean()),'h30':float(rd[29])})
pd.DataFrame(srows).to_csv(f'{OUT}/{PFX}_{TAG}_分SV档.csv',index=False,encoding='utf-8-sig')
mno=np.where(blk!=39)[0]
rd39=np.array([1-((pdl[mno,h]-tdl[mno,h])**2).sum()/((tdl[mno,h]-tdl[mno,h].mean())**2).sum() for h in range(HOR)])
res['no39_delta_R2_1_30']=float(rd39.mean()); res['no39_delta_R2_h30']=float(rd39[29]); res['no39_n']=int(len(mno))
np.savez_compressed(f'{OUT}/{PFX}_{TAG}.npz',pred=pred_lv,anchors=A,block=blk.astype(np.int32))
if ESB:  # 干净val预测(训练全程未触碰AV) → 供三方融合val选权
    ov=predict(AV,model,1024); plv_v=(ov if ov.ndim==2 else ov[:,:,0])*sd+mu
    np.savez_compressed(f'{OUT}/{PFX}_{TAG}_valpred.npz',pred=plv_v,anchors=AV)
    print('val预测已存 (ESB干净口径)',flush=True)
json.dump(res,open(f'{OUT}/{PFX}_{TAG}_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'评测完成 {time.time()-t1:.0f}s, 总耗时 {time.time()-t0:.0f}s',flush=True)
