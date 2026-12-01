# LoRA 种子评测 (q29 补种子 11/30 预备): /tmp/v106_lora_eval.py 的种子参数化版
# 管线逐行复用原脚本 (run1数据→20,152 test锚→attach(rank16,alpha32)→merge→predict_batch→均值Δy30 R²)
# 仅两处差异: ckpt 取 /tmp/tf_lora_ckpt_s{seed}/latest.pt; 产物名与 note 带 s{seed} 后缀
# 用法: python /tmp/v106_lora_eval_seed.py --mode full --seed 1
import json, os, time, argparse, importlib.util
import numpy as np
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['preview','full'],default='full')
ap.add_argument('--seed',type=int,required=True)
ap.add_argument('--ckpt',default=None)
A=ap.parse_args()
CKPT=A.ckpt or f'/tmp/tf_lora_ckpt_s{A.seed}/latest.pt'
assert os.path.exists(CKPT), f'ckpt 不存在: {CKPT}'
# 动态加载训练脚本复用其 attach_lora/merge_lora/load_lora/Spec/build_inputs (main有__main__守卫,安全)
spec=importlib.util.spec_from_file_location('lora_train','/tmp/v106_timesfm_lora_v1.py')
LT=importlib.util.module_from_spec(spec); spec.loader.exec_module(LT)
OUT='/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
HOR=30
TGT='2203_LIC_1019B.PV'; COV=['2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
f=np.load('/tmp/v106_run1_data.npz')
cols=list(f['cols']); mu_all=f['mu']; sd_all=f['sd']
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT]
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,mu_all,sd_all)}
z={c:(f[c]-st[c]['mean'])/st[c]['std'] for c in cols}
idx=np.where(aok&(split==2))[0]
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
anchors=[];Ws=[]
for i in idx:
    k=run[i]; W=min(8192,i-starts[k]+1)
    if W>=288: anchors.append(i); Ws.append(W)
anchors=np.array(anchors); Ws=np.array(Ws)
if A.mode=='preview':
    rng=np.random.default_rng(0); sel=np.zeros(len(anchors),bool)
    for k in np.unique(run[anchors]):
        m=np.where(run[anchors]==k)[0]
        take=max(5,int(round(1500*len(m)/len(anchors))))
        sel[rng.choice(m,size=min(take,len(m)),replace=False)]=True
    o=np.argsort(anchors[sel]); anchors=anchors[sel][o]; Ws=Ws[sel][o]
print(f'评测锚数 {len(anchors)} ({A.mode}, seed{A.seed}, ckpt {CKPT})',flush=True)
from timesfm import TimesFM3Forecaster
fc=TimesFM3Forecaster.from_pretrained('/Users/c/Documents/untitled folder/tsfm/weights/timesfm-3.0',
    device='mps',per_core_batch_size=32,local_files_only=True)
# 取底层torch模型并挂LoRA+merge (rank/alpha 与种子训练同: 16/32)
tm = getattr(fc,'model',None) or getattr(fc,'_model',None)
assert tm is not None, '找不到fc的torch模型属性,需人工核对'
LT.attach_lora(tm,rank=16,alpha=32)
import torch
ck=torch.load(CKPT,map_location='mps',weights_only=False)
LT.load_lora(tm,ck.get('lora',ck),strict=True)
n=LT.merge_lora(tm)
print(f'LoRA已merge ({n}个Linear)',flush=True)
mu,sd=st[TGT]['mean'],st[TGT]['std']
t0=time.time(); P=[]; CH=512
for ci in range(0,len(anchors),CH):
    a=anchors[ci:ci+CH]; w=Ws[ci:ci+CH]
    ctx=[np.ascontiguousarray(z[TGT][i-ww+1:i+1]) for i,ww in zip(a,w)]
    cov=[np.ascontiguousarray(np.stack([z[c][i-ww+1:i+1] for c in COV])) for i,ww in zip(a,w)]
    out=fc.predict_batch(contexts=ctx,horizon=HOR,past_only_covariates=cov,past_future_covariates=None,
        return_quantiles=True,use_symmetric_averaging=False,make_positive=False,use_znorm=False,
        padding_mode='none',sort_quantiles=True)
    P.append(np.stack([np.asarray(o.quantiles).mean(axis=1) for o in out]))
    el=time.time()-t0
    print(f'{ci//CH+1}/{(len(anchors)+CH-1)//CH} elapsed {el:.0f}s eta {el/max(1,ci+CH)*(len(anchors)-ci-CH)/60:.0f}min',flush=True)
pred=np.concatenate(P)*sd+mu
tag=f'lora_{A.mode}_s{A.seed}'
np.savez_compressed(f'{OUT}/timesfm3_{tag}.npz',pred=pred,anchors=anchors.astype(np.int64))
truth=np.stack([pv[i+1:i+1+HOR] for i in anchors]); y=pv[anchors]
pdl=pred-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
res={'note':f'TimesFM3 LoRA(rank16,alpha32,1200步,seed{A.seed}) {A.mode}','n':len(anchors),'mean_dy30_R2':r2,
 'dy30_MAE':float(np.abs(mp-mt).mean())}
json.dump(res,open(f'{OUT}/timesfm3_{tag}_结果.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False),flush=True)
