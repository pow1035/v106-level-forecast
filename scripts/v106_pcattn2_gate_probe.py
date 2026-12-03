# pcattn2 门值探针 (12-03): 读 ckpt 的逐层逐头 gate + 与阈值对照 — "拓扑是否挣到存在证据"的附加验收
# gra 对照: 门≈0.002=关闭(诚实无害); sigqk γ=纯wd时钟(零任务信号). 本探针: 若门>0.05 且跨种子方向一致=拓扑挣到存在证据; 门≈0=attention 诚实关门(非劣入典形态); 门<0=拓扑有害被门拒
import json, sys
import torch
seeds=['0','1','2']
out={}
for s in seeds:
    try:
        sd=torch.load(f'results_baseline/ftx_logs/itrfeat_pcattn2_s{s}.pt',map_location='cpu')
    except Exception as e:
        print(f's{s}: ckpt读取失败 {e}'); sys.exit(1)
    lay={}
    for k in sd:
        if k.endswith('.gate'):
            lay['L'+k.split('.')[2]]=[round(float(v),4) for v in sd[k]]
    out['s'+s]=lay
    print(f's{s}: '+json.dumps(lay),flush=True)
gates=[g for lay in out.values() for v in lay.values() for g in v]
mx=max(abs(g) for g in gates)
pos=sum(1 for g in gates if g>0.05); neg=sum(1 for g in gates if g<-0.05)
verdict='OPEN(拓扑挣到存在证据)' if pos>=2 else ('CLOSED(诚实关门,非劣入典形态)' if mx<=0.05 else 'MIXED/REJECTED')
print('门值max|g|=%.4f, >0.05的头数=%d, <-0.05的头数=%d → %s'%(mx,pos,neg,verdict),flush=True)
json.dump({'layers':out,'max_abs_gate':round(mx,4),'heads_gt_0.05':pos,'heads_lt_-0.05':neg,'verdict':verdict},open('results_baseline/pcattn2_门值探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
