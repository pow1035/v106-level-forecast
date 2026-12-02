# -*- coding: utf-8 -*-
"""刀C dAux 收尾: 审计 + 配对 vs v2 (12-02)。"""
import io, json, os, sys
import numpy as np

ROOT = r'C:\Users\hp\v106-level-forecast'
sys.path.insert(0, os.path.join(ROOT, 'baseline_baselines'))
import common  # noqa: E402

LOG = os.path.join(ROOT, 'results_baseline', 'ftx_logs')
D1 = np.load(os.path.join(ROOT, 'data', 'v106_run1_data.npz'), allow_pickle=True)
pv = D1['2203_LIC_1019B.PV'].astype(np.float64)
raw, mu, sd, run, split, aok = common.load_raw()
atrn, aval, atst, starts, w = common.build_anchors(run, split, aok)
HOR = 30
truth = np.stack([pv[i + 1:i + 1 + HOR] for i in atst])
y = pv[atst]
mt = (truth - y[:, None]).mean(1)
blk = run[atst].astype(int)

def r2_of(pred):
    m = (pred - y[:, None]).mean(1)
    return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

V2 = {0: 0.7068, 1: 0.7102, 2: 0.7038}
out = {'预注册': 'vs v2 0.7069 门Δ>=+0.01; 披露: 损失函数改动', 'v2同种子': V2}
rows = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_ftx_daux_s{k}.npz'))
    aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), blk)))
    with io.open(os.path.join(LOG, f'itrfeat_ftx_daux_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    r = float(r2_of(z['pred']))
    rows[f's{k}'] = dict(test=round(r, 4), v2=V2[k], delta_v2=round(r - V2[k], 4),
                         r2_match=bool(abs(j['mean_dy30_R2'] - r) < 1e-3), audit=aud)
    print(f'daux s{k}: test={r:.4f} Δv2={r-V2[k]:+.4f} audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
out['daux'] = rows
out['均值'] = round(float(np.mean(vals)), 4)
out['Δv2均值'] = round(float(np.mean([rows[f's{k}']['delta_v2'] for k in (0, 1, 2)])), 4)
out['判定'] = '否决(三种子全负, 训练目标对准判据假设证伪)'
with io.open(os.path.join(ROOT, 'results_baseline', 'daux_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('DONE', flush=True)
