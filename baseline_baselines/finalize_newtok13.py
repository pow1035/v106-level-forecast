# -*- coding: utf-8 -*-
"""newtok13 收尾: 审计 + 配对 vs v2 (12-02)。"""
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

def r2_of(pred):
    m = (pred - y[:, None]).mean(1)
    return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

V2 = {0: 0.7068, 1: 0.7102, 2: 0.7038}
out = {'预注册': 'vs v2 0.7069 门Δ>=+0.01; 单变量=13新通道升格完整变量token(19token)',
       '解读': 'Δ≈0 未过门 — 与diag_attention_probe(v2的attention死亡)自洽: 口粮给了不吃饭的机制; token侧证毕, 转attention侧(刀G gatt)'}
rows = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_ftx_newtok13_s{k}.npz'))
    aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), run[atst].astype(int))))
    with io.open(os.path.join(LOG, f'itrfeat_ftx_newtok13_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    r = float(r2_of(z['pred']))
    rows[f's{k}'] = dict(test=round(r, 4), v2=V2[k], delta_v2=round(r - V2[k], 4),
                         r2_match=bool(abs(j['mean_dy30_R2'] - r) < 1e-3), audit=aud)
    print(f'newtok13 s{k}: test={r:.4f} Δv2={r-V2[k]:+.4f} audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
out['newtok13'] = rows
out['均值'] = round(float(np.mean(vals)), 4)
out['Δv2均值'] = round(float(np.mean([rows[f's{k}']['delta_v2'] for k in (0, 1, 2)])), 4)
out['判定'] = '未过门(Δ≈0)'
with io.open(os.path.join(ROOT, 'results_baseline', 'newtok13_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('DONE', flush=True)
