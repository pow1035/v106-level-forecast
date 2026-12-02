# -*- coding: utf-8 -*-
"""rffa(闭式锚非线性升级刀) 收尾: 审计 + 逐种子配对块bootstrap vs gza2 + 门判定 (12-02晚)。
臂: 解空间729→985(固定RFF映射, σ带宽val选定), 等价RBF核岭回归进ITF, 交替闭式重解照旧。
门: 均值Δ>=+0.005且≥2/3正 vs gza2 0.7670 (基线从npz现算)。"""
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
ub = np.unique(blk)
idx_by_b = [np.where(blk == b)[0] for b in ub]

def r2_of(pred):
    m = (pred - y[:, None]).mean(1)
    return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

GZA2 = {k: float(r2_of(np.load(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}.npz'))['pred'])) for k in (0, 1, 2)}
GZA2_MEAN = round(float(np.mean(list(GZA2.values()))), 4)
RIDGE = 0.7507
out = {'基座': f'gza2 {GZA2_MEAN} (npz现算)', 'R1569岭回归': RIDGE,
       '门': '均值Δ>=+0.005 且 ≥2/3种子为正 vs gza2'}
rows = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_rffa_s{k}.npz'))
    aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), blk)))
    with io.open(os.path.join(LOG, f'itrfeat_rffa_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    r = float(r2_of(z['pred']))
    sse_a = ((z['pred'] - y[:, None]).mean(1) - mt) ** 2
    zb = np.load(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}.npz'))
    sse_b = ((zb['pred'] - y[:, None]).mean(1) - mt) ** 2
    rng = np.random.default_rng(20261202 + 300 + k)
    boots = []
    for _ in range(5000):
        pick = rng.integers(0, len(ub), len(ub))
        sel = np.concatenate([idx_by_b[i] for i in pick])
        mtr = mt[sel]
        da = 1 - sse_a[sel].sum() / ((mtr - mtr.mean()) ** 2).sum()
        db = 1 - sse_b[sel].sum() / ((mtr - mtr.mean()) ** 2).sum()
        boots.append(da - db)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows[f's{k}'] = dict(test=round(r, 4), gza2=round(GZA2[k], 4), delta=round(r - GZA2[k], 4),
                         delta_ridge=round(r - RIDGE, 4), delta_ci95=[round(float(lo), 4), round(float(hi), 4)],
                         r2_match=bool(abs(j['mean_dy30_R2'] - r) < 1e-3), audit=aud)
    print(f'rffa s{k}: test={r:.4f} Δgza2={r-GZA2[k]:+.4f} CI=[{lo:.4f},{hi:.4f}] audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
deltas = [rows[f's{k}']['delta'] for k in (0, 1, 2)]
rows['均值'] = round(float(np.mean(vals)), 4)
rows['种子std'] = round(float(np.std(vals, ddof=1)), 4)
rows['Δgza2均值'] = round(float(np.mean(deltas)), 4)
rows['正种子数'] = sum(1 for d in deltas if d > 0)
rows['门判定'] = 'PASS' if (rows['Δgza2均值'] >= 0.005 and rows['正种子数'] >= 2) else 'FAIL'
out['rffa'] = rows
with io.open(os.path.join(ROOT, 'results_baseline', 'rffa_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f'MEAN {rows["均值"]:.4f} Δgza2={rows["Δgza2均值"]:+.4f} 正种子{rows["正种子数"]}/3 门={rows["门判定"]}', flush=True)
print('DONE', flush=True)
