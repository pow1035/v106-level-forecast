# -*- coding: utf-8 -*-
"""mstok(时序表征刀) 收尾: 审计 + 逐种子配对块bootstrap vs gza2 + 双门判定 (12-02晚)。
臂: e1b+r5b+fhead+fraw+gza+csanc+mstok = 变量token加多尺度深度卷积bank(k∈{3,7,15,31}×G8→GELU→时间池化→零init线性)。
门(预注册): 均值Δ>=+0.005 且 ≥2/3种子为正 vs gza2 0.7670 → PASS; 对照=R1569岭回归0.7507。
依据链: noattn归因刀(混合≈0, 深度+0.016全在token内FFN→瓶颈=每通道单把Linear(120→512)静态投影) + ICML2025 CloserLook(tokenization>attention)。"""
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

GZA2 = {k: float(r2_of(np.load(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}.npz'))['pred'])) for k in (0, 1, 2)}  # 12-02教训: 硬编码种子映射曾错位(s0=0.7702非0.7647), 一律从npz现算
GZA2_MEAN = round(float(np.mean(list(GZA2.values()))), 4)
RIDGE = 0.7507
out = {'基座': f'gza2 {GZA2_MEAN}', 'R1569岭回归': RIDGE,
       '门': '均值Δ>=+0.005 且 ≥2/3种子为正 vs gza2',
       '依据': 'noattn归因(混合≈0→token内FFN是价值所在→升级时序表征) + ICML2025 tokenization>attention'}
rows = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_mstok_s{k}.npz'))
    aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), blk)))
    with io.open(os.path.join(LOG, f'itrfeat_mstok_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    r = float(r2_of(z['pred']))
    sse_a = ((z['pred'] - y[:, None]).mean(1) - mt) ** 2
    zb = np.load(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}.npz'))
    sse_b = ((zb['pred'] - y[:, None]).mean(1) - mt) ** 2
    rng = np.random.default_rng(20261202 + 100 + k)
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
    print(f'mstok s{k}: test={r:.4f} Δgza2={r-GZA2[k]:+.4f} CI=[{lo:.4f},{hi:.4f}] audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
deltas = [rows[f's{k}']['delta'] for k in (0, 1, 2)]
mean_d = float(np.mean(deltas))
pos = sum(1 for d in deltas if d > 0)
out['mstok'] = rows
out['均值'] = round(float(np.mean(vals)), 4)
out['种子std'] = round(float(np.std(vals, ddof=1)), 4)
out['Δgza2均值'] = round(mean_d, 4)
out['正种子数'] = pos
out['门判定'] = 'PASS' if (mean_d >= 0.005 and pos >= 2) else 'FAIL'
with io.open(os.path.join(ROOT, 'results_baseline', 'mstok_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f'MEAN {np.mean(vals):.4f}±{np.std(vals,ddof=1):.4f} Δgza2={mean_d:+.4f} 正种子{pos}/3 门={"PASS" if (mean_d>=0.005 and pos>=2) else "FAIL"}', flush=True)
print('DONE', flush=True)
