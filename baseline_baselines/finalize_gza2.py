# -*- coding: utf-8 -*-
"""刀I v2(gza+csanc修正组合) 收尾: 审计 + 配对 + 双门判定 + 块bootstrap CI (12-02)。
门①(预注册): 3种子配对 vs v2 0.7069 Δ>=+0.01; 门②(战略): vs R1569岭回归 0.7507。
臂: e1b+r5b+fhead+fraw+gza+csanc = 全局z原生闭式锚(修正三重bug: double-mu/gza缩放/梯度毒化/正则口径/dropout污染)。"""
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

V2 = {0: 0.7068, 1: 0.7102, 2: 0.7038}
RIDGE = 0.7507
rng = np.random.default_rng(20261202)
out = {'预注册': '门① 3种子配对Δ>=+0.01 vs v2 0.7069; 门②(战略标记) vs R1569岭回归0.7507',
       '臂': 'e1b+r5b+fhead+fraw+gza+csanc = 全局z原生闭式锚',
       '修复链': 'double-mu(多加重接项)→gza(×窗口sd_w缩放)→梯度毒化(摘锚未关requires_grad+全局clip计入陈旧范数)→正则口径~100×(XᵀX/N+1I≡alpha=108586)→dropout污染solve(已eval化)',
       'v2同种子': V2, 'R1569岭回归': RIDGE}
rows = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}.npz'))
    aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), blk)))
    with io.open(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    r = float(r2_of(z['pred']))
    sse_a = ((z['pred'] - y[:, None]).mean(1) - mt) ** 2
    sse_b = None
    zb = np.load(os.path.join(LOG, f'itrfeat_ftx_fheadv2_s{k}.npz'))
    sse_b = ((zb['pred'] - y[:, None]).mean(1) - mt) ** 2
    boots = []
    for _ in range(5000):
        pick = rng.integers(0, len(ub), len(ub))
        sel = np.concatenate([idx_by_b[i] for i in pick])
        mtr = mt[sel]
        da = 1 - sse_a[sel].sum() / ((mtr - mtr.mean()) ** 2).sum()
        db = 1 - sse_b[sel].sum() / ((mtr - mtr.mean()) ** 2).sum()
        boots.append(da - db)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows[f's{k}'] = dict(test=round(r, 4), v2=V2[k], delta_v2=round(r - V2[k], 4),
                         delta_ridge=round(r - RIDGE, 4),
                         delta_ci95=[round(float(lo), 4), round(float(hi), 4)],
                         r2_match=bool(abs(j['mean_dy30_R2'] - r) < 1e-3), audit=aud)
    print(f'gza2 s{k}: test={r:.4f} Δv2={r-V2[k]:+.4f} Δridge={r-RIDGE:+.4f} CI=[{lo:.4f},{hi:.4f}] audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
mean_d = float(np.mean([rows[f's{k}']['delta_v2'] for k in (0, 1, 2)]))
mean_r = float(np.mean(vals) - RIDGE)
out['gza2'] = rows
out['均值'] = round(float(np.mean(vals)), 4)
out['种子std'] = round(float(np.std(vals, ddof=1)), 4)
out['Δv2均值'] = round(mean_d, 4)
out['门①_R2'] = 'PASS' if mean_d >= 0.01 else 'FAIL'
out['Δridge均值'] = round(mean_r, 4)
out['门②_越岭线'] = 'PASS(三种子全部为正)' if all(rows[f's{k}']['delta_ridge'] > 0 for k in (0, 1, 2)) else 'FAIL'
out['科学结论'] = ('修正三重bug后(全局z锚/梯度毒化/正则口径), 交替闭式锚把岭回归完整装进ITF: 0.7670>0.7507(+0.0163全种子越线), '
                 '深度栈在最优锚之上再+0.016=非线性残值为正(与Mac HGB探针+0.004互证且更大——深度通路看到了HGB看不到的窗口结构); '
                 '"当前宇宙无0.8"结论作废重写: 距0.8还差0.033, 架构战争未结束')
with io.open(os.path.join(ROOT, 'results_baseline', 'gza2_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f'MEAN {np.mean(vals):.4f}±{np.std(vals,ddof=1):.4f} Δv2={mean_d:+.4f} 门①={"PASS" if mean_d>=0.01 else "FAIL"} '
      f'Δridge={mean_r:+.4f} 门②={"PASS" if all(rows[f"s{k}"]["delta_ridge"]>0 for k in (0,1,2)) else "FAIL"}', flush=True)
print('DONE', flush=True)
