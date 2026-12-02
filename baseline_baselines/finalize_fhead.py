# -*- coding: utf-8 -*-
"""fhead v2 臂收尾 (12-02): 审计 + 配对分析 + 预注册判定。
审计: pred/anchors/block 对官方锚 bitwise; R² 从 pred 复算 vs json。
配对: vs e1br5b 基线同种子, 逐锚 SSE 配对 + 6 test 块 bootstrap CI (B=5000)。
预注册(跑前写入脚本头): 3种子均值 Δ>=+0.01 vs 0.6840; 战略标记=vs R1569 0.7507。
附 v1(double-mu bug) 溯源与诊断证据。"""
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

def mp_of(pred):
    return (pred - y[:, None]).mean(1)

def r2(m):
    return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

rng = np.random.default_rng(20261202)
out = {'预注册': '3种子均值Δ>=+0.01 vs e1br5b 0.6840; 战略标记=vs R1569 0.7507',
       '基线e1br5b': [0.6905, 0.6772, 0.6844], '基线均值': 0.6840}
seeds = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_ftx_fheadv2_s{k}.npz'))
    zb = np.load(os.path.join(LOG, f'itrfeat_ftx_e1br5b_s{k}.npz'))
    aud = {}
    aud['anchors_bitwise'] = bool(np.array_equal(z['anchors'], atst))
    aud['block_bitwise'] = bool(np.array_equal(z['block'].astype(int), blk))
    aud['pred_shape_ok'] = bool(z['pred'].shape == (len(atst), HOR))
    with io.open(os.path.join(LOG, f'itrfeat_ftx_fheadv2_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    mp_a, mp_b = mp_of(z['pred']), mp_of(zb['pred'])
    ra, rb = r2(mp_a), r2(mp_b)
    aud['json_r2'] = round(j['mean_dy30_R2'], 6)
    aud['recomp_r2'] = round(float(ra), 6)
    aud['r2_match'] = bool(abs(j['mean_dy30_R2'] - ra) < 1e-3)
    # 6 块 bootstrap CI of ΔR²
    sse_a = ((mp_a - mt) ** 2); sse_b = ((mp_b - mt) ** 2)
    boots = []
    for _ in range(5000):
        pick = rng.integers(0, len(ub), len(ub))
        sel = np.concatenate([idx_by_b[i] for i in pick])
        mtr = mt[sel]
        da = 1 - sse_a[sel].sum() / ((mtr - mtr.mean()) ** 2).sum()
        db = 1 - sse_b[sel].sum() / ((mtr - mtr.mean()) ** 2).sum()
        boots.append(da - db)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    seeds[f's{k}'] = dict(test_r2=round(float(ra), 4), base_r2=round(float(rb), 4),
                          delta=round(float(ra - rb), 4), delta_ci95=[round(float(lo), 4), round(float(hi), 4)],
                          win_share=round(float((sse_a < sse_b).mean()), 4), audit=aud)
    print(f's{k}: v2={ra:.4f} base={rb:.4f} Δ={ra-rb:+.4f} CI=[{lo:.4f},{hi:.4f}] win={ (sse_a < sse_b).mean():.3f} '
          f'audit_a={aud["anchors_bitwise"]}/b={aud["block_bitwise"]}/r2={aud["r2_match"]}', flush=True)

deltas = [seeds[f's{k}']['delta'] for k in (0, 1, 2)]
r2s = [seeds[f's{k}']['test_r2'] for k in (0, 1, 2)]
mean_v2 = float(np.mean(r2s)); mean_d = float(np.mean(deltas))
verdict = bool(mean_d >= 0.01)
out['fheadv2_per_seed'] = seeds
out['fheadv2_均值'] = round(mean_v2, 4)
out['fheadv2_种子std'] = round(float(np.std(r2s, ddof=1)), 4)
out['配对Δ均值'] = round(mean_d, 4)
out['判定_预注册门Δ≥+0.01'] = 'PASS' if verdict else 'FAIL'
out['战略标记_vs_R1569岭回归'] = dict(ridge=0.7507, gap=round(0.7507 - mean_v2, 4), note='修复前差距0.067→现0.043')
out['v1_bug溯源'] = dict(
    bug='fhead分支无条件加mu_[:,0:1](残差泄漏重接项), 零init只保证of=0不保证加法为零→起点=基线+液位偏置(≈2×mu_w)',
    v1_test=[0.3062, 0.3489, 0.3694], v1_best_val=[-0.7121, -0.5018, -0.5542],
    v1死因='前~20epoch还double-mu的债, val负平台, PAT=6三种子全被早停处决',
    诊断证据='基线diag ep1 val=+0.6373/train_mse=0.0045 vs bug版ep1 val=-3.6022/train_mse=0.1041(23倍), 同种子同引擎',
    修复='删+mu_[:,0:1] (commit d1394f7); v2 ep1 val=0.6492/0.6294/0.6576 全部即入正区间')
with io.open(os.path.join(ROOT, 'results_baseline', 'fthead_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f"MEAN v2={mean_v2:.4f}±{np.std(r2s,ddof=1):.4f} Δ={mean_d:+.4f} → {'PASS' if verdict else 'FAIL'}", flush=True)
print('DONE', flush=True)
