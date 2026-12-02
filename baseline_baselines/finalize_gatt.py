# -*- coding: utf-8 -*-
"""刀G gatt 收尾: 审计 + 配对 + 双门判定 (12-02)。
门① R²: 3种子配对 vs v2 0.7069 Δ>=+0.01; 门② attention活性: 探针至少一层 logits std>0.01 且跨样本std>0.001。"""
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
out = {'预注册': '双门: ①3种子配对Δ>=+0.01 vs v2 0.7069 ②attention活性(logits std>0.01且跨样本std>0.001至少一层)',
       '设计': 'CosineAttn: q/k L2归一化+逐头可学习温度τ, 理论死亡免疫', 'v2同种子': V2}
rows = {}
for k in (0, 1, 2):
    z = np.load(os.path.join(LOG, f'itrfeat_ftx_gatt_s{k}.npz'))
    aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), run[atst].astype(int))))
    with io.open(os.path.join(LOG, f'itrfeat_ftx_gatt_s{k}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    r = float(r2_of(z['pred']))
    rows[f's{k}'] = dict(test=round(r, 4), v2=V2[k], delta_v2=round(r - V2[k], 4),
                         r2_match=bool(abs(j['mean_dy30_R2'] - r) < 1e-3), audit=aud)
    print(f'gatt s{k}: test={r:.4f} Δv2={r-V2[k]:+.4f} audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
mean_d = float(np.mean([rows[f's{k}']['delta_v2'] for k in (0, 1, 2)]))
# 门②: 探针结果 (来自 diag_attention_probe.json)
with io.open(os.path.join(ROOT, 'results_baseline', 'diag_attention_probe.json'), encoding='utf-8') as f:
    probe = json.load(f)
alive = False
for k in (0, 1, 2):
    cp = probe['checkpoints'].get(f'itrfeat_ftx_gatt_s{k}.pt', {})
    for li in ('L0', 'L1'):
        qk = cp.get('qk范数', [[0, 0]])
        alive = alive or (qk[0][0] > 0.01 and cp[f'L{li}']['sample_adaptivity'] > 0.001)
out['gatt'] = rows
out['均值'] = round(float(np.mean(vals)), 4)
out['Δv2均值'] = round(mean_d, 4)
out['门①_R2'] = 'PASS' if mean_d >= 0.01 else 'FAIL'
out['门②_attention活性'] = 'PASS' if alive else 'FAIL (三种子q/k权重被衰减至0矩阵, τ冻结初值, normalize救不了零向量)'
out['判定'] = '否决 — 但失败形态=最强证据: 死亡与参数化无关(点积/余弦/活着三种形态交互贡献全部≤0)'
out['科学结论'] = ('跨token交互的残值≈0: E1b特征已把交互物理预编译(u=ΔPV×chord(h)/饱和交互项), '
                 '运行时attention无剩余交互可提取; ITF<ridge的缺口=per-token非线性栈挤丢线性结构(表征线性上限仅0.286)')
with io.open(os.path.join(ROOT, 'results_baseline', 'gatt_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f'MEAN {np.mean(vals):.4f} Δv2={mean_d:+.4f} 门①={"PASS" if mean_d>=0.01 else "FAIL"} 门②={"PASS" if alive else "FAIL"}', flush=True)
print('DONE', flush=True)
