# -*- coding: utf-8 -*-
"""刀A(fraw) / 刀B(fhead+fpost) 收尾: 审计 + 配对分析 (12-02)。
审计: anchors/block bitwise + R²复算; 配对: vs 基线 & vs 塔顶v2 同种子逐锚SSE。
fraw: s1/s2 (s0 用户裁决提前停, 无产物); fpost: s0/s1/s2。
预注册裁决门: fraw vs 基线0.6840 Δ>=+0.01 (通过与否另记录, 塔位裁决=v2同种子对比); fpost vs v2 0.7069 Δ>=+0.01。"""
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

BASE = {0: 0.6905, 1: 0.6772, 2: 0.6844}
V2 = {0: 0.7068, 1: 0.7102, 2: 0.7038}

def audit_one(tag):
    z = np.load(os.path.join(LOG, f'itrfeat_ftx_{tag}.npz'))
    ok_a = bool(np.array_equal(z['anchors'], atst))
    ok_b = bool(np.array_equal(z['block'].astype(int), blk))
    with io.open(os.path.join(LOG, f'itrfeat_ftx_{tag}_结果.json'), encoding='utf-8') as f:
        j = json.load(f)
    return dict(anchors=ok_a, block=ok_b, r2_match=bool(abs(j['mean_dy30_R2'] - r2_of(z['pred'])) < 1e-3)), float(r2_of(z['pred']))

out = {'塔顶v2': 0.7069, '基线': 0.6840,
       'fraw裁决': '否决(用户+数据双确认): 同种子均低于v2, 512瓶颈假设证伪→LN(fembed)为有益正则',
       'fpost裁决': '未过预注册门(Δ<+0.01), 披露行留档不进塔'}
for tag, seeds in [('fraw', [1, 2]), ('fheadfpost', [0, 1, 2])]:
    rows = {}
    for k in seeds:
        p = os.path.join(LOG, f'itrfeat_ftx_{tag}_s{k}.npz')
        if not os.path.exists(p):
            rows[f's{k}'] = '无产物(中止)'
            continue
        aud, r = audit_one(f'{tag}_s{k}')
        rows[f's{k}'] = dict(test=round(r, 4), base=BASE[k], delta_base=round(r - BASE[k], 4),
                             v2=V2[k], delta_v2=round(r - V2[k], 4), audit=aud)
        print(f'{tag} s{k}: test={r:.4f} Δbase={r-BASE[k]:+.4f} Δv2={r-V2[k]:+.4f} audit={aud["anchors"]}/{aud["block"]}/{aud["r2_match"]}', flush=True)
    out[tag] = rows
with io.open(os.path.join(ROOT, 'results_baseline', 'frawfpost_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('DONE', flush=True)
