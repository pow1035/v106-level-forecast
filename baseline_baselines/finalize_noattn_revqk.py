# -*- coding: utf-8 -*-
"""noattn(归因刀) + revqk(复活刀) 收尾: 审计 + 逐种子配对块bootstrap vs gza2 + 判定 (12-02晚)。
基座: gza2 = e1b+r5b+fhead+fraw+gza+csanc 0.7670 (正典塔顶)。
noattn = self_attn→恒等(zeros_like输出, FFN全保留) — 归因判据(非增益门):
  均值|Δ|<0.005 → 当前attention在干净锚基座贡献≈0 (深度+0.016全来自token内FFN);
  均值Δ≤-0.005 → 当前attention有真实贡献(复活头寸=|Δ|); 均值Δ≥+0.005 → attention有害( remarkable, 需专项归因)。
revqk = attention全参数wd=0 — 增益门: 均值Δ>=+0.005 vs gza2 → PASS; 附加=训后探针att活着(logits std>0.05且q范数>1)。
对照: R1569岭回归 0.7507。失败原委在案: 首发链TAG漏种子后缀(三产物互覆盖), 杀链重发; 被杀s0遗留产物train_min=38.1s溯源不明(诚实run≈275s), 已删不收编。"""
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
out = {'基座': f'gza2 {GZA2_MEAN} (e1b+r5b+fhead+fraw+gza+csanc)', 'R1569岭回归': RIDGE,
       'noattn判据': '归因(非增益): |Δ|mean<0.005→attention贡献≈0; Δ≤-0.005→有真实贡献; Δ≥+0.005→有害',
       'revqk门': 'Δmean>=+0.005 vs gza2 → 复活PASS + 探针活着(logits std>0.05, q范数>1)'}

def paired(tag):
    rows = {}
    for k in (0, 1, 2):
        z = np.load(os.path.join(LOG, f'itrfeat_{tag}_s{k}.npz'))
        aud = dict(anchors=bool(np.array_equal(z['anchors'], atst)), block=bool(np.array_equal(z['block'].astype(int), blk)))
        with io.open(os.path.join(LOG, f'itrfeat_{tag}_s{k}_结果.json'), encoding='utf-8') as f:
            j = json.load(f)
        r = float(r2_of(z['pred']))
        sse_a = ((z['pred'] - y[:, None]).mean(1) - mt) ** 2
        zb = np.load(os.path.join(LOG, f'itrfeat_ftx_gza2_s{k}.npz'))
        sse_b = ((zb['pred'] - y[:, None]).mean(1) - mt) ** 2
        rng = np.random.default_rng(20261202 + k)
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
                             train_s=j.get('train_min'), r2_match=bool(abs(j['mean_dy30_R2'] - r) < 1e-3), audit=aud)
        print(f'{tag} s{k}: test={r:.4f} Δgza2={r-GZA2[k]:+.4f} CI=[{lo:.4f},{hi:.4f}] train_s={j.get("train_min")} audit={aud["anchors"]}/{aud["block"]}/r2match={rows[f"s{k}"]["r2_match"]}', flush=True)
    vals = [rows[f's{k}']['test'] for k in (0, 1, 2)]
    rows['均值'] = round(float(np.mean(vals)), 4)
    rows['种子std'] = round(float(np.std(vals, ddof=1)), 4)
    rows['Δgza2均值'] = round(float(np.mean([rows[f's{k}']['delta'] for k in (0, 1, 2)])), 4)
    return rows

if os.path.exists(os.path.join(LOG, 'itrfeat_noattn_s2.npz')):
    out['noattn'] = paired('noattn')
else:
    print('noattn 产物未齐, 跳过', flush=True)
if os.path.exists(os.path.join(LOG, 'itrfeat_revqk_s2.npz')):
    out['revqk'] = paired('revqk')
else:
    print('revqk 产物未齐, 跳过', flush=True)

if 'noattn' in out:
    d = out['noattn']['Δgza2均值']
    out['noattn_裁决'] = ('attention贡献≈0 → 深度+0.016来自token内FFN; encoder创新=时序表征(每通道单线性映射是瓶颈)' if abs(d) < 0.005 else
                        ('attention有真实贡献, 复活头寸=%.4f → 创新方向=增强混合' % d if d <= -0.005 else
                         'attention在干净锚基座上有害(+%.4f) → 创新方向=结构化稀疏替换或零门控' % d))
if 'revqk' in out:
    d = out['revqk']['Δgza2均值']
    out['revqk_裁决'] = ('wd摘除不足以复活' if d < 0.005 else f'复活PASS Δ={d:+.4f} (待探针确认attention活着)')
with io.open(os.path.join(ROOT, 'results_baseline', 'noattn_revqk_配对分析.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k in ('noattn_裁决', 'revqk_裁决')}, ensure_ascii=False), flush=True)
print('DONE', flush=True)
