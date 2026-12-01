# 目标清单#1: 每家族三种子等权集成 + vs E1b教师(0.7385)/vs LoRA-TF(0.7161) 配对显著性 (iid+块bootstrap双报)
# 用法: 在全部弹药就绪后跑 (f2a/f2b 由 queue21 落盘, f1d 由 f1dvalpred_chain 重生成)
import json, time
import numpy as np
t0 = time.time()
OUT = '/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
AUD = '/tmp/v106_audit2'
D_ = np.load('/tmp/v106_run3_data.npz', allow_pickle=True)
pv = D_[D_['cols'][0]].astype(np.float64)
HOR = 30
TF = np.load(f'{OUT}/timesfm3_run2_all.npz', allow_pickle=True)
atst = TF['anchors'].astype(int); blkA = TF['block'].astype(int)
y_t = pv[atst]
ia = atst[:, None] + np.arange(1, HOR + 1)[None, :]
mt_t = (pv[ia] - y_t[:, None]).mean(1)
def r2(m): return 1 - ((m - mt_t) ** 2).sum() / ((mt_t - mt_t.mean()) ** 2).sum()
rng = np.random.default_rng(0)
def ci_iid(a, b, nb=10000):
    n = len(a); d = a - b
    idx = rng.integers(0, n, size=(nb, n))
    m = d[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 5), round(float(np.percentile(m, 97.5)), 5)]
blocks = np.unique(blkA); bw = np.array([(blkA == b).sum() for b in blocks], float)
bd = {}
for b, w in zip(blocks, bw): bd[b] = w
def ci_blk(a, b_, nb=10000):
    d = a - b_
    bmean = np.array([d[blkA == b].mean() for b in blocks])
    n = len(blocks)
    picks = rng.integers(0, n, size=(nb, n))
    out = (bmean[picks] * bw[picks]).sum(1) / bw[picks].sum(1)
    return [round(float(np.percentile(out, 2.5)), 5), round(float(np.percentile(out, 97.5)), 5)]
# 基线
mpE1 = np.load(f'{AUD}/e1b_pred_test.npy')
lt = np.load(f'{OUT}/timesfm3_lora_full.npz', allow_pickle=True)
ltA = lt['anchors'].astype(int); o = np.argsort(ltA)
mpL = (lt['pred'].astype(np.float64)[o] - y_t[:, None]).mean(1)
pos = atst.searchsorted(ltA[o]); assert (atst[pos] == ltA[o]).all()
mpL = mpL[pos]
eE1 = (mpE1 - mt_t) ** 2; eL = (mpL - mt_t) ** 2
print(f'基线: E1b={r2(mpE1):.4f} LoRA-TF={r2(mpL):.4f}', flush=True)
res = {'baselines': {'E1b': float(r2(mpE1)), 'LoRA-TF': float(r2(mpL))}, 'families': {}}
import os
for fam in ('f1d', 'f2a', 'f2b', 'f1e'):
    tags = [t for t in [fam] + [f'{fam}_s{k}' for k in range(1, 3)] if os.path.exists(f'{OUT}/loop_{t}.npz')]
    if len(tags) < 1:
        print(f'{fam}: 弹药未齐, 跳过', flush=True); continue
    ps = []
    for t in tags:
        z = np.load(f'{OUT}/loop_{t}.npz', allow_pickle=True)
        assert np.array_equal(z['anchors'].astype(int), atst), f'{t} test锚序不符'
        ps.append(z['pred'].astype(np.float64))
    mps = (np.mean(ps, 0) - y_t[:, None]).mean(1)
    seeds_r2 = [round(float(r2((p - y_t[:, None]).mean(1))), 4) for p in ps]
    ens_r2 = float(r2(mps))
    e0 = (mps - mt_t) ** 2
    out = {'seeds': seeds_r2, 'ens': round(ens_r2, 4),
           'ens_rmse': round(float(np.sqrt(((mps - mt_t) ** 2).mean())), 4),
           'vs_E1b': {'delta': round(ens_r2 - float(r2(mpE1)), 4), 'iidCI': ci_iid(e0, eE1), 'blkCI': ci_blk(e0, eE1)},
           'vs_LoRA': {'delta': round(ens_r2 - float(r2(mpL)), 4), 'iidCI': ci_iid(e0, eL), 'blkCI': ci_blk(e0, eL)}}
    res['families'][fam] = out
    print(f'{fam}({len(tags)}种子): seeds={seeds_r2} ens={ens_r2:.4f} | vs_E1b Δ={out["vs_E1b"]["delta"]:+.4f} iid{out["vs_E1b"]["iidCI"]} blk{out["vs_E1b"]["blkCI"]} | vs_LoRA Δ={out["vs_LoRA"]["delta"]:+.4f} iid{out["vs_LoRA"]["iidCI"]} blk{out["vs_LoRA"]["blkCI"]}', flush=True)
json.dump(res, open(f'{AUD}/fam_ens_sig_结果.json', 'w'), ensure_ascii=False, indent=1)
print('DONE', time.time() - t0, flush=True)
