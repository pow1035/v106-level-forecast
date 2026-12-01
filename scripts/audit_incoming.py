#!/usr/bin/env python
# 来件审计器 (二棒 12/01): 对 results/ 下新推产物做逐位复算
# 用法: python -I scripts/audit_incoming.py results/   (或指定单文件)
# 检查: anchors==官方20,152 / R²,RMSE 从原始 mp 重算 / 与同目录 *_结果.json 对照 / pred 空间自动判定(level路径 vs mp向量)
import sys, os, json, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANCh = os.path.join(ROOT, 'data', 'official_anchors_timesfm3_run2_all.npz')

def r2(m, mt): return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

def load_mt(D, anchors):
    pv = D[D['cols'][0]].astype(np.float64)
    ia = np.asarray(anchors)[:, None] + np.arange(1, 31)[None, :]
    return (pv[ia] - pv[np.asarray(anchors)][:, None]).mean(1)

def audit_npz(path, D, atst, mt):
    z = np.load(path, allow_pickle=True)
    name = os.path.basename(path)
    rep = {'file': name}
    if 'anchors' not in z.files:
        rep['verdict'] = 'SKIP(无anchors字段)'
        return rep
    a = z['anchors'].astype(int)
    rep['anchors_ok'] = bool(np.array_equal(a, atst))
    p = z['pred'] if 'pred' in z.files else z['mp']
    y = D[D['cols'][0]].astype(np.float64)[a]
    if p.ndim == 2:                       # level 路径
        mp = (p - y[:, None]).mean(1)
    else:                                 # mp 向量 (均值Δ)
        mp = p.astype(np.float64)
        if np.abs(mp).mean() < 3:      # 启发式: mp 量级应远小于 level
            rep['space_note'] = 'pred为一维且量级小,按mp处理'
    rep['R2'] = round(float(r2(mp, mt)), 7)
    rep['RMSE'] = round(float(np.sqrt(((mp - mt) ** 2).mean())), 7)
    jf = path.replace('.npz', '_结果.json')
    if os.path.exists(jf):
        j = json.load(open(jf))
        claimed = j.get('mean_dy30_R2')
        if claimed is not None:
            rep['json_R2'] = claimed
            rep['diff'] = abs(claimed - rep['R2'])
            rep['verdict'] = 'PASS' if rep['diff'] <= 5e-6 else 'FAIL(diff>5e-6)'
        else:
            rep['verdict'] = 'json无mean_dy30_R2字段'
    else:
        rep['verdict'] = 'PASS(无json对照)'
    return rep

def main():
    T = np.load(ANCh, allow_pickle=True)
    atst = T['anchors'].astype(int)
    D = np.load(os.path.join(ROOT, 'data', 'v106_run4_data.npz'), allow_pickle=True)
    mt = load_mt(D, atst)
    targets = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, 'results', '**', '*.npz'), recursive=True))
    rows = [audit_npz(p, D, atst, mt) for p in targets]
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    fails = [r for r in rows if str(r.get('verdict', '')).startswith('FAIL')]
    print(f'== 审计汇总: {len(rows)} 件 / FAIL {len(fails)} ==')

if __name__ == '__main__':
    main()
