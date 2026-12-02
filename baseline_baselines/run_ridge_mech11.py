# -*- coding: utf-8 -*-
"""任务单 1202 追加: Ridge + 机理通道消融 (7→11 通道)。

与 run_it_mech11.py 同一份 build_data (唯一变量=通道 7→11, 派生列定义逐字同),
Ridge 管线逐字复刻 run_baseline.run_ridge (首批对照, on-disk 0.6907):
  11ch×120 flatten → train 统计标准化 → alpha 网格 val 选 → test 单发 (闭式解, 种子不变)。

交付: results_baseline/ridge_mech11_s{k}.npz (pred/anchors/block/val_pred/val_anchors)
     + json + ridge_mech11_配对分析.json (预注册 Δ≥+0.01, 块级 bootstrap B=10000)。
用法: python -I run_ridge_mech11.py [--analyze] [seeds...]   (默认 0 1 2)
"""
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common      # noqa: E402
import harness     # noqa: E402
from run_it_mech11 import build_data, BASE_CHANNELS, DERIVED, SEEDS_PRIMARY, PRE_REG_DELTA, r2_of  # noqa: E402

OUT = os.path.join(common.ROOT, 'results_baseline')
CTRL = os.path.join(HERE, 'results', 'ridge_tuned_s{k}.npz')   # 首批 vanilla ridge 0.6907 (现存名)
ALPHA_GRID = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)


def run_ridge11(data, dval, run, seed, tag):
    """逐字复刻 run_baseline.run_ridge, 仅模型名 7ch→11ch + 交付 val mp。"""
    from sklearn.linear_model import Ridge
    t0 = time.time()
    Xtr = data['Xtr'].reshape(len(data['Xtr']), -1).astype(np.float32)
    Xva = data['Xva'].reshape(len(data['Xva']), -1).astype(np.float32)
    Xte = data['Xte'].reshape(len(data['Xte']), -1).astype(np.float32)
    zmu = Xtr.mean(0)
    zsd = Xtr.std(0) + 1e-6
    Xtr = (Xtr - zmu) / zsd
    Xva = (Xva - zmu) / zsd
    Xte = (Xte - zmu) / zsd
    mt_tr, mt_va = data['mttr'], data['mtva']
    print(f'[ridge11] 数据就绪 ({time.time()-t0:.0f}s)', flush=True)
    best = (-9e9, None, None)
    for a in ALPHA_GRID:
        ta = time.time()
        r = Ridge(alpha=a).fit(Xtr, mt_tr)
        v = harness.r2(r.predict(Xva), mt_va)
        print(f'[ridge11] alpha={a:<6g} val={v:.4f} ({time.time()-ta:.0f}s)', flush=True)
        if v > best[0]:
            best = (v, a, r)
    v, a, r = best
    mpt = r.predict(Xte)
    mpva = r.predict(Xva)
    res = dict(
        model=f'Ridge(sklearn, alpha={a}, 11ch×120 flatten)', seed=int(seed), n=len(data['atst']),
        mean_dy30_R2=harness.r2(mpt, data['mtte']),
        dy30_RMSE=harness.rmse(mpt, data['mtte']),
        dy30_MAE=float(np.abs(mpt - data['mtte']).mean()),
        best_val_mean_dy30_R2=float(v), best_ep=-1, alpha=float(a),
        alpha_grid=list(ALPHA_GRID),
        note='Ridge 为确定性闭式解，同数据下种子输出完全相同 (std=0)',
        history=[],
        lr=None, lradj=None,
        loss='mse on mt (直接回归 30 分钟均值变化量, 闭式解)',
        norm='flatten 后 train 统计标准化 (zmu/zsd, +1e-6); 通道包内 mu/sd 同 7ch 管线; 派生列 train-split 分钟 z-score ddof=0',
        channels=BASE_CHANNELS + DERIVED,
        channels_new=DERIVED,
        provenance=('任务单1202 追加: Ridge 机理通道消融, 唯一变量=通道7→11; '
                    'Ridge 管线逐字复刻首批 run_ridge; 对照=results/ridge_s{k} (0.6907)'),
        train_seconds=round(time.time() - t0, 1),
    )
    return res, np.asarray(mpt, dtype=np.float64), np.asarray(mpva, dtype=np.float64), data['atst']


def main():
    argv = [x for x in sys.argv[1:] if x != '--analyze']
    analyze_only = '--analyze' in sys.argv
    seeds = [int(x) for x in argv] or [0, 1, 2]
    os.makedirs(OUT, exist_ok=True)
    mtte = None
    if analyze_only:
        raw, mu, sd, run, split, aok = common.load_raw()
        _, _, atst, _, _ = common.build_anchors(run, split, aok)
        mtte = common.make_targets(raw['2203_LIC_1019B.PV'], atst)[1]

    for k in seeds:
        tag = f'ridge_mech11_s{k}'
        jp = os.path.join(OUT, f'{tag}_结果.json')
        if analyze_only:
            assert os.path.exists(os.path.join(OUT, f'{tag}.npz')), f'{tag} 产物不存在'
            continue
        data, dval, meta, run = build_data()
        mtte = data['mtte']
        res, mpt, mpva, atst = run_ridge11(data, dval, run, k, tag)
        res['tag'] = tag
        res['seed'] = int(k)
        res['channels'] = BASE_CHANNELS + DERIVED
        res['look'], res['hor'] = common.LOOK, common.HOR
        mp32 = mpt.astype(np.float32)
        res['mean_dy30_R2_mp32'] = r2_of(mp32.astype(np.float64), data['mtte'])
        with io.open(jp, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        np.savez_compressed(os.path.join(OUT, f'{tag}.npz'),
                            pred=mp32,
                            anchors=atst.astype(np.int64),
                            block=run[atst].astype(np.int32),
                            val_pred=mpva.astype(np.float32),
                            val_anchors=data['aval'].astype(np.int64))
        print(f'[{tag}] R2={res["mean_dy30_R2"]:.4f} (mp32={res["mean_dy30_R2_mp32"]:.7f}) '
              f'RMSE={res["dy30_RMSE"]:.4f} val={res["best_val_mean_dy30_R2"]:.4f} '
              f'alpha={res["alpha"]} ({res["train_seconds"]}s)', flush=True)

    # ---------- 配对分析 (同 run_it_mech11 协议) ----------
    import glob as _glob, re as _re
    avail = sorted(int(_re.search(r'_s(\d+)\.npz$', f).group(1))
                   for f in _glob.glob(os.path.join(OUT, 'ridge_mech11_s*.npz')))
    assert avail, '无任何 ridge 产物'
    diffs, per_seed, boots = [], {}, []
    ctrl_fallback = []
    rng = np.random.default_rng(20261202)
    B = 10000
    for k in avail:
        zt = np.load(os.path.join(OUT, f'ridge_mech11_s{k}.npz'))
        cpath = CTRL.format(k=k)
        if not os.path.exists(cpath):
            # Ridge 闭式解确定性: 种子间输出逐位相同, 缺失种子对照回落 s0 (披露)
            cpath = CTRL.format(k=0)
            ctrl_fallback.append(k)
        zc = np.load(cpath)
        assert np.array_equal(zt['anchors'], zc['anchors']), f's{k} 对照锚不一致'
        pt = zt['pred'].astype(np.float64)
        pc = (zc['mp'] if 'mp' in zc.files else zc['pred']).astype(np.float64)
        blk = zt['block'].astype(np.int64)
        rt, rc = r2_of(pt, mtte), r2_of(pc, mtte)
        diffs.append(rt - rc)
        per_seed[k] = dict(r2_new=rt, r2_ctrl=rc, delta=rt - rc)
        ub, uinv = np.unique(blk, return_inverse=True)
        idx_by_b = [np.where(uinv == i)[0] for i in range(len(ub))]
        bk = []
        for _ in range(B):
            pick = rng.integers(0, len(ub), len(ub))
            sel = np.concatenate([idx_by_b[i] for i in pick])
            bk.append(r2_of(pt[sel], mtte[sel]) - r2_of(pc[sel], mtte[sel]))
        boots.append(np.array(bk))
    diffs = np.array(diffs)
    prim = [k for k in avail if k in SEEDS_PRIMARY]
    prim_idx = [avail.index(k) for k in prim]
    mean3 = float(np.mean(diffs[prim_idx]))
    verdict = '正结果 (>=+0.01)' if mean3 >= PRE_REG_DELTA else '不可分辨 (<+0.01)'
    boots_sel = [boots[i] for i in prim_idx]
    boot_all = np.mean(np.stack(boots_sel, 0), 1)
    lo, hi = np.percentile(boot_all, [2.5, 97.5])
    pa = dict(
        pre_registered='3 种子 (0,1,2) 均值 ΔR² >= +0.01 → 正结果; 否则不可分辨 (两种结果都交)',
        seeds=avail, seeds_primary=prim,
        per_seed=per_seed,
        delta_mean_primary=mean3,
        delta_std_primary=float(np.std(diffs[prim_idx])) if len(prim_idx) > 1 else None,
        new_mean_primary=float(np.mean([per_seed[k]['r2_new'] for k in prim])),
        ctrl_mean_ref=0.6907,
        bootstrap=dict(B=B, unit='test 块 (6 个, 重采样)', ci95=[float(lo), float(hi)],
                       seed_rng=20261202, note='Δ=R2_new−R2_ctrl, 同锚同序配对'),
        verdict=verdict,
        control='results/ridge_tuned_s{k}.npz (首批 7ch vanilla ridge, alpha=0.1, 0.6907, 种子不变)',
        anchors_check='逐位相等 assert 通过',
        control_fallback_seeds=ctrl_fallback,
        control_fallback_note=('Ridge 为确定性闭式解, 同数据所有种子输出逐位相同; '
                               '缺失种子的对照直接复用 s0 产物 (数学等价, 非近似)'),
    )
    with io.open(os.path.join(OUT, 'ridge_mech11_配对分析.json'), 'w', encoding='utf-8') as f:
        json.dump(pa, f, ensure_ascii=False, indent=1)
    import sys as _s
    _s.stdout.reconfigure(encoding='utf-8', errors='replace')
    print('=== ridge 配对分析 ===')
    print(json.dumps(pa, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
