# -*- coding: utf-8 -*-
# =============================================================================
# run5b 自检 (verify_run5.py 同款 19 项, 按真值还原版适配)。全部 PASS 才算过闸。
# 用法: /Users/c/V106_venv/bin/python /tmp/v106_newresearch/run5/verify_run5b.py
# =============================================================================
import numpy as np, json, time
t0 = time.time()
# Windows 移植: 全部路径支持环境变量覆盖 (Mac 默认值不变)
DATA = os.environ.get('DATA_DIR', '/tmp/v106_newresearch/run5')
R5B  = os.environ.get('R5B',  f'{DATA}/run5b_data.npz')
R5   = os.environ.get('R5',   f'{DATA}/run5_data.npz')
R4D  = os.environ.get('R4D',  '/tmp/v106_run4d_data.npz')
R3   = os.environ.get('R3',   '/tmp/v106_run3_data.npz')
WS   = os.environ.get('WS',   '/tmp/v106_widescan/aligned_162k.npz')
ANCH = os.environ.get('ANCH', '/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1/timesfm3_run2_all.npz')
MV1  = '2203_LIC_1019_SPLIT.MV1'

results = []
def chk(name, ok, detail=''):
    results.append((bool(ok), name, detail))
    print('[%s] %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)
    return bool(ok)

D5b = np.load(R5B, allow_pickle=True)
D5  = np.load(R5, allow_pickle=True)
D4  = np.load(R4D, allow_pickle=True)
D3  = np.load(R3, allow_pickle=True)
cols = [str(c) for c in D5b['cols']]
cols5 = [str(c) for c in D5['cols']]
cols4 = [str(c) for c in D4['cols']]
newcols = [c for c in cols if c not in cols4]
si, aok = D5b['split_i'], D5b['aok']
N = len(si)

# ---- 1. 同构性 ----
expect = set(cols4) | {'ENG_U', 'aok', 'cols', 'mu', 'run', 'sd', 'split_i'} | set(newcols)
chk('npz 键集合与 run4d 同构+新增列', set(D5b.files) == expect,
    'keys=%d (run4d %d + 新列 %d)' % (len(D5b.files), len(D4.files), len(newcols)))

# ---- 2. 与 run5 差异恰为 MV1 8888 位真值, 其余逐位同 ----
oth = [c for c in cols if c != MV1]
bit_oth = all(np.array_equal(D5[c], D5b[c]) for c in oth)
chk('54 非 MV1 通道逐位 == run5', bit_oth)
chk('split_i/run/aok/ENG_U 逐位 == run5',
    all(np.array_equal(D5[k], D5b[k]) for k in ['split_i', 'run', 'aok', 'ENG_U']))
a = D5b[MV1].astype(np.float64); b = D5[MV1].astype(np.float64)
dpos = np.where(a != b)[0]
u, cnt = np.unique(b[dpos], return_counts=True)
chk('MV1 差异 = 恰 8888 位 (idx 1440..10327), run5 侧为合成值 0×8588+44.707×300',
    dpos.size == 8888 and dpos.min() == 1440 and dpos.max() == 10327
    and set(np.round(u, 6)) <= {0.0, 44.707031} and sorted(cnt) == [300, 8588],
    'diff=%d, idx %d..%d' % (dpos.size, dpos.min() if dpos.size else -1, dpos.max() if dpos.size else -1))
# 悬崖窗值域检查 (追加项)
W = np.load(WS, allow_pickle=True)
tags = [str(t) for t in W['tags']]
cache = W['X'][:, tags.index(MV1)].astype(np.float64)
tv = a[dpos]
chk('MV1 悬崖窗已还原为缓存真值 (值域 41.87~48.00, 7687 个唯一值, ≡run3 MV1 逐位)',
    np.array_equal(a, cache) and np.array_equal(a, D3[MV1].astype(np.float64))
    and 41.8 <= tv.min() and tv.max() <= 48.1 and np.unique(tv).size == 7687,
    '真值 %.4f~%.4f uniq=%d' % (tv.min(), tv.max(), np.unique(tv).size))
# 非悬崖位 MV1 与 run5 一致 (只动悬崖)
fin_same = np.array_equal(a[~np.isin(np.arange(N), dpos)], b[~np.isin(np.arange(N), dpos)])
chk('MV1 非悬崖 153125 位与 run5 逐位一致 (只动 8888)', fin_same)

# ---- 3. 锚点数 ----
cnt3 = [int((aok & (si == k)).sum()) for k in range(3)]
chk('train 锚 = 108586', cnt3[0] == 108586, str(cnt3[0]))
chk('val 锚   = 23793',  cnt3[1] == 23793,  str(cnt3[1]))
chk('npz test aok 锚 = 21200 (run4d 语义)', cnt3[2] == 21200, str(cnt3[2]))
T = np.load(ANCH, allow_pickle=True)
atst = T['anchors'].astype(int)
tst_anchors = np.where(aok & (si == 2) & (np.arange(N) >= 119))[0]
chk('官方 test 锚文件 = 20152', len(atst) == 20152, str(len(atst)))
chk('官方 20152 锚 ⊆ run5b test aok(≥119) 锚', np.isin(atst, tst_anchors).all())

# ---- 4. 对齐缓存 vs run5b: 真值还原后应 33/33 全逐位 ----
X = W['X']
ov = [c for c in cols if c in tags]
n_bit, nonbit = 0, []
for c in ov:
    ca = X[:, tags.index(c)].astype(np.float64)
    cb = D5b[c].astype(np.float64)
    m = np.isfinite(ca)
    if np.array_equal(ca[m], cb[m]):
        n_bit += 1
    else:
        nonbit.append(c)
chk('缓存重叠 %d 通道全部有限位逐位一致 (MV1 真值还原后无例外)' % len(ov),
    n_bit == len(ov) and not nonbit, 'bitwise %d/%d, 例外=%s' % (n_bit, len(ov), nonbit))
chk('PV = run4d PV 逐位 (缓存无 PV 列, s1 corr_pv=0.99967 为建包对齐证)',
    np.array_equal(D4['2203_LIC_1019B.PV'], D5b['2203_LIC_1019B.PV']))

# ---- 5. 无残留 NaN / 非有限值 ----
bad_nan = []
for c in cols:
    v = D5b[c].astype(np.float64)
    if not np.isfinite(v).all():
        bad_nan.append((c, int((~np.isfinite(v)).sum())))
chk('55 通道无残留 NaN/Inf', not bad_nan, str(bad_nan) if bad_nan else '全部 162013 位有限')

# ---- 6. 新增列: 非全零/非全常数/无同值拷贝 ----
meta5 = json.load(open('/tmp/v106_newresearch/run5/run5_build_meta.json'))
for c in newcols:
    v = D5b[c].astype(np.float64)
    nz = np.isfinite(v).all() and v.std() > 1e-12 and np.any(v != 0.0)
    chk('新增列 %s 非全零非全常数' % c, nz,
        'sd=%.4f mean=%.4f (train均值填充 %d 位, 同 run5)' % (v.std(), v.mean(), meta5['fill'][c]['n_nan']))
dup = []
for c in newcols:
    aa = D5b[c].astype(np.float64)
    for c2 in cols4:
        bb = D5b[c2].astype(np.float64)
        m = np.isfinite(aa) & np.isfinite(bb)
        if m.sum() > 0 and np.array_equal(aa[m], bb[m]):
            dup.append((c, c2))
chk('新增列与基底通道无同值拷贝', not dup, str(dup) if dup else 'LIC_1019A.SV≠LIC_1019A.PV 等全部核过')

# ---- 7. mu/sd: 全部重算可复现 + 与 run5 差异仅 MV1 ----
in_tr = (si == 0)
mu, sd = D5b['mu'], D5b['sd']
errs_mu, errs_sd = [], []
for j, c in enumerate(cols):
    v = D5b[c].astype(np.float64)
    errs_mu.append(abs(mu[j] - v[in_tr].mean()))
    errs_sd.append(abs(sd[j] - v[in_tr].std(ddof=0)))
chk('mu 全 55 通道 train-only 重算可复现 (max|Δ|=%.3e)' % max(errs_mu), max(errs_mu) < 1e-9)
chk('sd 全 55 通道 train-only 重算可复现 ddof=0 (max|Δ|=%.3e)' % max(errs_sd), max(errs_sd) < 1e-9)
jm = {c: k for k, c in enumerate(cols)}
oth_mu = all(D5['mu'][jm[c]] == mu[jm[c]] for c in oth)
oth_sd = all(D5['sd'][jm[c]] == sd[jm[c]] for c in oth)
chk('54 非 MV1 通道 mu/sd 与 run5 逐位相同', oth_mu and oth_sd)
j = jm[MV1]
r3_mu = cache[in_tr].mean(); r3_sd = cache[in_tr].std(ddof=0)
chk('MV1 统计 = 真值数组统计, 且与 run4d 存值口径吻合(其存值本就描述真值数组)',
    abs(mu[j] - r3_mu) < 1e-9 and abs(sd[j] - r3_sd) < 1e-9
    and abs(mu[j] - D4['mu'][cols4.index(MV1)]) < 1e-9 and abs(sd[j] - D4['sd'][cols4.index(MV1)]) < 1e-9,
    '真值 mu=%.4f sd=%.4f; run5 合成版 mu=%.4f sd=%.4f -> run5b %.4f/%.4f' % (
        r3_mu, r3_sd, D5['mu'][jm[MV1]], D5['sd'][jm[MV1]], mu[j], sd[j]))
STALE5 = {'2203_PIC_1004.PV', '2203_PIC_1025.PV', '2203_PIC_1028A.PV',
          '2203_PIC_1044.PV', '2203_TIC_1025.PV'}
unexpected, n_exact = [], 0
for c in cols4:
    k4 = cols4.index(c)
    v = D5b[c].astype(np.float64)
    rel = abs(sd[jm[c]] - D4['sd'][k4]) / max(abs(D4['sd'][k4]), 1e-12)
    if rel <= 1e-5:
        n_exact += 1
    elif c in STALE5:
        if not (0.02 < rel < 0.03):
            unexpected.append((c, rel))
    elif c == MV1:
        pass  # 已在上面单独验
    else:
        unexpected.append((c, rel))
chk('vs run4d 存值差异 = stale5(~2.5%) + MV1(已单验吻合), 无超纲',
    not unexpected and n_exact == 47, 'exact/ddof1=%d 超纲=%s' % (n_exact, unexpected))

# ---- 8. train/val/test 三段逐通道非 NaN 率 ----
seg = {'train': in_tr & aok, 'val': (si == 1) & aok, 'test': (si == 2) & aok}
mn = {}
for sname, m in seg.items():
    rates = [float(np.isfinite(D5b[c].astype(np.float64)[m]).mean()) for c in cols]
    mn[sname] = min(rates)
    print('  非NaN率 %s: min=%.6f (55通道)' % (sname, min(rates)), flush=True)
chk('train/val/test 三段每通道非NaN率全部 = 1.0', all(v == 1.0 for v in mn.values()), str(mn))

# ---- 9. 汇总 ----
nfail = sum(1 for ok, _, _ in results if not ok)
print('\n===== verify_run5b: %d/%d PASS, %d FAIL =====' % (len(results) - nfail, len(results), nfail), flush=True)
if nfail:
    for ok, name, det in results:
        if not ok:
            print('FAIL ->', name, det, flush=True)
print('耗时 %.0fs' % (time.time() - t0), flush=True)
raise SystemExit(1 if nfail else 0)
