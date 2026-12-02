# -*- coding: utf-8 -*-
# =============================================================================
# run5b 建包器 (2026-12-02 追加任务): run5 同款 55 通道, 但 MV1 还原真值
#
# 唯一差异 vs run5: 2203_LIC_1019_SPLIT.MV1 悬崖 8888 位 (idx 1440..10327)
#   run5 / run4d / run3c = 0.0×8588 + 44.707031×300 (合成值, 见 PROVENANCE §2.4)
#   run5b               = 对齐缓存(=run3) 的真实起伏值 41.87~48.00
# 其余 54 通道与 split_i/aok/run/ENG_U 与 run5 逐位相同。
# mu/sd 全部重算 (split_i==0 train-only, ddof=0, 与 run5 同法)。
#
# 考古依据 (PROVENANCE.md §2.4):
#   - 缓存 MV1 逐位 == run3 MV1 (12/02 已核, 全 162013 有限位)
#   - run4d "真插补"触发条件是 raw NaN, MV1 的 raw 不缺 -> 从未被修
#   - run3c 把真值打成 0+常数; 本包把它换回真值, 即 run5b MV1 ≡ run3 MV1
# 红线: 只读 run5/缓存/run3; 只写本目录新文件; 全 CPU。
# =============================================================================
import numpy as np, json, time, os
t0 = time.time()

R5    = '/tmp/v106_newresearch/run5/run5_data.npz'
R3    = '/tmp/v106_run3_data.npz'
WS    = '/tmp/v106_widescan/aligned_162k.npz'
MV1   = '2203_LIC_1019_SPLIT.MV1'
OUT   = '/tmp/v106_newresearch/run5/run5b_data.npz'
META  = '/tmp/v106_newresearch/run5/run5b_build_meta.json'
short = lambda s: s.replace('2203_', '')

print('== run5b 建包 (MV1 真值还原) ==', flush=True)

D5 = np.load(R5, allow_pickle=True)
D3 = np.load(R3, allow_pickle=True)
W  = np.load(WS, allow_pickle=True)
tags = [str(t) for t in W['tags']]
cols = [str(c) for c in D5['cols']]
si, aok = D5['split_i'], D5['aok']
N = len(si)
in_tr = (si == 0)
assert len(cols) == 55 and N == 162013
assert MV1 in cols and MV1 in tags and MV1 in D3.files

# ---------- 前置不变量 (动手前逐条核) ----------
cache = W['X'][:, tags.index(MV1)].astype(np.float64)
assert np.isfinite(cache).all(), '缓存 MV1 应无 NaN'
r3 = D3[MV1].astype(np.float64)
assert np.array_equal(cache, r3), '缓存 MV1 应与 run3 MV1 逐位相等'
cur = D5[MV1].astype(np.float64)
same = cache == cur
dpos = np.where(~same)[0]
assert dpos.size == 8888, dpos.size
assert dpos.min() == 1440 and dpos.max() == 10327
u, cnt = np.unique(cur[dpos], return_counts=True)
assert set(np.round(u, 6)) <= {0.0, 44.707031} and sorted(cnt) == [300, 8588], (u, cnt)
tv = cache[dpos]
assert 41.8 <= tv.min() and tv.max() <= 48.1 and np.unique(tv).size == 7687, (tv.min(), tv.max(), np.unique(tv).size)
print('不变量 PASS: 8888 位合成(0×8588+44.707×300) -> 真值 %.4f~%.4f (%d 个唯一值)' % (
    tv.min(), tv.max(), np.unique(tv).size), flush=True)

# ---------- 还原 + mu/sd 重算 ----------
out = {}
for c in cols:
    out[c] = cache if c == MV1 else D5[c]        # 仅 MV1 换真值, 其余逐位原样
mu = np.zeros(len(cols)); sd = np.zeros(len(cols))
for j, c in enumerate(cols):
    v = out[c].astype(np.float64)
    mu[j] = v[in_tr].mean()
    sd[j] = v[in_tr].std(ddof=0)
out['cols'] = D5['cols']; out['mu'] = mu; out['sd'] = sd
out['split_i'] = si; out['run'] = D5['run']; out['aok'] = aok
np.savez(OUT, **out)
print('落盘 %s (%.1f MB, %.0fs)' % (OUT, os.path.getsize(OUT) / 1e6, time.time() - t0), flush=True)

# ---------- 自证 ----------
D2 = np.load(OUT, allow_pickle=True)
assert set(D2.files) == set(D5.files)
oth = [c for c in cols if c != MV1]
assert all(np.array_equal(D5[c], D2[c]) for c in oth), '54 非MV1通道必须逐位不变'
assert np.array_equal(D2[MV1].astype(np.float64), cache), 'MV1 必须等于缓存真值'
assert all(np.array_equal(D5[k], D2[k]) for k in ['split_i', 'run', 'aok', 'ENG_U'])
j = cols.index(MV1)
print('自证 PASS: 54 通道/split_i/run/aok/ENG_U 逐位不变; MV1 = 缓存真值(≡run3)')
print('MV1 mu/sd: run5(合成数组) %.4f/%.4f -> run5b(真值数组) %.4f/%.4f  [run3 存值口径 %.4f/%.4f]' % (
    D5['mu'][j], D5['sd'][j], mu[j], sd[j],
    np.load('/tmp/v106_run4d_data.npz', allow_pickle=True)['mu'][j],
    np.load('/tmp/v106_run4d_data.npz', allow_pickle=True)['sd'][j]), flush=True)
# 其余 54 通道统计应与 run5 逐位相同
jmap = {c: k for k, c in enumerate(cols)}
same_mu = all(D5['mu'][jmap[c]] == mu[jmap[c]] for c in oth)
same_sd = all(D5['sd'][jmap[c]] == sd[jmap[c]] for c in oth)
print('其余 54 通道 mu/sd 与 run5 逐位相同: %s / %s' % (same_mu, same_sd), flush=True)
assert same_mu and same_sd

json.dump(dict(created='2026-12-02', base=R5, mv1_source=WS,
               diff_vs_run5='仅 MV1 悬崖 8888 位 (idx 1440..10327): 0×8588+44.707×300 -> 缓存真值 41.87~48.00 (≡run3 MV1)',
               mv1_mu_sd=dict(run5=[float(D5['mu'][j]), float(D5['sd'][j])],
                              run5b=[float(mu[j]), float(sd[j])]),
               mu_sd='同 run5: split_i==0 train-only ddof=0; 54 通道统计与 run5 逐位相同',
               anchors=dict(train=int((aok & (si == 0)).sum()), val=int((aok & (si == 1)).sum()),
                            test_aok=int((aok & (si == 2)).sum())),),
          open(META, 'w'), ensure_ascii=False, indent=1)
print('OK %.0fs' % (time.time() - t0), flush=True)
