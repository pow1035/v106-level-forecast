# 终局三方 val 选权融合 (目标清单#4): [E1b教师 + LoRA-TF + 旗舰家族集成]
# 协议: 权重只在三方共同 val 锚(=LoRA val2k 的 2000 锚子集)上选; test 20,152 锚只评一次;
#       双CI(iid+块bootstrap); 候选池策展披露; 已知陷阱(w=1.0纯教师)重检如实报
# 用法: FLAGSHIP 环境变量可指定旗舰家族(f1d|f2a|f2b|f1e); 默认=自动选 val 最高的家族集成
import json, time
import numpy as np
t0 = time.time()
OUT = '/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1'
AUD = '/tmp/v106_audit2'
D_ = np.load('/tmp/v106_run3_data.npz', allow_pickle=True)
pv = D_[D_['cols'][0]].astype(np.float64)
si = D_['split_i']; aok = D_['aok']; run = D_['run']; N = len(pv); HOR = 30
TF = np.load(f'{OUT}/timesfm3_run2_all.npz', allow_pickle=True)
atst = TF['anchors'].astype(int); blkA = TF['block'].astype(int)
sp = np.full(N, -1); sp[aok] = si[aok]
base0 = np.where(aok)[0]; base0 = base0[base0 >= 119]
aval = base0[sp[base0] == 1]; atrn = base0[sp[base0] == 0]
assert len(atst) == 20152 and len(aval) == 23793

def tgt(alist):
    ia = np.asarray(alist)[:, None] + np.arange(1, HOR + 1)[None, :]
    return (pv[ia] - pv[np.asarray(alist)][:, None]).mean(1)

def r2mp(m, mt): return 1 - ((m - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum()

mt_t = tgt(atst); y_t = pv[atst]
mt_A_full = tgt(aval); y_A_full = pv[aval]

# ---- 成员1: E1b 教师 ----
import os as _os
mpE1_v = np.load(_os.environ.get('E1B_VAL', f'{AUD.rstrip("audit2")}audit3/e1b_pred_val_mine.npy'))
mpE1_t = np.load(_os.environ.get('E1B_TEST', f'{AUD}/e1b_pred_test.npy'))
assert mpE1_v.shape[0] == 23793 and mpE1_t.shape[0] == 20152
r2E1_v = r2mp(mpE1_v, mt_A_full); r2E1_t = r2mp(mpE1_t, mt_t)
print(f'E1b教师: val={r2E1_v:.4f} test={r2E1_t:.4f} (期望~0.715/0.7385)', flush=True)
assert abs(r2E1_t - 0.7385) < 0.01, 'E1b test 对不上, 查锚顺序!'

# ---- 成员2: LoRA-TF ----
lv = np.load(f'{OUT}/timesfm3_lora_val2k.npz', allow_pickle=True)
lvA = lv['anchors'].astype(int)
assert np.isin(lvA, aval).all(), 'LoRA val 锚不在 val 集内!'
lv_y = pv[lvA]
mpLORA_v_full = (lv['pred'].astype(np.float64) - lv_y[:, None]).mean(1)
lt = np.load(f'{OUT}/timesfm3_lora_full.npz', allow_pickle=True)
ltA = lt['anchors'].astype(int)
assert np.array_equal(np.sort(ltA), np.sort(atst)), 'LoRA test 锚与 20152 不一致'
# 对齐到 atst 顺序
order = np.argsort(ltA); ltA_s = ltA[order]; lt_pred_s = lt['pred'].astype(np.float64)[order]
pos_in_atst = atst.searchsorted(ltA_s)
assert (atst[pos_in_atst] == ltA_s).all()
mpLORA_t = (lt_pred_s - y_t[:, None]).mean(1)
r2LORA_t = r2mp(mpLORA_t, mt_t)
print(f'LoRA-TF: test={r2LORA_t:.4f} (期望0.7161) | val锚={len(lvA)}', flush=True)
assert abs(r2LORA_t - 0.7161) < 0.005

# ---- 成员3候选: 旗舰家族集成 (val择优) ----
def fam_val(tags):
    mps = []
    for t in tags:
        z = np.load(f'{OUT}/loop_{t}_valpred.npz', allow_pickle=True)
        a = z['anchors'].astype(int)
        assert np.array_equal(a, aval), f'{t} valpred 锚序不符!'
        mp_ = z['mp'].astype(np.float64) if 'mp' in z.files else (z['pred'].astype(np.float64) - y_A_full[:, None]).mean(1)
        r2s = r2mp(mp_, mt_A_full)
        assert 0.3 < r2s < 0.76, f'{t} valpred sanity FAIL (R2={r2s:.4f}) — 废弹药!'
        mps.append(mp_)
    return np.mean(mps, 0), tags

def fam_test(tags):
    ps = []
    for t in tags:
        z = np.load(f'{OUT}/loop_{t}.npz', allow_pickle=True)
        assert np.array_equal(z['anchors'].astype(int), atst), f'{t} test 锚序不符!'
        ps.append(z['pred'].astype(np.float64))
    return (np.mean(ps, 0) - y_t[:, None]).mean(1), tags

cands = {}
import os
for fam in ('f1d', 'f2a', 'f2b', 'f1e'):
    nmax = 3
    tags = [fam] + [f'{fam}_s{k}' for k in range(1, nmax)]
    have = [t for t in tags if os.path.exists(f'{OUT}/loop_{t}.npz') and os.path.exists(f'{OUT}/loop_{t}_valpred.npz')]
    if len(have) >= 1:
        mv_, tv_ = fam_val(have); mt_, tt_ = fam_test(have)
        cands[fam] = {'mv': mv_, 'mt': mt_, 'val': r2mp(mv_, mt_A_full), 'test': r2mp(mt_, mt_t), 'tags': tv_ + tt_}
        print(f'候选旗舰 {fam}: val={cands[fam]["val"]:.4f} test={cands[fam]["test"]:.4f} ({len(set(tv_))}种子val/{len(set(tt_))}种子test: {have})', flush=True)
assert cands, '无任何旗舰候选弹药!'
FLAG = os.environ.get('FLAGSHIP') or max(cands, key=lambda k: cands[k]['val'])
mvF, mtF = cands[FLAG]['mv'], cands[FLAG]['mt']
print(f'★旗舰成员(val选)={FLAG} val={cands[FLAG]["val"]:.4f} test={cands[FLAG]["test"]:.4f}', flush=True)

# ---- val 选权: 共同锚 = LoRA val2k 子集 ----
keepv = np.isin(aval, lvA); kidx = keepv.nonzero()[0]
lvpos = lvA.searchsorted(aval[keepv])
assert (lvA[lvpos] == aval[keepv]).all()
mt_S = mt_A_full[kidx]; y_S = y_A_full[kidx]
Mv = np.stack([mpE1_v[kidx], mpLORA_v_full[lvpos], mvF[kidx]], 1)
names = ['E1b', 'LoRA-TF', f'{FLAG}-ens']
# ---- P0-5 纯化协议: 共同锚按块排序切半(前半块选权, 后半块验稳), 防同块泄漏 ----
K = 100  # 纯化块先行定义(主选权网格在后文重定义,无害)
blk_S = run[aval[keepv]].astype(int)
ublk = sorted(set(blk_S.tolist())); half = ublk[:len(ublk)//2]
selA = np.isin(blk_S, half)
def _grid(M, mtt):
    b2 = (-9, None)
    for w0 in range(K + 1):
        for w1 in range(K + 1 - w0):
            w2 = K - w0 - w1
            w = np.array([w0, w1, w2]) / K
            sc = r2mp(M @ w, mtt)
            if sc > b2[0]: b2 = (sc, w)
    return b2
wA = _grid(Mv[selA], mt_S[selA])          # 前半块选权
stab = r2mp(Mv[~selA] @ wA[1], mt_S[~selA])  # 后半块验稳
print(f'[纯化] 前半块({selA.sum()}锚,{len(half)}块)选权 {dict(zip(names,wA[1].round(3)))} val={wA[0]:.4f} | 后半块验稳={stab:.4f}', flush=True)
r2_common = {n: round(float(r2mp(Mv[:, i], mt_S)), 4) for i, n in enumerate(names)}
print('共同锚成员val(2000子集):', r2_common, flush=True)
K = 100
best = (-9, None)
import itertools
for w0 in range(K + 1):
    for w1 in range(K + 1 - w0):
        w2 = K - w0 - w1
        w = np.array([w0, w1, w2]) / K
        sc = r2mp(Mv @ w, mt_S)
        if sc > best[0]: best = (sc, w)
w = best[1]
print(f'val最优权: {dict(zip(names, w.round(3).tolist()))} val={best[0]:.4f}', flush=True)
TRAP = (w[0] > 0.999)
if TRAP: print('⚠️陷阱重现: w=纯E1b教师 (val/test位移已知), 如实报', flush=True)

# ---- test 一次 ----
Mt = np.stack([mpE1_t, mpLORA_t, mtF], 1)
mpF3 = Mt @ w
t3 = r2mp(mpF3, mt_t)
rmse3 = float(np.sqrt(((mpF3 - mt_t) ** 2).mean()))
print(f'★三方融合 TEST={t3:.4f} RMSE={rmse3:.4f}', flush=True)

# ---- 双CI: vs 各单成员 (配对 dMSE) ----
rng = np.random.default_rng(0)
def ci_iid(a, b, nb=10000):
    n = len(a); d = a - b
    idx = rng.integers(0, n, size=(nb, n))
    m = d[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def ci_blk(a, b, nb=10000):
    d = a - b; blocks = np.unique(blkA); dsum = {}
    dmean = {}
    for b in blocks:
        ii = np.where(blkA == b)[0]; dsum[b] = (len(ii), d[ii].mean())
    arr = np.array([v[1] for v in dsum.values()]); wts = np.array([v[0] for v in dsum.values()])
    # 块自助: 重采样块, 加权平均(按锚数)
    n = len(blocks)
    picks = rng.integers(0, n, size=(nb, n))
    out = (arr[picks] * wts[picks]).sum(1) / wts[picks].sum(1)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
errF = (mpF3 - mt_t) ** 2
cis = {}
for nm, mpx in (('E1b', mpE1_t), ('LoRA-TF', mpLORA_t), (f'{FLAG}-ens', mtF)):
    e0 = (mpx - mt_t) ** 2
    cis[nm] = {'iid': ci_iid(errF, e0), 'blk': ci_blk(errF, e0)}
    print(f'融合−{nm}: iidCI={cis[nm]["iid"]}, blkCI={cis[nm]["blk"]}', flush=True)

# ---- 冻结校准参照(e9口径 None/20, 不重选, 仅披露) ----
def calibrate(mp_v_, anchors_, blocks_, min_hist):
    mt_ = tgt(anchors_); out = mp_v_.copy(); d = mp_v_ - mt_
    for b in sorted(set(blocks_)):
        idx = np.where(blocks_ == b)[0]
        t = anchors_[idx]; dd = d[idx]
        for k, tau in enumerate(t):
            ok = t <= tau - 31
            if ok.sum() < min_hist: continue
            out[idx[k]] = mp_v_[idx[k]] - dd[ok].mean()
    return out
mpF3c = calibrate(mpF3, atst, blkA, 20)
t3c = r2mp(mpF3c, mt_t)
print(f'(参照)三方+冻结校准 TEST={t3c:.4f}', flush=True)

res = {'pure_protocol': {'w_halfA': dict(zip(names, wA[1].tolist())), 'valA': wA[0], 'stab_halfB': stab},
       'members_common_val': r2_common, 'w': dict(zip(names, w.tolist())),
       'val_sel_anchors': len(kidx), 'trap_w1_teacher': bool(TRAP),
       'flagship': FLAG, 'flagship_pool': {k: {'val': v['val'], 'test': v['test'], 'n_seeds': len(v['tags']) // 2} for k, v in cands.items()},
       'fuse3_test': t3, 'fuse3_rmse': rmse3, 'fuse3_calib_test': t3c,
       'paired_CI': cis,
       'disclosure': '权重只在LoRA val2k共同锚(分层子集n=2000)上选; 旗舰=候选池{f1d,f2a,f2b,f1e}按val择优(池本身按项目进展策展,软泄漏须披露); test只评一次; 校准为冻结None/20参照非重选; ⚠️E1b成员因果性=A4分片裁决中,裁决前本行headline状态=待定', 'e1b_status': '待定-A4'}
json.dump(res, open(f'{AUD}/fuse3_终局.json', 'w'), ensure_ascii=False, indent=1)
np.savez_compressed(f'{AUD.rstrip("audit2")}../fuse3_headline.npz' if False else f'{OUT}/fuse3_headline.npz',
                    pred=mpF3, anchors=atst, w=w)
print('DONE', time.time() - t0, flush=True)
