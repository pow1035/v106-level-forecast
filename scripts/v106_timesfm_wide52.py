# TimesFM-3.0 52通道宽表零样本直喂 (11/29, G@2号-C4文献提案P0)
# 假设: 52通道全喂 past_only_covariates -> 0.6424 -> 0.72+
# 数据: /tmp/v106_run4_data.npz (52通道 + mu/sd train-only z + split_i/run/aok)
# 锚口径: 同 loraval/timesfm_val — aok & split & 块内 W=min(8192,块内)>=288
#   val锚 22,909 (须与 timesfm3_val_all.npz anchors 完全一致)
#   test锚 20,152 (须与 timesfm3_run2_all.npz anchors 完全一致)
# 协变量策略 (--cov-policy):
#   valid (默认): 剔除 mu/sd 字段非法(sd 非有限或<=0)的通道 -> 42路协变量+PV=43通道
#   all         : 字面51路协变量+PV=52通道 (注: 9路 mu/sd 为 nan/0, z 后全 NaN, 预期输出被 NaN 污染)
# 用法:
#   CPU冒烟: "$PYV" -I /tmp/v106_timesfm_wide52.py --mode smoke --device cpu
#   MPS全量: "$PYV" -I /tmp/v106_timesfm_wide52.py --mode val  --device mps
#            "$PYV" -I /tmp/v106_timesfm_wide52.py --mode test --device mps
import argparse, glob, json, math, time
import numpy as np

ND = '/Users/c/Desktop/v106 new'
OUT = f'{ND}/v1切分/时序大模型_test_v1'
DATA = '/tmp/v106_run4_data.npz'
WEIGHTS = '/Users/c/Documents/untitled folder/tsfm/weights/timesfm-3.0'
TGT = '2203_LIC_1019B.PV'
BASE_COV = ['2203_LIC_1019B.SV', '2203_FT_1040.PV', '2203_TIC_1285.PV', '2203_FIC_1009.PV']  # 0.6424基线4路
W_MAX, W_MIN, HOR = 8192, 288, 30


def load_data():
  f = np.load(DATA, allow_pickle=True)
  cols = list(f['cols'])
  assert TGT in cols and len(cols) == 52, f'期望52通道, 实得{len(cols)}'
  # 协议自检1: z-score 只用 npz 的 mu/sd 字段 (train-only 统计), 不重算
  st = {c: {'mean': float(m), 'std': float(s)} for c, m, s in zip(cols, f['mu'], f['sd'])}
  z = {}
  for c in cols:
    m, s = st[c]['mean'], st[c]['std']
    z[c] = (np.asarray(f[c], dtype=np.float64) - m) / s
  meta = {'split_i': f['split_i'], 'run': f['run'], 'aok': f['aok'], 'pv': f[TGT]}
  return cols, st, z, meta


def build_anchors(meta, split_code):
  """同 loraval 锚构造: aok & split==sp & 块内 W>=288, W=min(8192,块内)"""
  split, run, aok = meta['split_i'], meta['run'], meta['aok']
  starts = {k: int(np.where(run == k)[0][0]) for k in sorted(set(run))}
  idx = np.where(aok & (split == split_code))[0]
  anchors, Ws = [], []
  for i in idx:
    k = run[i]
    w = min(W_MAX, i - starts[k] + 1)
    if w >= W_MIN:
      anchors.append(i)
      Ws.append(w)
  return np.array(anchors, dtype=np.int64), np.array(Ws, dtype=np.int64)


def assert_anchor_alignment(mode, anchors, Ws):
  """协议自检2: 锚与既有零样本产物完全一致 (集合级, 与评估顺序无关)"""
  if mode == 'val':
    ref = np.load(f'{OUT}/timesfm3_val_all.npz', allow_pickle=True)
    refa, refW = ref['anchors'], ref['W']
  else:
    ref = np.load(f'{OUT}/timesfm3_run2_all.npz', allow_pickle=True)
    refa, refW = ref['anchors'], ref['W']
  oa = np.argsort(anchors)
  sa, sw = anchors[oa], Ws[oa]
  orf = np.argsort(refa)
  ok_n = len(sa) == len(refa)
  ok_a = ok_n and np.array_equal(sa, refa[orf])
  ok_w = ok_n and np.array_equal(sw, refW[orf])
  print(f'[锚自检] {mode}: 本跑{len(anchors)} vs 基准{len(refa)} | 锚集合一致={ok_a} | W一致={ok_w}', flush=True)
  assert ok_a, f'{mode} 锚与基准不一致!'
  assert ok_w, f'{mode} W与基准不一致!'


def select_covs(cols, st, z, policy):
  """协议自检3: PV 不进协变量; 自检4: z后NaN率>5%通道清单"""
  assert TGT not in BASE_COV
  bad = [c for c in cols if c != TGT and (not np.isfinite(st[c]['std']) or st[c]['std'] <= 0)]
  nan_hi = []
  for c in cols:
    if c == TGT:
      continue
    nz = float(np.isnan(z[c]).mean())
    if nz > 0.05:
      nan_hi.append((c, nz))
  if policy == 'valid':
    covs = [c for c in cols if c != TGT and c not in bad]
  else:  # all
    covs = [c for c in cols if c != TGT]
  assert TGT not in covs, 'PV 混入协变量 (恒等泄漏)!'
  print(f'[协变量] policy={policy} 可喂协变量{len(covs)}路 (+PV={len(covs) + 1}通道总)', flush=True)
  print(f'[协变量] mu/sd 字段非法(sd非有限或<=0)通道 {len(bad)}路: {bad}', flush=True)
  print(f'[协变量] z后NaN率>5%通道: {[(c, f"{n * 100:.0f}%") for c, n in nan_hi]}', flush=True)
  return covs, bad, nan_hi


def predict_chunk(fc, z, covs, alist, wlist):
  """与 0.6424 基线完全相同的 predict_batch 参数全套"""
  ctx = [np.ascontiguousarray(z[TGT][i - w + 1:i + 1]) for i, w in zip(alist, wlist)]
  cov = [np.ascontiguousarray(np.stack([z[c][i - w + 1:i + 1] for c in covs])) for i, w in zip(alist, wlist)]
  out = fc.predict_batch(contexts=ctx, horizon=HOR, past_only_covariates=cov, past_future_covariates=None,
                         return_quantiles=True, use_symmetric_averaging=False, make_positive=False,
                         use_znorm=False, padding_mode='none', sort_quantiles=True)
  return np.stack([np.asarray(o.quantiles, dtype=np.float64).mean(axis=1) for o in out])


def infer_full(fc, z, covs, anchors, Ws, tag, mu, sd, chunk, sort_by_w):
  """全量: 断点续跑 partial_{tag}_*.npz; sort_by_w 时按 W 排序批内同质 (batch_context 少 padding)"""
  alist, wlist = list(anchors), list(Ws)
  if sort_by_w:
    o = np.lexsort((np.asarray(alist), np.asarray(wlist)))
    alist = [alist[i] for i in o]
    wlist = [wlist[i] for i in o]
    print(f'[排序] 按 W 升序评估 (结果与顺序无关, 产物按 anchors 数组对齐)', flush=True)
  done_n = 0
  P = []
  cands = sorted(glob.glob(f'{OUT}/partial_{tag}_*.npz'))
  if cands:
    z0 = np.load(cands[-1])
    ach = z0['anchors'].astype(np.int64)
    if len(ach) > 0 and np.array_equal(ach, np.asarray(alist[:len(ach)], dtype=np.int64)):
      done_n = len(ach)
      P = [(z0['pred'] - mu) / sd]
      print(f'{tag} 断点续跑: 从 {done_n}/{len(alist)} 继续', flush=True)
  t0 = time.time()
  for ci in range(done_n, len(alist), chunk):
    a, w = alist[ci:ci + chunk], wlist[ci:ci + chunk]
    P.append(predict_chunk(fc, z, covs, a, w))
    np.savez_compressed(f'{OUT}/partial_{tag}_{ci // chunk:03d}.npz',
                        anchors=np.asarray(alist[:ci + len(a)], dtype=np.int64),
                        pred=np.concatenate(P) * sd + mu, done=len(a))
    el = time.time() - t0
    got = len(alist) - ci if ci + chunk > len(alist) else chunk
    eta = el / max(1, ci + len(a) - done_n) * (len(alist) - ci - len(a))
    print(f'{tag} {ci // chunk + 1}/{(len(alist) + chunk - 1) // chunk} +{got} elapsed {el:.0f}s eta {eta / 60:.0f}min', flush=True)
  return np.concatenate(P), alist, wlist


def score(pred, meta, anchors):
  """mean_dy30_R2 口径, 与 timesfm_val.py / run2 完全相同"""
  pv = meta['pv']
  truth = np.stack([pv[i + 1:i + 1 + HOR] for i in anchors])  # 仅评分用, 不入模型
  y = pv[anchors]
  pdl, tdl = pred - y[:, None], truth - y[:, None]
  mp, mt = pdl.mean(1), tdl.mean(1)
  r2mean = float(1 - ((mp - mt) ** 2).sum() / ((mt - mt.mean()) ** 2).sum())
  r2d = np.array([1 - ((pdl[:, h] - tdl[:, h]) ** 2).sum() / ((tdl[:, h] - tdl[:, h].mean()) ** 2).sum() for h in range(HOR)])
  return {'mean_dy30_R2': r2mean, 'delta_R2_h30': float(r2d[29]), 'delta_R2_1_30': float(r2d.mean()),
          'dy30_MAE_h30': float(np.abs(pdl[:, 29] - tdl[:, 29]).mean())}


def run_full(mode, device, policy, pbsz, chunk, suffix=''):
  cols, st, z, meta = load_data()
  sp = 1 if mode == 'val' else 2
  anchors, Ws = build_anchors(meta, sp)
  assert_anchor_alignment(mode, anchors, Ws)
  covs, bad, nan_hi = select_covs(cols, st, z, policy)
  mu, sd = st[TGT]['mean'], st[TGT]['std']
  from timesfm import TimesFM3Forecaster
  fc = TimesFM3Forecaster.from_pretrained(WEIGHTS, device=device, per_core_batch_size=pbsz, local_files_only=True)
  # 断点tag带 policy/suffix, 防不同策略混用同一续跑前缀; 默认(all,'')产物名保持 timesfm3_wide52_{val,test}
  tag = ('W52V' if mode == 'val' else 'W52T') + ('' if policy == 'all' else '_valid') + \
      ('_' + ''.join(ch for ch in suffix if ch.isalnum()) if suffix else '')
  prod = suffix and f'_{suffix}' or ''
  pred, alist, wlist = infer_full(fc, z, covs, anchors, Ws, tag, mu, sd, chunk, sort_by_w=True)
  pa = np.asarray(alist, dtype=np.int64)
  pw = np.asarray(wlist, dtype=np.int64)
  assert np.isfinite(pred).all(), f'{mode} 输出含非有限值!'
  np.savez_compressed(f'{OUT}/timesfm3_wide52_{mode}{prod}.npz', pred=pred * sd + mu, anchors=pa, W=pw,
                      block=meta['run'][pa].astype(np.int32),
                      cov_channels=np.array(covs, dtype=object), policy=policy,
                      excluded_channels=np.array(bad, dtype=object))
  res = score(pred * sd + mu, meta, pa)
  res.update({'note': f'TimesFM3 wide52 {mode} 零样本 ({policy}, {len(covs) + 1}通道总)',
              'policy': policy, 'suffix': suffix, 'n': int(len(pa)), 'n_cov': len(covs),
              'excluded_channels': bad, 'nan_hi_channels': [c for c, _ in nan_hi],
              'device': device, 'per_core_batch_size': pbsz})
  json.dump(res, open(f'{OUT}/timesfm3_wide52_{mode}{prod}_结果.json', 'w'), ensure_ascii=False, indent=1)
  print(json.dumps(res, ensure_ascii=False), flush=True)
  print(f'{mode} done', flush=True)


def run_smoke(device, policy, pbsz):
  cols, st, z, meta = load_data()
  va, vW = build_anchors(meta, 1)
  ta, tW = build_anchors(meta, 2)
  assert_anchor_alignment('val', va, vW)
  assert_anchor_alignment('test', ta, tW)
  sm_a = np.concatenate([va[:10], ta[:10]])          # val 前10 + test 前10
  sm_w = np.concatenate([vW[:10], tW[:10]])
  sm_tag = np.array(['val'] * 10 + ['test'] * 10)
  assert np.array_equal(va[:10], np.load(f'{OUT}/timesfm3_val_all.npz')['anchors'][:10])
  assert np.array_equal(ta[:10], np.load(f'{OUT}/timesfm3_run2_all.npz')['anchors'][:10])
  print(f'[冒烟锚] val前10={va[:10].tolist()} test前10={ta[:10].tolist()} W={sm_w.tolist()}', flush=True)
  covs, bad, nan_hi = select_covs(cols, st, z, policy)
  mu, sd = st[TGT]['mean'], st[TGT]['std']
  # 协变量阶梯: base4 ⊆ 前缀 (npz序, 跳过bad), 阶梯标签=总通道数(含PV)
  ordered = BASE_COV + [c for c in covs if c not in BASE_COV]
  ladder = [('ch05_base4', BASE_COV)]
  for k in (7, 15, 31, len(ordered)):
    if k > len(BASE_COV):
      ladder.append((f'ch{k + 1:02d}', ordered[:k]))
  ladder.append(('ch52_all51_badstats', [c for c in cols if c != TGT]))  # 字面52, 含9路NaN, 预期污染
  from timesfm import TimesFM3Forecaster
  fc = TimesFM3Forecaster.from_pretrained(WEIGHTS, device=device, per_core_batch_size=pbsz, local_files_only=True)
  probe_a = [int(va[0]), int(ta[0])]
  probe_w = [int(vW[0]), int(tW[0])]
  print(f'[阶梯] 探针锚 {probe_a} W={probe_w}, device={device}', flush=True)
  ladder_res = []
  max_ok = 0
  for label, cl in ladder:
    t0 = time.time()
    try:
      P = predict_chunk(fc, z, cl, probe_a, probe_w)
      el = time.time() - t0
      ok_shape = P.shape == (2, HOR)
      ok_fin = bool(np.isfinite(P).all())
      ladder_res.append({'label': label, 'n_cov': len(cl), 'total_ch': len(cl) + 1, 'shape_ok': bool(ok_shape),
                         'finite': ok_fin, 'sec': round(el, 1)})
      print(f'[阶梯] {label:22s} cov={len(cl):2d} 总={len(cl) + 1:2d}ch shape={P.shape} 有限={ok_fin} {el:.1f}s', flush=True)
      if ok_shape and ok_fin and len(cl) + 1 > max_ok:
        max_ok = len(cl) + 1
    except Exception as e:
      el = time.time() - t0
      ladder_res.append({'label': label, 'n_cov': len(cl), 'total_ch': len(cl) + 1, 'error': repr(e)[:300], 'sec': round(el, 1)})
      print(f'[阶梯] {label:22s} cov={len(cl):2d} 总={len(cl) + 1:2d}ch 异常: {repr(e)[:200]} ({el:.1f}s)', flush=True)
  # 20锚全流程 (valid 全量协变量)
  t0 = time.time()
  P20 = predict_chunk(fc, z, covs, [int(i) for i in sm_a], [int(w) for w in sm_w])
  el = time.time() - t0
  ok_shape = P20.shape == (20, HOR)
  ok_fin = bool(np.isfinite(P20).all())
  print(f'[20锚] shape={P20.shape} 有限={ok_fin} 耗时{el:.1f}s (~{el / 20:.1f}s/锚)', flush=True)
  out = {'smoke': {'device': device, 'policy': policy, 'n_cov_valid': len(covs), 'ladder': ladder_res,
                   'max_ok_total_ch': max_ok,
                   'anchors20': sm_a.tolist(), 'W20': sm_w.tolist(), 'tags20': sm_tag.tolist(),
                   'shape_ok': bool(ok_shape), 'finite': ok_fin, 'sec': round(el, 1),
                   'excluded_channels': bad, 'nan_hi_channels': [c for c, _ in nan_hi],
                   'mu_pv': mu, 'sd_pv': sd}}
  if ok_shape and ok_fin:
    r = score(P20 * sd + mu, meta, sm_a)
    for split in ('val', 'test'):
      m = sm_tag == split
      rs = score(P20[m] * sd + mu, meta, sm_a[m])
      r[f'{split}20_mean_dy30_R2'] = rs['mean_dy30_R2']
    out['smoke']['score20'] = r
    print(json.dumps(r, ensure_ascii=False), flush=True)
  json.dump(out, open('/tmp/tf52_smoke_report.json', 'w'), ensure_ascii=False, indent=1)
  np.savez_compressed(f'{OUT}/timesfm3_wide52_smoke.npz', pred=P20 * sd + mu, anchors=sm_a, W=sm_w,
                      tag=sm_tag, cov_channels=np.array(covs, dtype=object), policy=policy)
  print('smoke done', flush=True)


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('--mode', required=True, choices=['smoke', 'val', 'test'])
  ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
  ap.add_argument('--cov-policy', default='valid', choices=['valid', 'all'])
  ap.add_argument('--per-core-batch', type=int, default=4)
  ap.add_argument('--chunk', type=int, default=512)
  ap.add_argument('--suffix', default='', help='产物名后缀, 如 valid43; 默认空=规定产物名')
  a = ap.parse_args()
  t0 = time.time()
  if a.mode == 'smoke':
    run_smoke(a.device, a.cov_policy, a.per_core_batch)
  else:
    run_full(a.mode, a.device, a.cov_policy, a.per_core_batch, a.chunk, a.suffix)
  print(f'[{a.mode}] 总耗时 {(time.time() - t0) / 60:.1f}min', flush=True)
