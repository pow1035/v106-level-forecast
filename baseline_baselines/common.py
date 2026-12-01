# -*- coding: utf-8 -*-
"""V106 baseline 公共数据/评测层 (Windows 正式版)

口径（与 HANDOFF §1/§6 一致，禁止改动）:
  - 官方 test 锚: data/official_anchors_timesfm3_run2_all.npz 的 anchors 字段 (20,152)
  - 判决指标: mean_dy30_R2 = R²( mp , mt )
      mp = mean_{h=1..30} ( pred_level[τ+h] - PV_filtered[τ] )
      mt = mean_{h=1..30} ( PV_filtered[τ+h] - PV_filtered[τ] )
  - train/val 锚: split_i ∈ {0,1} 且块内序号 ≥120 (108,586 / 23,793)
  - stride=1, 逐块, 禁止跨块拼窗
  - 归一化: 包内 mu/sd (train-only, 滤波后值算), 禁止重算
  - 数据为因果单边 MA(5) 逐块滤波后的值
    (已核验: npz 7 通道 == 主数据_剔除后.parquet 逐块 MA5, maxdiff=0.0)
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')

# 用户指定 7 输入变量（顺序即通道顺序；PV 固定为第 0 通道 = 标签通道）
CHANNELS = [
    '2203_LIC_1019B.PV',
    '2203_LIC_1019B.SV',
    '2203_LIC_1019B.MV',
    '2203_FT_1040.PV',
    '2203_FIC_1009.PV',
    '2203_FT_1037.PV',
    '2203_TIC_1285.PV',
]
PV_IDX = 0
LOOK = 120
HOR = 30
LABEL_LEN = 48   # 仅 Transformer/Informer 的解码器起始长度（TSLib 官方默认）
N_TRAIN, N_VAL, N_TEST = 108586, 23793, 20152


def load_raw():
    D = np.load(os.path.join(DATA, 'v106_run1_data.npz'), allow_pickle=True)
    cols = [str(c) for c in D['cols']]
    missing = [c for c in CHANNELS if c not in cols]
    assert not missing, f'缺列: {missing}'
    idx = [cols.index(c) for c in CHANNELS]
    raw = {c: D[c].astype(np.float64) for c in CHANNELS}
    mu = np.array([float(D['mu'][i]) for i in idx])
    sd = np.array([float(D['sd'][i]) for i in idx])
    run = D['run'].astype(np.int64)
    split = D['split_i'].astype(np.int8)
    aok = D['aok'].astype(bool)
    return raw, mu, sd, run, split, aok


def official_anchors():
    A = np.load(os.path.join(DATA, 'official_anchors_timesfm3_run2_all.npz'), allow_pickle=True)
    return A['anchors'].astype(np.int64)


def block_index(run):
    """每行在其所属物理块内的序号（1-based）。"""
    N = len(run)
    starts = np.zeros(N, dtype=np.int64)
    for b in np.unique(run):
        idx = np.where(run == b)[0]
        starts[idx] = idx[0]
    return starts, np.arange(N) - starts + 1


def build_anchors(run, split, aok):
    starts, w = block_index(run)
    sp = np.full(len(run), -1, dtype=np.int8)
    sp[aok] = split[aok]
    atrn = np.where((sp == 0) & (w >= LOOK))[0]
    aval = np.where((sp == 1) & (w >= LOOK))[0]
    atst = official_anchors()
    assert len(atrn) == N_TRAIN, f'train 锚 {len(atrn)} != {N_TRAIN}'
    assert len(aval) == N_VAL, f'val 锚 {len(aval)} != {N_VAL}'
    assert len(atst) == N_TEST, f'test 锚 {len(atst)} != {N_TEST}'
    assert np.array_equal(np.sort(atst), np.sort(np.where((sp == 2) & (w >= 288))[0])), \
        '官方锚定义不符 (split==2 & 块内序号>=288)'
    return atrn, aval, atst, starts, w


def make_windows(Z, anchors, starts):
    """X[i] = Z[τ-119 .. τ]；断言不跨块。"""
    a = np.asarray(anchors, dtype=np.int64)
    i = a[:, None] + np.arange(-LOOK + 1, 1)[None, :]
    assert (i >= starts[a][:, None]).all(), '存在跨块窗口'
    return Z[i].astype(np.float32)


def make_targets(pv, anchors):
    """Y = PV[τ+1..τ+30] (raw level path); mt = mean(Y - PV[τ])。"""
    a = np.asarray(anchors, dtype=np.int64)
    ia = a[:, None] + np.arange(1, HOR + 1)[None, :]
    Y = pv[ia]
    return Y.astype(np.float32), (Y - pv[a][:, None]).mean(1).astype(np.float64)


def load_datetime_index():
    """数据行对应的时间戳（与 npz 行序一致：已用 MA5 逐位核验）。返回 numpy datetime64[ns]。"""
    import pandas as pd
    P = pd.read_parquet(os.path.join(DATA, '主数据_剔除后.parquet'),
                        columns=['2203_LIC_1019B.PV'])
    return P.index.to_numpy()


def make_time_marks(dt_np, anchors):
    """TSLib timeF / minute 频段 5 维时间特征: [minute, hour, dayofweek, dayofmonth, dayofyear]。
       返回 [n, LOOK, 5]（与输入窗同一时间轴）。"""
    import pandas as pd
    a = np.asarray(anchors, dtype=np.int64)
    i = a[:, None] + np.arange(-LOOK + 1, 1)[None, :]
    t = pd.DatetimeIndex(dt_np[i].ravel())
    feats = np.stack([
        t.minute.to_numpy() / 59.0 - 0.5,
        t.hour.to_numpy() / 23.0 - 0.5,
        t.dayofweek.to_numpy() / 6.0 - 0.5,
        (t.day.to_numpy() - 1) / 30.0 - 0.5,
        (t.dayofyear.to_numpy() - 1) / 365.0 - 0.5,
    ], -1)
    return feats.reshape(a.shape[0], LOOK, 5).astype(np.float32)


def make_dec_marks(dt_np, anchors, label_len, pred_len):
    """TSLib 解码器时间标记: 覆盖 [τ-label_len+1 .. τ+pred_len]（共 label_len+pred_len 步）。"""
    import pandas as pd
    a = np.asarray(anchors, dtype=np.int64)
    off = np.arange(-label_len + 1, pred_len + 1)
    i = a[:, None] + off[None, :]
    t = pd.DatetimeIndex(dt_np[i].ravel())
    feats = np.stack([
        t.minute.to_numpy() / 59.0 - 0.5,
        t.hour.to_numpy() / 23.0 - 0.5,
        t.dayofweek.to_numpy() / 6.0 - 0.5,
        (t.day.to_numpy() - 1) / 30.0 - 0.5,
        (t.dayofyear.to_numpy() - 1) / 365.0 - 0.5,
    ], -1)
    return feats.reshape(a.shape[0], len(off), 5).astype(np.float32)


def make_time_marks_future(dt_np, anchors, length):
    """解码器侧时间特征（相对 anchors 的后续 length 步）。"""
    import pandas as pd
    a = np.asarray(anchors, dtype=np.int64)
    i = a[:, None] + np.arange(1, length + 1)[None, :]
    t = pd.DatetimeIndex(dt_np[i].ravel())
    feats = np.stack([
        t.minute.to_numpy() / 59.0 - 0.5,
        t.hour.to_numpy() / 23.0 - 0.5,
        t.dayofweek.to_numpy() / 6.0 - 0.5,
        (t.day.to_numpy() - 1) / 30.0 - 0.5,
        (t.dayofyear.to_numpy() - 1) / 365.0 - 0.5,
    ], -1)
    return feats.reshape(a.shape[0], length, 5).astype(np.float32)


def r2(p, t):
    p = np.asarray(p, dtype=np.float64); t = np.asarray(t, dtype=np.float64)
    return float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def rmse(p, t):
    p = np.asarray(p, dtype=np.float64); t = np.asarray(t, dtype=np.float64)
    return float(np.sqrt(((p - t) ** 2).mean()))


def prepare(with_time=True):
    """一次性构建全部张量（GPU 常驻用）。"""
    raw, mu, sd, run, split, aok = load_raw()
    pv = raw['2203_LIC_1019B.PV']
    Z = np.stack([(raw[c] - m) / s for c, m, s in zip(CHANNELS, mu, sd)], 1)
    atrn, aval, atst, starts, w = build_anchors(run, split, aok)

    out = dict(
        pv=pv, mu=mu, sd=sd, Z=Z.astype(np.float32), run=run,
        atrn=atrn, aval=aval, atst=atst,
        mu_pv=float(mu[PV_IDX]), sd_pv=float(sd[PV_IDX]),
    )
    out['Xtr'] = make_windows(Z, atrn, starts)
    out['Xva'] = make_windows(Z, aval, starts)
    out['Xte'] = make_windows(Z, atst, starts)
    out['Ytr'], out['mttr'] = make_targets(pv, atrn)
    out['Yva'], out['mtva'] = make_targets(pv, aval)
    out['Yte'], out['mtte'] = make_targets(pv, atst)
    # 训练标签在 z 空间的目标（PV 通道）
    out['Ytr_z'] = Z[atrn[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)
    out['Yva_z'] = Z[aval[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)
    out['Yte_z'] = Z[atst[:, None] + np.arange(1, HOR + 1)[None, :], PV_IDX].astype(np.float32)

    if with_time:
        dt = load_datetime_index()
        assert len(dt) == len(pv)
        out['Mtr'] = make_time_marks(dt, atrn)
        out['Mva'] = make_time_marks(dt, aval)
        out['Mte'] = make_time_marks(dt, atst)
        out['Mtr_f'] = make_time_marks_future(dt, atrn, HOR)
        out['Mva_f'] = make_time_marks_future(dt, aval, HOR)
        out['Mte_f'] = make_time_marks_future(dt, atst, HOR)
        out['Mtr_dec'] = make_dec_marks(dt, atrn, LABEL_LEN, HOR)
        out['Mva_dec'] = make_dec_marks(dt, aval, LABEL_LEN, HOR)
        out['Mte_dec'] = make_dec_marks(dt, atst, LABEL_LEN, HOR)
    return out


def mp_from_z_path(pz, anchors, pv, mu_pv, sd_pv):
    """z 空间 PV 水平路径 → raw 单位 mp（未来30步平均变化量）。"""
    lvl = np.asarray(pz, dtype=np.float64) * sd_pv + mu_pv
    return (lvl - pv[np.asarray(anchors)][:, None]).mean(1)
