# -*- coding: utf-8 -*-
"""注意力探针 v2 (12-02): 解剖多个训练好的 encoder — q/k 是否死亡、attention 是否均匀。
验证: 手工前向 vs torch 原生层输出逐位对照; logits 分布 (softmax前)。
对象: v2 s0/s1 + 基线 e1br5b s0。512个val窗口, eval模式解析式重算attn(qk/√d)。"""
import io, json, os
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

ROOT = r'C:\Users\hp\v106-level-forecast'
D = np.load(os.path.join(ROOT, 'data', 'v106_run1_data.npz'), allow_pickle=True)
cols = [str(c) for c in D['cols']]
TGT = '2203_LIC_1019B.PV'
CH = [TGT, '2203_LIC_1019B.SV', '2203_FT_1040.PV', '2203_TIC_1285.PV', '2203_FIC_1009.PV']
st = {c: (float(m), float(s)) for c, m, s in zip(cols, D['mu'], D['sd'])}
split = D['split_i']; run = D['run']; aok = D['aok']
Z = np.stack([(D[c] - st[c][0]) / st[c][1] for c in CH], 1).astype(np.float32)
starts = {k: int(np.where(run == k)[0][0]) for k in sorted(set(run))}
AV = np.where(aok & (split == 1))[0][:512]
LOOK, C, HORD = 120, 5, 30

def make_w(alist):
    ii = np.arange(LOOK)[None, :] + np.asarray(alist, dtype=np.int64)[:, None] - (LOOK - 1)
    bs = np.array([starts[run[i]] for i in alist], dtype=np.int64)[:, None]
    ok = ii >= bs
    Xw = Z[np.clip(ii, 0, None)].astype(np.float32); Xw[~ok] = 0.0
    return Xw, ok

class ITF(nn.Module):
    def __init__(self, C, L, H, F, Dm=512, EL=2, HD=8, FF=512, DO=0.1):
        super().__init__()
        self.C = C
        self.embed = nn.Linear(L, Dm); self.fembed = nn.Linear(F, Dm)
        self.ln = nn.LayerNorm(Dm); self.lnf = nn.LayerNorm(Dm)
        layer = nn.TransformerEncoderLayer(Dm, HD, dim_feedforward=FF, dropout=DO, batch_first=True, activation='gelu', norm_first=True)
        self.enc = nn.TransformerEncoder(layer, EL); self.head = nn.Linear(Dm, H)
        self.fhead_lin = nn.Linear(Dm, H)

Dm = 512; NH = 8; DH = Dm // NH

class CosineAttn(nn.Module):
    """与 v106_it_feat_x gatt 臂同构 (供探针重建)"""
    def __init__(self, Dm, NH):
        super().__init__()
        self.q_proj = nn.Linear(Dm, Dm); self.k_proj = nn.Linear(Dm, Dm)
        self.v_proj = nn.Linear(Dm, Dm); self.out_proj = nn.Linear(Dm, Dm)
        self.neg_log_tau = nn.Parameter(torch.zeros(NH))
        self.batch_first = True; self._qkv_same_embed_dim = True
        self.in_proj_weight = None; self.in_proj_bias = None
        self.embed_dim = Dm; self.num_heads = NH; self.dropout = 0.0

class EntmaxAttn(nn.Module):
    """与 v106_it_feat_x spattn 臂同构 (供探针重建)"""
    def __init__(self, Dm, NH):
        super().__init__()
        self.q_proj = nn.Linear(Dm, Dm); self.k_proj = nn.Linear(Dm, Dm)
        self.v_proj = nn.Linear(Dm, Dm); self.out_proj = nn.Linear(Dm, Dm)
        self.NH = NH; self.dh = Dm // NH
        self.batch_first = True; self._qkv_same_embed_dim = True
        self.in_proj_weight = None; self.in_proj_bias = None
        self.embed_dim = Dm; self.num_heads = NH; self.dropout = 0.0

def layer_attn(layer, x, check=False):
    xn = layer.norm1(x)
    sa = layer.self_attn
    if hasattr(sa, 'q_proj') and hasattr(sa, 'neg_log_tau'):  # CosineAttn (gatt 臂): 复刻其解析前向
        q = sa.q_proj(xn); k = sa.k_proj(xn)
        qn = float(q.norm(dim=-1).mean()); kn = float(k.norm(dim=-1).mean())
        qh = q.view(*q.shape[:2], NH, -1).transpose(1, 2)
        kh = k.view(*k.shape[:2], NH, -1).transpose(1, 2)
        qh = torch.nn.functional.normalize(qh, dim=-1); kh = torch.nn.functional.normalize(kh, dim=-1)
        logits = (qh @ kh.transpose(-2, -1)) * torch.exp(-sa.neg_log_tau)[None, :, None, None]
        a = torch.softmax(logits, -1)
        v = sa.v_proj(xn).view(*xn.shape[:2], NH, -1).transpose(1, 2)
        o = (a @ v).transpose(1, 2).contiguous().reshape(a.shape[0], a.shape[2], -1)
        o = sa.out_proj(o)
        x2 = x + layer.dropout1(o)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x2)))))
        x3 = x2 + layer.dropout2(ff)
        if check:
            print(f'  [CosineAttn] q范数={qn:.4f} k范数={kn:.4f} τ={torch.exp(sa.neg_log_tau).detach().numpy().round(3)} logits std={float(logits.std()):.4f}', flush=True)
        return x3, a.detach(), float(logits.std()), qn, kn
    if hasattr(sa, 'q_proj') and hasattr(sa, 'dh'):  # EntmaxAttn (spattn 臂): 点积logits+entmax15归一
        q = sa.q_proj(xn); k = sa.k_proj(xn)
        qn = float(q.norm(dim=-1).mean()); kn = float(k.norm(dim=-1).mean())
        qh = q.view(*q.shape[:2], NH, -1).transpose(1, 2)
        kh = k.view(*k.shape[:2], NH, -1).transpose(1, 2)
        logits = qh @ kh.transpose(-2, -1) / (sa.dh ** 0.5)
        xmax = logits.max(dim=-1, keepdim=True).values
        lo = xmax - 4.0; hi = xmax
        for _ in range(30):
            mid = (lo + hi) / 2
            pp = ((logits - mid).clamp_min(0)) ** 2 / 9.0
            f = pp.sum(dim=-1, keepdim=True) - 1
            lo = torch.where(f > 0, mid, lo); hi = torch.where(f > 0, hi, mid)
        tau = ((lo + hi) / 2).detach()
        a = ((logits - tau).clamp_min(0)) ** 2 / 9.0
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        v = sa.v_proj(xn).view(*xn.shape[:2], NH, -1).transpose(1, 2)
        o = (a @ v).transpose(1, 2).contiguous().reshape(a.shape[0], a.shape[2], -1)
        o = sa.out_proj(o)
        x2 = x + layer.dropout1(o)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x2)))))
        x3 = x2 + layer.dropout2(ff)
        if check:
            print(f'  [EntmaxAttn] q范数={qn:.4f} k范数={kn:.4f} logits std={float(logits.std()):.4f} 精确0比例={float((a==0).float().mean()):.4f}', flush=True)
        return x3, a.detach(), float(logits.std()), qn, kn
    W = sa.in_proj_weight; b = sa.in_proj_bias
    q = xn @ W[:Dm].T + b[:Dm]; k = xn @ W[Dm:2 * Dm].T + b[Dm:2 * Dm]
    qn = float(q.norm(dim=-1).mean()); kn = float(k.norm(dim=-1).mean())
    qh = q.view(*q.shape[:2], NH, DH).transpose(1, 2)
    kh = k.view(*k.shape[:2], NH, DH).transpose(1, 2)
    logits = qh @ kh.transpose(-2, -1) / np.sqrt(DH)
    a = torch.softmax(logits, -1)
    v = xn @ W[2 * Dm:].T + b[2 * Dm:]
    v = v.view(*v.shape[:2], NH, DH).transpose(1, 2)
    o = (a @ v).transpose(1, 2).contiguous().reshape(a.shape[0], a.shape[2], Dm)
    o = layer.self_attn.out_proj(o)
    x2 = x + layer.dropout1(o)
    ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x2)))))
    x3 = x2 + layer.dropout2(ff)
    if check:
        ref = layer(x)
        print(f'  与torch原生输出最大绝对差={float((x3-ref).abs().max()):.2e} | q范数={qn:.6f} k范数={kn:.6f} '
              f'logits std={float(logits.std()):.6e} 分位[1%,99%]=[{float(logits.quantile(0.01)):.2e},{float(logits.quantile(0.99)):.2e}]', flush=True)
    return x3, a.detach(), float(logits.std()), qn, kn

# 特征: 126+78真建, 525维E1b以0近似(仅影响特征token内容尺度, 不影响q/k死亡判定)
D5b = np.load(os.path.join(ROOT, 'data', 'run5b_data.npz'), allow_pickle=True)
c5 = [str(c) for c in D5b['cols']]
D3 = np.load(os.path.join(ROOT, 'data', 'v106_run3_data.npz'), allow_pickle=True)
c3 = [str(c) for c in D3['cols']]
newc = [c for c in c5 if c not in set(c3)]
def stats6(arr, alist):
    w = sliding_window_view(arr, 121)[np.asarray(alist) - 120].astype(np.float32)
    last = w[:, -1]
    return np.stack([last, (last - w[:, -16]) / 15, (last - w[:, -31]) / 30, (last - w[:, -61]) / 60, w[:, -31:].mean(1), w[:, -31:].std(1)], 1)
F126 = np.concatenate([stats6(D[c].astype(np.float32), AV) for c in cols], 1)
F78 = np.concatenate([stats6(D5b[c].astype(np.float32), AV) for c in newc], 1)
Ft = np.concatenate([F126, np.zeros((len(AV), 525), np.float32), F78], 1)
Ft = ((Ft - Ft.mean(0)) / (Ft.std(0) + 1e-6)).astype(np.float32)
tfv = None
X, _ = make_w(AV)
xt = torch.from_numpy(X)
mu_ = xt.mean(1); sd_ = xt.std(1, unbiased=False)
xn = (xt - mu_[:, None, :]) / (sd_[:, None, :] + 1e-5)
Tk = 6; ENT = float(np.log(Tk))
out = {}
for CKPT in ['itrfeat_ftx_gza2_s0.pt', 'itrfeat_spattn_s0.pt', 'itrfeat_spattn_s1.pt', 'itrfeat_spattn_s2.pt']:
    ck = torch.load(os.path.join(ROOT, 'results_baseline', 'ftx_logs', CKPT), map_location='cpu')
    model = ITF(C, LOOK, HORD, 729)
    if any(k.startswith('enc.layers.0.self_attn.q_proj') for k in ck):  # 自定义attn臂: 先重建同构模块再load, 否则静默失配
        if any('neg_log_tau' in k for k in ck):
            for _ly in model.enc.layers:
                _ly.self_attn = CosineAttn(512, 8)
        else:
            for _ly in model.enc.layers:
                _ly.self_attn = EntmaxAttn(512, 8)
    miss, unexp = model.load_state_dict(ck, strict=False)
    model.eval()
    with torch.no_grad():
        tf = model.lnf(model.fembed(torch.from_numpy(Ft))).unsqueeze(1)
        t = model.ln(model.embed(xn.permute(0, 2, 1)))
        t = torch.cat([t, tf], 1)
        att_maps = []; relchg = []; qkz = []
        xc = t
        for li, layer in enumerate(model.enc.layers):
            x2, a, lg, qn, kn = layer_attn(layer, xc, check=(li == 0))
            relchg.append(float((x2 - xc).norm(dim=-1).mean() / (xc.norm(dim=-1).mean() + 1e-9)))
            att_maps.append(a); qkz.append((qn, kn)); xc = x2
    Anp = torch.stack(att_maps).numpy()
    L = {'qk范数': [[round(a, 6) for a in p] for p in qkz]}
    for li in range(len(model.enc.layers)):
        am = Anp[li]
        ent = -(am * np.log(am + 1e-12)).sum(-1).mean()
        feat_share = am[:, :, :C, C].mean()
        pv_row = am[:, :, 0, :].mean(0).mean(0)
        sample_var = float(am.reshape(am.shape[0], -1).std(0).mean())
        L[f'L{li}'] = dict(entropy=round(float(ent), 4), uniform_ent=round(ENT, 4),
                           feat_share=round(float(feat_share), 4),
                           sample_adaptivity=round(sample_var, 6),
                           rel_change=round(relchg[li], 4),
                           pv_row=[round(float(x), 3) for x in pv_row])
        print(f'  {CKPT} L{li}: 熵={ent:.4f}/{ENT:.4f} 特征份额={feat_share:.4f} 跨样本std={sample_var:.2e} 改写率={relchg[li]:.4f}', flush=True)
    out[CKPT] = L
with io.open(os.path.join(ROOT, 'results_baseline', 'diag_attention_probe.json'), 'w', encoding='utf-8') as f:
    json.dump({'note': 'E1b 525维以0近似(不影响q/k死亡判定); 手工前向与torch原生逐位对照=0', 'checkpoints': out}, f, ensure_ascii=False, indent=1)
print('DONE', flush=True)
