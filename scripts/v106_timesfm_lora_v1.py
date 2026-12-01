#!/usr/bin/env python3
"""TimesFM-3 LoRA finetune, v1 数据口径适配.

判决口径对齐: 均值 Δy30, 与零样本 eval (v106_timesfm_val.py) 完全同链路:
  - decode 的单遍 forward 路径 (可微复刻): RevIN + linear detrending +
    CPM horizon mask + iterative CPM revin refine + stitch (horizon=30 只用
    1 个 forecast patch, stitch 为恒等) + 取前 30 步.
  - loss = 9 分位 pinball 均值 (等价于训练 eval 的 quantiles.mean 点预测).
  - use_znorm=False / symmetric_averaging=False / make_positive=False,
    数据用 npz 全局 mu/sd 预 z-score (与 eval 相同).
数据纪律: 只用 train 锚 (aok & split_i==0 & W>=288 & i+30<N); val/test 不碰.
ckpt 只存 LoRA 增量到 /tmp/tf_lora_ckpt/.

用法:
  smoke : ./venv -I /tmp/v106_timesfm_lora_v1.py --smoke
  全量  : ./venv -I /tmp/v106_timesfm_lora_v1.py --steps 3000 --batch 16 \
            --rank 16 --lr 1e-4 --save_every 200 --resume
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

CKPT = "/Users/c/Documents/untitled folder/tsfm/weights/timesfm-3.0"
DATA = "/tmp/v106_run1_data.npz"
TARGET = "2203_LIC_1019B.PV"
COV = ["2203_LIC_1019B.SV", "2203_FT_1040.PV", "2203_TIC_1285.PV", "2203_FIC_1009.PV"]
HOR = 30
PMIN = 288          # 锚最小块内历史 (同 eval)
DEFAULT_CKPT_DIR = "/tmp/tf_lora_ckpt"

# ctx 分桶 (上下文长度 -> 采样概率). 精确模式 (--ctx_mode exact) 用完整 W.
DEFAULT_BUCKETS = {1024: 0.20, 2048: 0.20, 4096: 0.30, 8192: 0.30}
SMOKE_BUCKETS = {288: 0.5, 512: 0.5}


# ---------------------------------------------------------------- data
class Spec:
  """v1 npz 数据 + train 锚索引 (只读)."""

  def __init__(self):
    f = np.load(DATA)
    self.cols = [str(c) for c in f["cols"]]
    self.mu = {c: float(m) for c, m in zip(self.cols, f["mu"])}
    self.sd = {c: float(s) for c, s in zip(self.cols, f["sd"])}
    self.z = {c: ((f[c] - self.mu[c]) / self.sd[c]).astype(np.float32)
              for c in [TARGET] + COV}
    split = f["split_i"]
    run = f["run"]
    aok = f["aok"]
    self.run = run
    starts = {k: int(np.where(run == k)[0][0]) for k in sorted(set(run))}
    n = len(run)
    idx = np.where(aok & (split == 0))[0]          # train only
    keep = [(i, min(8192, i - starts[run[i]] + 1)) for i in idx
            if i - starts[run[i]] + 1 >= PMIN and i + HOR <= n - 1]
    self.anchors = np.array([i for i, _ in keep], dtype=np.int64)
    self.W = np.array([w for _, w in keep], dtype=np.int64)
    self.blocks = run[self.anchors].astype(np.int32)

  def window(self, i: int, ctx: int) -> tuple[np.ndarray, np.ndarray]:
    """z-scored target (ctx,) + covariates (4, ctx), 结尾对齐锚 i."""
    t = np.ascontiguousarray(self.z[TARGET][i - ctx + 1: i + 1])
    c = np.ascontiguousarray(
        np.stack([self.z[k][i - ctx + 1: i + 1] for k in COV]))
    return t, c

  def truth(self, i: int) -> np.ndarray:
    """未来 30 步 PV z 值 (30,)."""
    return np.ascontiguousarray(self.z[TARGET][i + 1: i + 1 + HOR])


def _linear_interpolation(arr: np.ndarray) -> np.ndarray:
  """与 timesfm3.torch.timesfm3_forecaster.linear_interpolation 等价 (自实现,
  避免 import 时的 torch 依赖顺序问题)."""
  from timesfm3.torch.timesfm3_forecaster import linear_interpolation as li
  return li(arr)


# ------------------------------------------------- decode-equivalent path
def detrend_constants(ctx_vals: torch.Tensor, ctx_masks: torch.Tensor,
                      context: int):
  """decode 里 use_linear_detrending 分支的逐行移植 (输入常数, no_grad).

  返回 m_trend, c_trend (b,v,1) 与 apply_detrend (b,v,1) bool.
  """
  with torch.no_grad():
    t_ctx = torch.arange(-(context - 1), 1, dtype=torch.float32,
                         device=ctx_vals.device)
    t_ctx_bvc = t_ctx[None, None, :]
    t_ctx_bvc_normalized = t_ctx_bvc / context
    valid = ~ctx_masks
    n_v = valid.float().sum(dim=-1, keepdim=True)
    sum_t = torch.where(valid, t_ctx_bvc_normalized, 0.0).sum(dim=-1, keepdim=True)
    sum_t2 = torch.where(valid, t_ctx_bvc_normalized ** 2, 0.0).sum(
        dim=-1, keepdim=True)
    sum_y = torch.where(valid, ctx_vals, 0.0).sum(dim=-1, keepdim=True)
    sum_ty = torch.where(valid, t_ctx_bvc_normalized * ctx_vals, 0.0).sum(
        dim=-1, keepdim=True)
    det = n_v * sum_t2 - sum_t ** 2
    safe_det = torch.where(det == 0.0, 1.0, det)
    m_trend = torch.where(det == 0.0, 0.0,
                          (n_v * sum_ty - sum_t * sum_y) / safe_det)
    c_trend = torch.where(
        det == 0.0,
        torch.where(n_v > 0, sum_y / torch.clamp_min(n_v, 1.0), 0.0),
        (sum_y - m_trend * sum_t) / torch.clamp_min(n_v, 1.0))
    ctx_detrended = ctx_vals - (m_trend * t_ctx_bvc_normalized + c_trend)
    mean_y = sum_y / torch.clamp_min(n_v, 1.0)
    sum_y2 = torch.where(valid, ctx_vals ** 2, 0.0).sum(dim=-1, keepdim=True)
    var_orig = torch.clamp_min(
        sum_y2 / torch.clamp_min(n_v, 1.0) - mean_y ** 2, 0.0)
    std_orig = torch.sqrt(var_orig)
    sum_yd = torch.where(valid, ctx_detrended, 0.0).sum(dim=-1, keepdim=True)
    mean_yd = sum_yd / torch.clamp_min(n_v, 1.0)
    sum_yd2 = torch.where(valid, ctx_detrended ** 2, 0.0).sum(
        dim=-1, keepdim=True)
    var_det = torch.clamp_min(
        sum_yd2 / torch.clamp_min(n_v, 1.0) - mean_yd ** 2, 0.0)
    std_det = torch.sqrt(var_det)
    apply_detrend = std_det < 0.5 * std_orig
  return m_trend, c_trend, apply_detrend


def build_inputs(tgt: torch.Tensor, cov: torch.Tensor):
  """把 (b,ctx) target + (b,4,ctx) covariates 变成 decode 等价的 forward 输入.

  左 pad 到 32 倍数 (mask=True), horizon 30 -> stitched 64 (2 patches).
  返回 (inputs dict, cpm mask, meta).
  """
  b = tgt.shape[0]
  dev = tgt.device
  p = 32
  if tgt.dim() == 2:
    tgt = tgt[:, None, :]                     # (b,1,ctx)
  pad = (p - tgt.shape[-1] % p) % p
  if pad:
    tgt = nn.functional.pad(tgt, (pad, 0))
    cov = nn.functional.pad(cov, (pad, 0))
  context = tgt.shape[-1]
  n_ctx = context // p
  extract_len = min(2 * p, 64)                    # 64, use_stitching
  overlap = extract_len - p                       # 32
  num_forecast = max(math.ceil((HOR - overlap) / p), 1)  # 1 @ horizon 30
  n_hor = num_forecast + (64 // p) - 1            # 2
  hor_pad = n_hor * p - HOR                       # 34

  ctx_vals = torch.cat([tgt, cov], dim=1)         # (b, 5, context)
  ctx_masks = torch.zeros_like(ctx_vals, dtype=torch.bool)
  if pad:
    ctx_masks[:, :, :pad] = True

  m_t, c_t, apply_dt = detrend_constants(ctx_vals, ctx_masks, context)
  t_ctx = torch.arange(-(context - 1), 1, dtype=torch.float32, device=dev)
  ctx_vals = torch.where(
      apply_dt, ctx_vals - (m_t * (t_ctx / context)[None, None, :] + c_t),
      ctx_vals)
  ctx_vals = torch.where(ctx_masks, 0.0, ctx_vals)

  hor_vals = torch.zeros(b, 5, n_hor * p, device=dev)
  hor_masks = torch.ones(b, 5, n_hor * p, dtype=torch.bool, device=dev)
  all_v = torch.cat([ctx_vals, hor_vals], dim=-1)
  all_m = torch.cat([ctx_masks, hor_masks], dim=-1)
  nv = all_v.shape[1]
  values = all_v.reshape(b, nv, -1, p)
  masks = all_m.reshape(b, nv, -1, p)
  pit = torch.ones(b, nv, n_ctx + n_hor, dtype=torch.bool, device=dev)
  cpm = torch.zeros(b, n_ctx + n_hor, dtype=torch.bool, device=dev)
  cpm[:, n_ctx:] = True

  inputs = {"values": values, "masks": masks, "patch_is_target": pit}
  meta = dict(n_ctx=n_ctx, n_hor=n_hor, hor_pad=hor_pad, pad=pad,
              context=context, m=m_t, c=c_t, apply=apply_dt)
  return inputs, cpm, meta


def horizon_logits(model, inputs, cpm, meta):
  """forward + stitch + slice HOR + 加回趋势, 输出 (b, 5, 30, q)."""
  out = model(inputs, freeze_after=None, patch_cpm_mask=cpm)
  logits = out["logits"]                        # (b,5,n,64,q)
  nc, eh = meta["n_ctx"], meta["n_hor"]
  idx = nc - 1 + torch.arange(1, device=logits.device)
  patch_preds = logits[:, :, idx, :, :]         # (b,5,1,64,q)
  from timesfm3.torch.util import stitch_patches
  stitched = stitch_patches(patch_preds, 32)    # 1 patch -> identity
  hl = stitched[:, :, :HOR, :]
  t_f = torch.arange(1, HOR + 1, dtype=torch.float32, device=hl.device)
  trend = (meta["m"] * (t_f / meta["context"])[None, None, :]
           + meta["c"])                          # (b,v,30)
  trend = torch.where(meta["apply"], trend, torch.zeros_like(trend))
  hl = hl + trend[:, :, :, None]
  return hl


def pinball(pred: torch.Tensor, target: torch.Tensor,
            qs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
  """pred (b,30,q), target (b,30) -> 分位均值 pinball (与 eval 点预测一致)."""
  q = torch.tensor(qs, dtype=pred.dtype, device=pred.device).view(1, 1, -1)
  err = target.unsqueeze(-1) - pred
  return torch.maximum(q * err, (q - 1) * err).mean()


# ---------------------------------------------------------------- LoRA
def attach_lora(model: nn.Module, rank: int = 8, alpha: int = 16,
                scope: str = "transformer_stack") -> list[str]:
  """给 scope 下 in/out>=256 的 nn.Linear 挂 LoRA (B 零初始化).

  返回被包裹层名列表, 存 ckpt 供严格重载.
  """
  wrapped = []
  for name, mod in model.named_modules():
    if not isinstance(mod, nn.Linear):
      continue
    if scope and not name.startswith(scope):
      continue
    if mod.in_features < 256 or mod.out_features < 256:
      continue
    base = mod
    A = nn.Parameter(torch.zeros(rank, mod.in_features,
                                 dtype=mod.weight.dtype, device=mod.weight.device))
    B = nn.Parameter(torch.zeros(mod.out_features, rank,
                                 dtype=mod.weight.dtype, device=mod.weight.device))
    nn.init.kaiming_uniform_(A, a=5 ** 0.5)
    nn.init.zeros_(B)
    scale = alpha / rank
    orig_fwd = base.forward

    def make(m, of, s):
      def fwd(x, *a, **kw):
        return of(x, *a, **kw) + s * ((x @ m.lora_A.t()) @ m.lora_B.t())
      return fwd

    base.lora_A = A
    base.lora_B = B
    base._lora_scale = scale
    base._lora_orig_forward = orig_fwd
    base.forward = make(base, orig_fwd, scale)
    wrapped.append(name)
  return wrapped


def merge_lora(model: nn.Module) -> int:
  """把 LoRA 增量并进 base 权重并解除包裹 (推理零开销, 可直接 predict_batch)."""
  n = 0
  with torch.no_grad():
    for mod in model.modules():
      if isinstance(mod, nn.Linear) and hasattr(mod, "lora_A"):
        mod.weight.add_(mod._lora_scale * (mod.lora_B @ mod.lora_A))
        del mod.lora_A, mod.lora_B, mod._lora_scale
        mod.forward = mod._lora_orig_forward
        del mod._lora_orig_forward
        n += 1
  return n


def unmerge_lora(model: nn.Module) -> None:
  """把 merge 后的权重减回 LoRA 增量并重新挂包裹 (供 resume 后重新训练)."""
  for mod in model.modules():
    if isinstance(mod, nn.Linear) and hasattr(mod, "lora_A"):
      with torch.no_grad():
        mod.weight.sub_(mod._lora_scale * (mod.lora_B @ mod.lora_A))


def lora_state(model) -> dict[str, torch.Tensor]:
  return {k: v.detach().cpu() for k, v in model.state_dict().items()
          if "lora_" in k}


def load_lora(model, sd: dict[str, torch.Tensor], strict=True) -> None:
  cur = {k: v for k, v in model.state_dict().items() if "lora_" in k}
  if strict:
    missing = set(cur) - set(sd)
    extra = set(sd) - set(cur)
    if missing or extra:
      raise RuntimeError(f"LoRA keys mismatch missing={sorted(missing)[:4]} "
                         f"extra={sorted(extra)[:4]}")
  full = model.state_dict()
  full.update({k: v.to(full[k].device) for k, v in sd.items()})
  model.load_state_dict(full)


def save_ckpt(path, model, opt, step, losses, times, args) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  torch.save({
      "step": step,
      "lora": lora_state(model),
      "opt": opt.state_dict() if opt is not None else None,
      "losses": losses,
      "times": times,
      "args": vars(args),
  }, path)


# ---------------------------------------------------------------- parity
@torch.no_grad()
def parity_check(spec: Spec, fc, model, n: int = 3, seed: int = 0,
                 dev: torch.device | None = None):
  """我的可微路径 (eval 模式) vs fc.predict_batch: 应逐点一致 (LoRA B=0 时)."""
  rng = np.random.default_rng(seed)
  sel = rng.choice(len(spec.anchors), size=n, replace=False)
  model.eval()
  worst = 0.0
  for j in sel:
    i = int(spec.anchors[j])
    w = int(spec.W[j])
    t, c = spec.window(i, w)
    t = _linear_interpolation(t[None, :])
    c = _linear_interpolation(c)
    tt = torch.from_numpy(t).float()          # (1,ctx)
    cc = torch.from_numpy(c).float()[None]    # (1,4,ctx)
    if dev is not None:
      tt, cc = tt.to(dev), cc.to(dev)
    inputs, cpm, meta = build_inputs(tt, cc)
    hl = horizon_logits(model, inputs, cpm, meta)[0, 0]      # (30,q)
    mine = torch.sort(hl, dim=-1).values.mean(dim=-1).cpu().numpy()

    out = list(fc.predict_batch(
        contexts=[t[0]], horizon=HOR, past_only_covariates=[c],
        past_future_covariates=None, return_quantiles=True,
        use_symmetric_averaging=False, make_positive=False, use_znorm=False,
        padding_mode="none", sort_quantiles=True))
    ref = np.asarray(out[0].quantiles).mean(axis=1)          # (30,)
    d = float(np.abs(mine - ref).max())
    worst = max(worst, d)
    print(f"  anchor {i} W={w}  max|mine-ref|={d:.3e}")
  model.train()
  return worst


# ---------------------------------------------------------------- train
def make_refine_gradsafe() -> None:
  """把 CPM iterative RevIN refine 的输出 detach.

  该函数 (cpm_revin_refine.py) 只为推理设计: torch.where(n==0,...) 与
  sqrt(0) 在 forward 被守护, 但 backward 会算 0/0 -> 全部梯度 NaN.
  detach 后 forward 与 eval decode 完全一致 (parity 不变), 反向只走
  revin 乘法主路径, refine 统计量按常数处理 (EM 式近似, 对 LoRA 微调无害).
  """
  from timesfm3.torch import cpm_revin_refine as cpm_lib
  orig = cpm_lib.cpm_iterative_revin_refine

  def safe(*a, **kw):
    with torch.no_grad():
      mu, sig = orig(*a, **kw)
    return mu.detach(), sig.detach()

  cpm_lib.cpm_iterative_revin_refine = safe


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--steps", type=int, default=100)
  ap.add_argument("--batch", type=int, default=8)
  ap.add_argument("--lr", type=float, default=1e-4)
  ap.add_argument("--rank", type=int, default=8)
  ap.add_argument("--alpha", type=int, default=16)
  ap.add_argument("--save_every", type=int, default=100)
  ap.add_argument("--ckpt_dir", default=DEFAULT_CKPT_DIR)
  ap.add_argument("--resume", action="store_true")
  ap.add_argument("--smoke", action="store_true")
  ap.add_argument("--parity", action="store_true")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--bucket_probs", default="",
                  help="如 1024:0.2,2048:0.2,4096:0.3,8192:0.3 (空=默认)")
  ap.add_argument("--mse", action="store_true",
                  help="用分位均值路径的 MSE 代替 pinball")
  ap.add_argument("--auto_batch", action="store_true", default=True,
                  help="按 ctx 长度自动缩 batch (ctx>=1024 线性缩, 下限 2)")
  ap.add_argument("--no_auto_batch", dest="auto_batch", action="store_false")
  ap.add_argument("--device", default="mps")
  args = ap.parse_args()

  if args.smoke:
    args.steps, args.batch, args.save_every = 6, 8, 2
    args.bucket_probs = "288:0.5,512:0.5"

  buckets = (dict((int(a.split(":")[0]), float(a.split(":")[1]))
                  for a in args.bucket_probs.split(",") if a)
             if args.bucket_probs else dict(DEFAULT_BUCKETS))
  dev = torch.device(args.device if torch.backends.mps.is_available()
                     else "cpu")

  t0 = time.time()
  spec = Spec()
  print(f"train 锚 {len(spec.anchors)} (W>=288, 不碰 val/test)  "
        f"device={dev}  加载数据 {time.time()-t0:.1f}s", flush=True)

  from timesfm import TimesFM3Forecaster
  fc = TimesFM3Forecaster.from_pretrained(CKPT, device=str(dev),
                                          per_core_batch_size=2,
                                          local_files_only=True)
  model = fc.model
  make_refine_gradsafe()
  for p in model.parameters():
    p.requires_grad_(False)
  names = attach_lora(model, rank=args.rank, alpha=args.alpha)
  n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
  n_all = sum(p.numel() for p in model.parameters())
  print(f"LoRA rank={args.rank} alpha={args.alpha} 挂 {len(names)} 层, "
        f"可训练 {n_train/1e6:.2f}M / {n_all/1e6:.1f}M "
        f"({n_train/n_all*100:.2f}%), 加载+挂载 {time.time()-t0:.1f}s",
        flush=True)

  opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                          lr=args.lr, weight_decay=0.0)

  start, losses, times = 0, [], []
  if args.resume:
    cands = sorted(glob.glob(os.path.join(args.ckpt_dir, "*.pt")))
    if cands:
      ck = torch.load(cands[-1], map_location="cpu", weights_only=False)
      load_lora(model, ck["lora"])
      if ck.get("opt"):
        opt.load_state_dict(ck["opt"])
      start, losses, times = ck["step"], ck["losses"], ck["times"]
      print(f"resume {cands[-1]}: step {start}, 已存 loss {len(losses)} 条",
            flush=True)

  if args.parity or args.smoke:
    print("parity: 可微路径 vs fc.predict_batch (B=0 应逐点一致)", flush=True)
    worst = parity_check(spec, fc, model, n=3, dev=dev)
    print(f"parity worst max|diff| = {worst:.3e} "
          f"({'OK' if worst < 5e-3 else 'FAIL — 链路不等价!'})", flush=True)

  rng = np.random.default_rng(args.seed + start)
  blens = np.array(sorted(buckets))
  bprobs = np.array([buckets[b] for b in blens])
  bprobs = bprobs / bprobs.sum()

  model.train()
  step = start
  nan_run = 0
  t00 = time.time()
  mem_peak = 0.0
  while step < args.steps:
    sel, tries = [], 0
    want = int(rng.choice(blens, p=bprobs))
    # 长上下文自动缩 batch (激活量 ∝ b×n_patches), 保护 16GB 统一内存
    need = args.batch if not args.auto_batch else max(
        2, min(args.batch, args.batch * 1024 // want))
    while len(sel) < need and tries < 4000:
      j = int(rng.integers(0, len(spec.anchors)))
      if spec.W[j] >= want:
        sel.append(j)
      tries += 1
    if len(sel) < need:
      continue
    tg, cv, ys = [], [], []
    for j in sel:
      i = int(spec.anchors[j])
      t, c = spec.window(i, want)
      tg.append(torch.from_numpy(_linear_interpolation(t[None, :])).float())
      cv.append(torch.from_numpy(_linear_interpolation(c)).float())
      ys.append(spec.truth(i))
    tgt = torch.stack(tg).to(dev)               # (b,ctx)
    cov = torch.stack(cv).to(dev)               # (b,4,ctx)
    y = torch.from_numpy(np.stack(ys)).float().to(dev)

    inputs, cpm, meta = build_inputs(tgt, cov)
    hl = horizon_logits(model, inputs, cpm, meta)[:, 0]   # (b,30,q)
    if args.mse:
      loss = ((hl.mean(-1) - y) ** 2).mean()
    else:
      loss = pinball(hl, y)
    if not torch.isfinite(loss):
      nan_run += 1
      print(f"step {step}: loss NaN/Inf ({nan_run} 连续), 跳过", flush=True)
      if nan_run >= 5:
        raise RuntimeError("连续 5 个 NaN batch, 终止 — 检查梯度/数据")
      continue
    nan_run = 0
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0)
    if not torch.isfinite(gnorm):
      raise RuntimeError(f"step {step}: grad norm {gnorm} 非有限 — 反向仍有 NaN 源")
    opt.step()

    losses.append(float(loss.item()))
    step += 1
    if hasattr(torch, "mps"):
      mem_peak = max(mem_peak, torch.mps.driver_allocated_memory() / 2**30)
    if step % 10 == 0 or step == start + 1 or step == args.steps:
      el = time.time() - t00
      sps = (step - start) / el
      print(f"step {step}/{args.steps}  loss {np.mean(losses[-10:]):.4f}  "
            f"{1/sps:.2f}s/step  peak_mem~{mem_peak:.2f}GB", flush=True)
    if args.save_every and step % args.save_every == 0:
      p = os.path.join(args.ckpt_dir, "latest.pt")
      save_ckpt(p, model, opt, step, losses, times, args)
      print(f"  saved {p} (step {step})", flush=True)

  total = time.time() - t00
  print(f"\nsteps {start}->{step}  loss 首5 {np.mean(losses[:5]):.4f} "
        f"末5 {np.mean(losses[-5:]):.4f}  总耗时 {total:.1f}s  "
        f"peak_mem~{mem_peak:.2f}GB", flush=True)
  save_ckpt(os.path.join(args.ckpt_dir, "latest.pt"), model, opt, step,
            losses, times, args)
  with open(os.path.join(args.ckpt_dir, "train_log.json"), "w") as f:
    json.dump({"steps": step, "losses": losses, "seconds": total,
               "peak_gb": mem_peak, "args": vars(args),
               "lora_layers": len(names),
               "trainable_M": n_train / 1e6}, f, ensure_ascii=False, indent=1)
  print("done", flush=True)


if __name__ == "__main__":
  main()
