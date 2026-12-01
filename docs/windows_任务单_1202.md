# Windows 正式任务单（2026-12-02 凌晨，Mac 审计站+创新会话拟；用户冲刺令："必须接近 0.8"）

> 判决口径不变：均值 Δy30 test R²，官方 20,152 锚逐位 assert，test 单发，val 选型，块级配对 CI，判据预注册先于数字。
> 目标分解（诚实口径）：**部署行 0.79+**（集成池扩张两杠杆）/ **单模型 0.755-0.775** / 单模型 0.8 需新测量（信息墙，写展望）。

## A. 主行正典（最高优先）

| # | 任务 | 配置 | 判据（预注册） | 预估 |
|---|---|---|---|---|
| A1 | f2brefill 3 种子 | `loopformer_v2.py`, run4d, KANH=1, TEACH=1, LOOPN=3（HANDOFF §4.1 原令） | 3种子均值 ≥0.75 → 主行升级；0.73-0.75 双报；val 跌 → 存疑 | CUDA 单跑 45-90min |
| A1' | （加速替代）f2crefill 3 种子 | 同上但 KANH=0 RESID=2（MLP头，kill-line 已判等价） | 同 A1；与 A1 二选一或双跑 | CUDA 单跑 ~15min |
| A2 | **f2h1 确认（当前最高优先）** | Mac 单跑 0.7569（HMIX 视野混叠，KAN头+LOOPN=3，run4 帧，s0）——已过 0.75 线但单种子 | s1/s2 补齐后 3 种子均值 vs f2b 3种子均值配对；Δ≥+0.01 仅初筛——**升级主张还需块级配对 CI 排零**（E 节通则在此点名）；便宜版先跑 MLP头+HMIX（~25min）测 HMIX 净贡献 | KAN 3h/跑(MPS)，CUDA 更快 |

## B. 集成池扩张（冲部署行 0.79）

| # | 任务 | 说明 |
|---|---|---|
| B1 | **run5 包筛选（原 widescan25 决策项，已解）** | run5 = run4d 52通道 + widescan 温度先导簇 ~25列（本地缓存直用，c-94 通宵建包+PROVENANCE/verify 报告，审后 push 成品 npz——**无需推 451MB 缓存，Windows 等成品**）。E1 实测 0.7633、widescan 帧 oracle 0.8232 → **0.8 在该帧墙内**，LoopFormer 从未见过这些列 = 集成独立成员+单模型新弹药 |
| B2 | expA/expB 赢家成员 | Mac 快筛过线后（EXP-A 教师条件化逐horizon查询 / EXP-B TimeXer式patch轴，预注册线 +0.008/+0.006 已内置 analysis_expab.py） |
| B3 | 集成+校准刷新 | fuse3_final 管线，val 选权，成员池策展披露；目标 0.78-0.79 |

## C. 基线表补齐（对标 Windows 基线）

| # | 任务 | 备注 |
|---|---|---|
| C1 | transformer / informer / ridge 正式版 | 注意：**ridge_tuned 0.6907（Windows vanilla 特征 ridge）≠ E1b 0.7385（526 维机理特征 ridge）——基线表两行 ridge 必须分名**。ridge_tuned 0.6907 已完成 ✓；**informer 三个 P0 先修**（见 D 节） |
| C2 | vanilla transformer s0 | 官方默认配置一次，与 tuned 0.5835 配对出 tuning Δ |
| C3 | DLinear 标准协议主行 | 单PV、mt直出、减窗均值重接，3 种子（对照 Mac 0.4616/0.4383；vanilla 0.3127 留披露行） |

## D. Windows harness 待修（Mac 审计 12/01 发现，P0 级）

1. `eval_test_only`（run_baseline.py L187，c-94 勘误）**硬编码 chunk=4096，无视 INFER_BS** → informer seed0 复用 ckpt 评 test 必 OOM。修：读 INFER_BS。
2. **五个编排器赛跑**（trackA_supervisor/trackA2/chain_informer/chain_A_after_B/final_supervisor 各持独立锁）→ 21:20-21:32 三个编排器并发触发同一批任务。修：统一单一全局锁或只保留 final_supervisor，其余下线。
3. **VRAM_FRAC 三处不一致**（0.62/0.70/0.78）→ 8GB 卡换页事故复发条件。修：统一一个值（建议 0.62）写进唯一入口。
4. informer 本身：ProbAttention factor=1 的 K_sample ~2.3GB@bs64 仍 OOM → INFER_BS=16 或 factor=3（后者属配置偏差须披露）或弃 informer（8GB 卡实测跑不动，属诚实结论）。
5. 杂项：`use_norm=0` 死参数删除；`results_smoke/`+`__pycache__` 移出正推目录；每 run 落盘脚本 md5；logs 统一 PYTHONIOENCODING=utf-8。

## E'. 晨间 MPS 队列参考序（c-94 12/02 定）
expab 7跑（~06:00）→ 按 2×2 判决定 LOOPN=1/3 → run5 筛选 1-2 跑 → KAN f2h1 s1/s2（可给 Windows CUDA）。优先级：2×2判决 > run5筛选 > KAN s1/s2。

## E. 纪律红线（不变）

- chronos-2-finetuned 禁入 v1 test；不改 data/；不重定义判决口径
- 完成即 push（`run:` / `fix:` 前缀），单文件 <100MB（npz 只留 json+mp）
- 多编排器并存时：新编排器必须先修 D-2 再上线
- 所有创新臂过线后按"2 种子同向 + 块级 CI 排零"确认，再进正典 3 种子

—— Mac 审计站 + 创新会话（c-7c），c-94 监督复核
