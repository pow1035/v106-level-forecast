# itfabhq（tag=itfab_s0，PATCHTOK=1）判死归因审计 — 代码 bug vs 设计 bug

**对象**：`itfab_s0` test 0.7507425 vs 对照 `itfhq_s0` 0.7723936（Δ **−0.021651**）。被审副本 `/tmp/v106_itf_e3.py`；对照正典 = 同文件 `PATCHTOK=0`（itfhq 三种子 0.7724/0.7642/0.7704，均值 0.7690±0.0035，checkpoint 键集证实三种子均为 HQRY=2/PATCHTOK=0，`ckpt_keys.out`）；patch 机制出处参照 `/Users/c/v106_github/handoff_mac_1202/scripts/v106_loopformer_expab.py`（EXP-B）。审计全程只读（仅写本目录 `/tmp/v106_audit_patch/`）。

---

## 总判决：**设计 bug（真阴性）——patch 轴在 ITF 帧无净益且成本翻倍，判死成立；不存在能制造假阴性的代码缺陷**

四条支柱：

1. **实现与 expAB 正典逐字等价、数值验证全 PASS**（必查 1）：patch 提取两行代码逐字相等，19 个 patch 切片逐位正确、无未来越界、token 拼装正确。没有任何"实现错了导致白挨一刀"的空间。
2. **恶化是结构化的，不是噪声**（必查 2）：占 test 锚 **91.6%** 的两个大块（36：−0.0433、43：−0.0089）与块 7（−0.0304）同向恶化，改善只来自 5.0% 锚的小块（8/20/39）；val 侧一致（itfab best_val 0.7526 < 三个对照 0.7550/0.7579/0.7589）；恶化签名是**读出衰减**（mp~mt 斜率 0.7509 vs 0.7702，corr(mp,mt) 0.8764 vs 0.8885，SSE +9.5%），即 19 个 patch token 把 6→25 个 token 后稀释了读出信号——这正是"机制在此帧有害"的指纹，而非数值错误的指纹。任务书给的 CI 跨零豁免条款（"CI 跨零且逐块无结构化恶化 → 倾向代码 bug"）**不适用**：CI 确实跨零（复算 [−0.0408,+0.0535]），但结构化模式存在。
3. **MPS 绞锁 = 偶发，与 patch 轴无因果证据**（必查 3）："非连续 unfold view 进 bmm"嫌疑在算子分解层面不成立；同代码同种子重试完整跑完 10 epoch 且 ep1/ep2 逐位复现；最小复现（真实形状 424 训练步 + 20 个 1024 批 eval + 2000 次隔离 unfold→linear，甚至在另一训练并发 GPU 时）全部存活。
4. **init 抽签混杂存在但量级差一个数量级**（必查 4）：pembed/lnp 插在 hq 模块之前，使 hq/qteach/hattn 共 5 键 init 全部换签（cos(hq0,hq1)=−0.001，即完全无关的抽签）——这是本副本相对 expAB 的一个**真实实现缺陷**（expAB 把 patch 模块建在 hq 之后，刻意避免了这个混杂）。但对照臂种子间全距仅 0.0082，patch 臂低于全部 3 个对照种子，要用换签解释 −0.0217 需要 ~2.5 倍于观测全距的读出抽签效应，且无法解释衰减签名。

**判决边界（如实记录）**：① 6 块配对 ΔR² CI 跨零，"patch 轴有害"是 3/3 种子同向 + val/test 一致 + 结构签名支持的**方向性结论**，不是块级统计显著结论；patch 臂本身 n=1 种子。② Δ−0.0217 的点估计因 init 混杂不是干净的 ceteris paribus 差。若将来要复活该轴，重试前必须修两处（见"修复建议"）；以现有证据（零正信号 + 训练成本 2.2–4.4×），判死维持。

---

## 必查 1：patch 轴实现语义对表 — **PASS**

| 检查 | 结果 | 证据 |
|---|---|---|
| 提取行 vs expAB 逐字 | **代码逐字相等**（含注释也仅差注释文字） | ITF L151-152 vs expAB L346-347：`pt=x[:,:,0].unsqueeze(1).unfold(2,self.pl,self.ps).squeeze(1)` / `t=torch.cat([t,self.lnp(self.pembed(pt))],1)` |
| 切片正确性 | `patch_i == x[6i:6i+12]` 逐位 True，19 个 = (120−12)/6+1 | cpu_check `[T1][T1b]` |
| 覆盖/越界 | patch18=[108,120)，最大索引 119 = 窗尾（当前时刻 τ），**无未来越界** | `[T1c]` PASS |
| 重叠 | stride 6 < length 12 → 相邻 patch 重叠 6 步（50% 重叠）。**任务书"非重叠错位"措辞不准**，但这与 expAB/TimeXer 式 patch 一致，非缺陷 | `[T1d]` |
| pembed/lnp 维度流 | pembed=Linear(12,512)、lnp=LayerNorm(512)（与 expAB L329 语义等价）；pt[B,19,12]→[B,19,512]→cat 后 [B,25,512] = 5 变量+1 特征+19 patch；变量 token t[:,:5] 与特征 token t[:,5] 逐位未动 | `[T4][T4b]` PASS |
| 实跑一致 | 实跑 checkpoint `itrfeat_itfab_s0.pt` 47 键含 pembed.weight (512,12)，pembed 权重非零（max 0.129，机制真实激活）；对照三种子均无 pembed 键 | `ckpt_keys.out` |
| 全窗归一顺序 | patch 切的是 WN 后 PV 通道（与 expAB 同：x 先窗归一再切），复用两臂同一 WN 语义 | 代码 L144-151 |

复现：`cd /tmp/v106_audit_patch && /Users/c/V106_venv/bin/python -I cpu_check.py`（输出 `cpu_check.out`）。

## 必查 2：逐块解剖 — **恶化集中于大块，均值位移≈0 的重分布型 + 衰减签名**

全局量（复现：`/Users/c/V106_venv/bin/python -I blk_anat.py`，输出 `blk_anat.out`；两个 json 指标逐位复算 Δ=0）：

- ΔR² = **−0.021651**；6 块配对 ΔR² bootstrap（rng0, B=10000, 重采样块池化）CI = **[−0.040802, +0.053492] 跨零**（与任务书 [−0.042,+0.055] 咬合）；正典 ci_blk 口径的逐锚配对 Δmp CI = [−0.004825, +0.009508] raw 跨零。
- **均值位移 vs 重分布**：Δmp 均值仅 **−0.000197 raw**（≈0），但逐锚 std 0.0237、64.3% 锚 |Δmp|>0.01 → 是**重分布恶化**，不是均值位移。
- **重分布有结构，非各向同性**：
  - `d~mt` 斜率 **−0.0193**，corr(Δmp, mt) = **−0.138**；mp~mt 回归斜率 patch 臂 **0.7509** vs 对照 **0.7702**（−2.5% 衰减），corr(mp,mt) 0.8764 vs 0.8885；corr(mp_ab, mp_hq)=0.9870（同主干小幅扰动）；SSE +9.5%，MAE 0.06120 vs 0.05859。
  - 逐 horizon：patch 臂把路径**压平**——前 10 步 +0.00371、后 10 步 −0.00349 raw；h30 ΔR² = 0.5859 vs 0.5944（−0.0085）。

| 块 | n 锚 | R²(patch) | R²(对照) | ΔR²块内 | Δmp均值 | 加权贡献(raw×10⁻⁶·锚) |
|---|---|---|---|---|---|---|
| 7 | 702 | +0.7001 | +0.7305 | **−0.0304** | +0.0204 | +0.0710 |
| 8 | 72 | +0.5112 | +0.3647 | +0.1465 | +0.0233 | +0.0083 |
| 20 | 764 | +0.8306 | +0.8173 | +0.0134 | −0.0021 | −0.0078 |
| 36 | 8203 | +0.6987 | +0.7420 | **−0.0433** | −0.0047 | −0.1925 |
| 39 | 163 | −0.1790 | −0.5982 | +0.4192 | −0.0226 | −0.0183 |
| 43 | 10248 | +0.7931 | +0.8020 | **−0.0089** | +0.0024 | +0.1195 |

恶化三块（7/36/43）合计 **19153/20152 = 95.0% 锚**；改善三块（8/20/39）合计 999 锚（5.0%），且 8/39 都是小样本块。负增益集中在**块 36**（n=8203，41% 锚，块内 ΔR² −0.0433）为最大单项，块 43（51% 锚）小而广。mt 分位分桶显示四个分位桶 patch 臂 R² 全部更低（Q1 0.5698 vs 0.6202、Q4 0.3256 vs 0.3672 等）——**全面小幅变差，不挑工况**。

## 必查 3：MPS 绞锁根因 — **结论：无法复现、偶发；"非连续 stride 进 bmm"嫌疑不成立**

事实链（先修正任务书一处：绞锁点不是 ep1→ep2 之间，而是 **ep2 打印完成之后的 ep3 训练步内**——楔死 log 含 ep1 49s / ep2 63s 两行，mtime 23:00:31，birth 22:58:37，23:00:59 被 kill）：

1. **嫌疑算子分解**：`unfold` view 确实非连续（strides (600,30,5)，`[T1e]`），但 profiler 显示 `Linear(非连续view)` 的 ATen 序列为 `matmul → reshape → clone → mm`——**非连续 view 在进 mm 前已被 reshape→clone 物化成连续副本**，不存在"非连续 stride 操作数直达 bmm"的通路；patch token 经 `torch.cat` 后连续（cat 输出连续），encoder/hattn 内 bmm 输入均连续。复现：`mps_repro.out` 前置 profiler 段。
2. **expAB 对照**：expAB 两行**同样没有** `.contiguous()/reshape`（`[T0d]`）——"expAB 先 copy 所以没炸"的假设不成立；两实现在此完全同构，而 expAB EXP-B 在 MPS 上 3 种子完整跑通（README 正典行）。
3. **数值正确性**：MPS 上 `linear(非连续view)` vs `linear(连续副本)` **max|Δ|=0**（cpu 上 4e-06 float 噪声级）——无 stride 错值。
4. **重试闭合**：kill 后**同代码同种子**原样重试成功，且 ep1/ep2 训练指标逐位复现（0.0038/0.7359、0.0036/0.7434 两 log 相同）→ 训练轨迹确定、损失为零；若存在确定性 stride bug，重试必在同一点复挂。
5. **最小复现尝试（真实形状 B=256/T=25/D=512/EL=2，floor+HQRY+patch 全开）**：424 训练步（1 epoch 当量）+ 20 个 1024 批 eval + 2000 次隔离 unfold→linear 循环**全部存活**——而且是在另一臂（itfbias）并发占用同一 MPS 设备时跑的。复现：`cd /tmp/v106_audit_patch && BUDGET_S=240 /Users/c/V106_venv/bin/python -I mps_repro.py`（输出 `mps_repro.out`，含 watchdog，后台 400s 上限）。
6. **并发假设也被排除**：精确文件时间戳显示楔死跑（22:58:37–23:00:59）与重试跑（23:00:59–23:13:57）期间**都没有**其他 MPS 训练进程（itfhq_s2 22:55:30 已结束，itfbias 23:18:10 才启动）——两次都是独占，故"多进程并发 MPS 才绞锁"不成立，也不构成楔死/重试的差异因素。

**归因**：`MPSStream::commitAndWait` 卡 bmm 属 macOS MPS command-buffer 类已知偶发绞锁；现有证据（重试闭合 + 424+ 步复现存活 + 无 stride 通路 + 数值逐位正确 + 独占环境下仍发生）**无法复现、判偶发**，与 patch 轴代码无已证因果。成本事实仍需记录：patch 臂 64–109s/epoch vs 对照 24–28s/epoch（2.6–4.4×），总训练 777.8s vs 358.7s（2.2×）。

**一行修复建议（保险，非必须）**：`pt=x[:,:,0].unsqueeze(1).unfold(2,self.pl,self.ps).squeeze(1).contiguous()`（12×19 float/样本，开销可忽略，彻底消除 stride 类嫌疑）；流程建议：下次绞锁先 `sample <pid>` + `lsof` 留证再 kill，并考虑对该臂的关键 run 关闭其他 GPU 任务。

## 必查 4：init 抽签量化 — **混杂证实存在（FAIL 级发现，但量级不足以翻案）**

复现：`cpu_check.py [T2]-[T3]`。用 `torch.manual_seed(0)` 在同文件 ITF 类（ast 提取，避免执行训练脚本）下重建 PATCHTOK=0/1 两配置（D=512, EL=2, FLOOR, HQRY=2，与实跑同构）：

- 键集：43 vs 47 键（差集=pembed/lnp 4 键）；**38 键逐位相等**（embed/fembed/ln/lnf/enc×2/head/hhead 零init/hattn 两个零偏置——骨架完全同 init）。
- **5 键不同**：`hq`、`qteach.weight/bias`、`hattn.in_proj_weight`、`hattn.out_proj.weight`——**整条 hq 读出链换签**。||hq₁−hq₀||/||hq₀|| = **1.4175**，cos(hq₀,hq₁) = **−0.0013**（≈0，即两次独立抽签）；同配置重复构建逐位一致（抽签可复现）。
- 根因：ITF 副本把 pembed/lnp 建在 hq 模块**之前**（L133-135 vs L137-140），1 个 Linear(12→512) 的 RNG 消耗使后续全部错位；**expAB 把 patch 模块建在 hq 之后（L329 > L307-318），刻意避免了这个混杂**——这是本副本相对参照实现的真实代码级缺陷（梯度：审计级，非致命级）。
- 量级判定：对照臂（含全套 init 抽签方差）三种子全距仅 **0.0082**（0.7642–0.7724，pop std ±0.0035）；patch 臂 test 低于**全部三个**对照种子（−0.0217/−0.0134/−0.0197）且 val best 同样低于全部三个（0.7526 < 0.7550/0.7579/0.7589）。要用换签解释 −0.0217，需要读出抽签效应 ~2.5× 对照全距，且无法解释衰减签名与 95% 锚的大块同向恶化 → **混杂不能翻案，但使 −0.0217 的点估计不干净**。

## 必查 5：判决复核 — **设计 bug，判死有效（真阴性）**

按任务书判据表逐项：CI 跨零（✓ 存在）**且**逐块无结构化恶化模式（✗ 不成立——95% 锚的三块同向恶化 + val 4/4 一致 + 衰减签名）→ 判据的"倾向代码 bug"豁免**不触发**。反证代码 bug 的三个"假阴性制造机制"全部排除：实现错误（必查 1 全 PASS）、MPS stride 错值/绞锁影响指标（必查 3：重试闭合、数值逐位一致、绞锁只吃墙钟不影响最终数字）、init 混杂（必查 4：方向可解释但量级差一个数量级）。而"设计有害"的证据链完整：patch 轴把 encoder token 从 6→25（76% 是 patch token），读出信号被稀释（mp~mt 斜率 −2.5%、corr −1.2pp），代价 2.2–4.4× 训练时长，在 ITF 帧三个对照种子上零正信号——与 expAB 在 LoopFormer 帧的 +0.0095~+0.0187（hq+patch 捆绑 vs RESID=1 ctrl，3/3 正）相对照，**patch 轴的价值是帧依赖的**，在本帧为净负。

**修复建议（若将来复活该轴，重试前必须）**：
1. 把 `pembed/lnp` 模块创建移到 hq 模块之后（对齐 expAB L329 位置），消除 hq init 换签——恢复同种子 ceteris paribus 配对；
2. unfold 后 `.contiguous()`（必查 3 一行建议）；
3. 至少 2 种子复跑（现判死基于 patch 臂 n=1）。

## 审计产物与复现命令（全程只读，脚本与输出均在 /tmp/v106_audit_patch/）

| 产物 | 内容 | 复现命令 |
|---|---|---|
| `blk_anat.py` / `.out` | 必查 2 全部数字（含 json 逐位复算、6 块解剖、两种 CI、衰减诊断） | `cd /tmp/v106_audit_patch && /Users/c/V106_venv/bin/python -I blk_anat.py` |
| `cpu_check.py` / `.out` | 必查 1 语义对表 + unfold 数值验证 + 必查 4 init 抽签量化 | `cd /tmp/v106_audit_patch && /Users/c/V106_venv/bin/python -I cpu_check.py` |
| `mps_repro.py` / `.out` | 必查 3 最小复现（含 watchdog，可安全重跑） | `cd /tmp/v106_audit_patch && BUDGET_S=240 /Users/c/V106_venv/bin/python -I mps_repro.py` |
| `ckpt_keys.out` | 实跑 checkpoint 键集（itfab 47 键含 pembed；itfhq 三种子 43 键无 pembed） | 见文件内脚本 |
| `canon.out` | 对照正典统计（0.7690±0.0035、全距 0.0082、3 种子 Δ） | 见文件内脚本 |
| profiler/D 段 | ATen 分解（matmul→reshape→clone→mm）与 MPS 数值一致性 | 见 `mps_repro.out` 与报告必查 3 |

—— 独立审计 agent，2026-12-02
