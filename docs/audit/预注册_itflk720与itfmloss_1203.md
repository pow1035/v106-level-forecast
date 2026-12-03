# 追加注册 itflk720 + itfmloss（2026-12-03，先于点火锁死；检索值轴封卷后的下一条创新轴）

## 动机（相位饥饿 → 长窗口，机制级）
- **相位饥饿诊断**（lit 2609.20193 框架，CPU 谱估计已落数）：分块主周期 **中位 1490 min**（P25/P75=539/5711，n=42 块），正典输入窗口 S=120 min **覆盖 0% 块的主周期**——编码器看不见慢扰动周期的相位；diag 已证"可预报性住在 729 族长记忆工程特征里"（ridge 0.7416 靠长滞后/EMA 特征，网络全部感受野=120 min）。
- **成本结构**：iTransformer 反转骨架嵌入=每通道一条 token（Linear(L→D)），L 120→720 注意力 token 数不变（C+1=6），计算近零增加，只 XT 显存 1.56GB。
- **旧死因不适用声明**：老线 L256 判死（0.5409<0.5636）是老冠军帧（无特征token/无条件化查询/无 ramp path）且 55ch 前时代；ITF 正典帧从未跑过 LOOK>120。本臂 = 单变量假设检验："相位饥饿是网络侧剩余差距的机理成分"。

## 臂 1 `itflk720_s0`（主臂，架构轴）
- e3 副本 /tmp/v106_itf_lk.py，exact-replace 仅 2 处：`HOR=30; SMOKE=...; LOOK=120` 行 → LOOK 环境变量化（默认 120 平位不变）；json model 串加 LOOK{LOOK} 披露。其余逐字同 itfhq_s0 env（FLOOR=1 HQRY=2 FEAT=1 TEACH=0 DATA=run5b SEED=0 D512 EL2 DO0.1）。
- **特征 token 保持 121 窗 6 统计不变**（设计语义=短统计 token + 长原始窗口 token 并存）；feature 窗与原始窗解耦是臂的明确声明。
- 判据：val 门机械化 ≥0.7416205（代码级）；主判决 = vs itfhq_s0 同种子配对 6 块 CI 三级判级；Δ>0 → s1/s2 补种子，2/2 同向 commit 正典化。LOOK=360 仅作 720 资源失败的应急（显存/MPS），不作第二口咬（防 LOOK 网格 val 过拟合）。
- 风险预注册：①窗归一 WN 统计含慢周期 → 输入分布大幅偏移（训练自适应，如实披露）；②20120×5×720 窗含跨 run 边界零填充段（make_w ok 掩码既有语义不变）；③若 val 不涨 → 相位饥饿非绑定约束（330 统计 token + ridge floor 的长特征已携带），轴关闭。

## 臂 2 `itfmloss_s0`（方法轴，度量对齐辅助损失，lk720 之后串行）
- 机制推导：本架构下指标量 mp̂ = anchor_z + tch·mean(wcum) + mean_h(corr) = anchor+tch+mean(corr)（mean(wcum)=1 构造性成立）——**指标只依赖残差头的 30 步均值**，而训练损失只监督逐步 MSE（30 步均匀），从未直接监督该标量。
- 臂定义：`loss = E[:,:,0].pow(2).mean() + LA*(E[:,:,0].mean(1)**2).mean()`，LA=0.3 固定（不 val 调）；exact-replace 1 处 loss 行 + json 披露。ep0 = 基线（corr≡0 时 aux=基线残差平方，与主损失同源非新增噪声源）。
- 与 OMG ω(τ) 死因区分：OMG 重加权逐步（伤 30 步均值依赖的逐步学习）；本臂**加项不减权**，直接监督指标量。
- 判据同臂 1（vs itfhq_s0 配对 CI；Δ>0 → s1/s2）。

## 纪律
各臂 test 单发；预注册先于点火；判据不得事后改；坏结果先归因 subagent；2/2 同向才 commit。

## 追加臂 3 `itfrefine_s0`（读出迭代精化，DETR box-refinement 式，2026-12-03 注册先于点火）
- 机制：30 个 per-horizon 查询读出后，round-2 查询 = q + att（吸收第一轮交叉注意的读出），经独立
  hattn2 再交叉注意 encoder token，hhead2（零初始化）输出残差增量：corr = hhead(att) + hhead2(att2)。
  文献锚：DETR iterative box refinement / DyTR (2502.11800) 查询迭代精化——C1 文献报告认定的残差修正最强先例族。
- 锚定：查询读出组件已证 +0.0347（test 域定价）；本臂 = 已证组件的**深度**扩展。
- 与死臂区分（预注册声明）：MQ 死于查询**槽位扩容**（稀释条件化，QB3 超完备）；本臂查询数不变、
  迭代精化同一组查询；老 loop 死因（+0.0014 平）是 encoder 级重编码，非读出级。
- ep0 逐位 = 正典（hhead2 零初始化；hattn2/hhead2 建于骨架之后，先前模块 init 序不变）。
- 臂定义：e3 副本 /tmp/v106_itf_rf.py，exact-replace 2 处（__init__ KREF 模块 / forward 4 行），KREF=1。
- 判据：val 门 ≥0.7416205 机械化；主判决 vs itfhq_s0 同种子配对 6 块 CI 三级；Δ>0 → s1/s2。
- 风险预注册：①q+att 更新可能稀释条件化（与 MQ 同病灶）——但更新不改查询身份，仅增信息；②round-2
  在短训练中可能学不到（hhead2 范数激活核查入判据：若 hhead2 权重范数 <1e-3 记"未激活"）。

## 产物
`itrfeat_itflk720_s0_{npz,结果.json}` / `itrfeat_itfmloss_s0_{npz,结果.json}` 常规三件套 + 本文档判决追加 + results_itf.tsv + 协同板。

## 判决追加（2026-12-03 12:1x）
**臂 1 `itflk720_s0`：DEAD（负向排零）**。best_val 0.7509（ep9，过 0.7416 门）→ test 单发 **0.7552**；vs itfhq_s0 同种子配对 **Δ=−0.0172，CI[−0.0383,−0.0017] 负向排零**（TC 先例：单种子 CI 排零即判死，不补种子）。LOOK=360 应急条款不触发（资源正常）。**相位饥饿假设在编码器侧被否定**：慢周期原始序列直接进注意力反而有害（−0.017 显著）——与 itfphase 可行性探针（条件化侧边际 +0.0010≈0，点火前否决）合围：**慢周期信息经"330 统计 token + ridge baseline 长特征"路径已充分携带，编码器吃长窗原始序列=稀释窗归一+陈旧分量**。归因 subagent 核查中（零填充混淆定量 + WN 语义 + patch 范围审计），结果将更新本节。LOOK 轴封卷（360 不作第二口咬）。
