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

## 产物
`itrfeat_itflk720_s0_{npz,结果.json}` / `itrfeat_itfmloss_s0_{npz,结果.json}` 常规三件套 + 本文档判决追加 + results_itf.tsv + 协同板。
