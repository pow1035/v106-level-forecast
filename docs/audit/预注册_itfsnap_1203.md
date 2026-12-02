# 预注册 itfsnap: 训练内快照集成（2026-12-03，点火前锁死）

> 家族先例: SNAPK/f1dsw（LoopFormer 上 +0.006）；ITF 从未跑过。副本 /tmp/v106_itf_snap.py（e3 副本派生）。

## 机制（训练侧方法创新，第 7 臂）
同一训练保存最后 K=6 个 epoch 的模型快照（内存态，不落盘），推理时对 K 个快照各做 test 前向后取均值 mp——**单次聚合 test 读数**（val 硬门照旧对 best_val 生效；快照选择不碰 test）。

## 臂定义
`itfsnap_s0`: itfhq 配置逐字 + SNAPSHOT=6，SEED=0。

## 判据
1. val 门机械化（≥0.7416205）。
2. 主判据: 快照均值 mp vs itfhq_s0 配对块级 CI 三级判级。
3. 附加披露: 快照均值 vs 该 run 的 best-ckpt 单点（同一次训练内的配对，零种子混杂）。
4. 正向 → 与 6 种子集成叠加进 fuse6 池；负 → 方法封卷。
5. test 单发: 聚合向量一次。

## 产物
`itrfeat_itfsnap_s0_结果.json`（含快照均值与 best 单点双数字）

## 追加双臂（2026-12-03 注册，先于点火）
- **`itfgrp_s0`（token 化轴架构创新，第 8 臂）**: FGROUP=1——330 维单特征 token → 6 个统计类型 token（每类型 55 维跨全通道，共享投影），注意力可按统计类型特化。reshape 在 train-only z-score 与 NFEAT 之后（smoke 已验证修两轮的 shape/归一语义）。判据 = vs itfhq_s0 配对块 CI 三级。
- **`itfswa_s0`（权重空间 SWA，第 9 臂）**: SNAPSHOT=6 的 state_dict 数值平均 → 单一模型 → 确定性一次前向（与已死的预测均值 snap 互补的权重空间形态）。判据同上。

## 追加：`itfmq_s0` 超完备查询银行（2026-12-03 注册，先于点火；MIMO 臂与 QBANK 机制重合已合并）
QBANK=3——每 horizon 3 个独立初始化查询，教师注入铺展到全部查询，残差取组内均值。DETR 超完备查询实践；锚定在已证组件（查询读出 +0.035）的容量扩展。判据 = vs itfhq_s0 配对块 CI 三级；QBANK 训练后无组内分化（组间相关性→1）则报"未分化"。MIMO 单网集成 v1 与 QBANK 同构，合并不单列。

## 追加：`itftia_s0` 时序 token 内部注意力 TIA（2026-12-03 注册，先于点火；第 10 臂，encoder-attention 大贡献主攻）
机制：窗口 [B,120,C] → Linear(C→64) → 时序自注意力(4头, 120步全双向, 无mask—窗口全为≤τ历史) → 时间均值池化 → Linear(64→C) → **零初始化**并联加回窗口 → 标准 embed。攻击点 = Linear(120→D) 顺序盲缺陷；天花板证据 = 手工统计 token +0.041（learned 统计的预期收益来源）。ep0 逐位=基线（零初始化）。判据 = vs itfhq_s0 配对块 CI 三级；TIA 分支权重范数激活核查。
