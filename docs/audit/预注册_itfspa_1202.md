# 预注册 itfspa: FAiT (I−A)V 互补滤波器组谱门控（2026-12-02，点火前锁死）

> 文献锚: docs/lit/文献_encoder机制_1202.md 候选 1（FAiT，arXiv:2606.01306——唯一有"iTransformer 即插即用正收益"一阶证据的候选）。副本 /tmp/v106_itf_spa.py（5 处 exact patch，py_compile 过，**单层 parity PASS max|diff|=0.0**：gh=0 时 SpaLayer 输出逐位等于标准 attention）。

## 机制（encoder 内部，本会话第 2 个自研变体）
SpaLayer 手动注意力：`out = proj(A·V) + gh((I−A)V)`，gh 零初始化 → ep0 逐位等于标准 encoder（函数级；权重 init 流与正典不同——披露为 init 抽签分量）。低通流 = 跨 token 共识（Dirichlet 能量最小化），高通流 = token 特异性偏差（能量最大化），门控注入由 gh 学习。绕开死因论证见文献报告③。
**对 FAiT 原文的偏离（声明）**: 单门近似——只学高通门 gh，低通流恒通（原文双门 G_L/G_H）；保 ep0 逐位等价优先，双门变体留作后继臂。

## 臂定义
`itfspa_s0`: floor+HQRY=2 配置逐字（同 itfhq 正典）+ `SPA=1`，DO=0.1（无 attn_mask，MPS 安全），SEED=0。

## 判据（数字落地前锁死）
1. val 硬门机械化（≥0.7416205）。
2. 主判据: vs itfhq_s0（0.7724）同帧配对块级 CI（rng0 B=10000）三级判级；**分母披露**: 本臂 ep0 函数=基线但 init 抽签不同——若 Δ<0，先查逐块结构与 SPA 层门范数再下"设计死"结论（循环节拍：坏结果→代码 vs 设计归因）。
3. 机理核查（GRAY/PASS 时必做）: gh 权重范数逐层落盘——门是否真的打开（全零=机制未激活，臂作废重报）；逐 horizon R² 分解验证增益非高频均值再分配（文献报告⑤(b) 风险项）。
4. 升级条款: GRAY/PASS 且 Δ>0 → s1 复跑，2/2 同向才 commit 正结果；DEAD 且 gh 范数非零 → 归因设计层封卷。
5. test 单发: 终点一次。

## 产物
`itrfeat_itfspa_s0_结果.json` + npz + gh 范数落盘 /tmp/v106_itfspa_ghnorm.json。
