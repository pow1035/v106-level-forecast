# 预注册 itfdiff: 差分注意力（Differential Transformer，ICLR 2025）（2026-12-02，点火前锁死）

> 文献锚: docs/lit/文献_encoder机制_1202.md 候选 2（arXiv:2410.05258，公式逐字核验；时序/变量 token 轴应用为文献空白）。副本 /tmp/v106_itf_diff.py（5 处 exact patch，py_compile 过，SMOKE 管线通）。

## 机制（encoder 内部，本会话第 6 个架构创新）
DiffLayer：每头双组 Q/K 各自 softmax 后按可学习 λ 相减（`softmax(Q₁K₁ᵀ/√d) − λ·softmax(Q₂K₂ᵀ/√d)`，λ = exp(λ_q1·λ_k1) − exp(λ_q2·λ_k2) + λ_init，λ_init 按层号 0.8/0.66），对消两图共有的伪相关注意力质量；逐头 RMSNorm × (1−λ_init)。动机：55 通道工业场的瞬时共动伪相关（共模噪声）在 6-token 注意力里表现为虚假对，差分恰是对消机制，与已死机制（熵正则/路由/patch）全部不同源。

## 对原文的偏离（声明）
① head 数减半 + dh 内前后半切分近似原文的 2d 投影（参数量减半变体，proj 输入 D/2）；② DO 作用于差分后的注意力图；③ 无逐头 RMSNorm 的 GN 实现（手写 RMSNorm 对 head 内 half 维）。

## 臂定义
`itfdiff_s0`: itfhq 配置逐字 + `DIFF=1`，DO=0.1，SEED=0。

## 判据（数字落地前锁死）
1. val 硬门机械化（≥0.7416205）。
2. 主判据: vs itfhq_s0（0.7724）同帧配对块级 CI 三级判级。
3. 激活核查（必做）: λ 参数逐层落盘——λ 偏离 λ_init 的幅度（若 ≈0 = 差分未生效，臂降级"未测试"+复活前置）。
4. 升级条款: GRAY/PASS 且 Δ>0 → s1 复跑 2/2 同向才 commit；DEAD 且 λ 已漂移 → 设计层封卷；DEAD 且 λ 未动 → 未测试归档。
5. test 单发: 终点一次。
6. 本臂无 ep0 等价性（差分在 init 即非恒等）——与 SOTA 的差含 init 抽签分量，如实披露。

## 产物
`itrfeat_itfdiff_s0_结果.json` + npz + /tmp/v106_itfdiff_lam.json。
