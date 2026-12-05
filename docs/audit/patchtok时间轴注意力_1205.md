# 预注册: PATCHTOK 时间轴 patch 注意力（通道轴→时间轴）— 12/05

## 动机（用户令"换别的注意力"）
此前 100+ 臂全部在通道轴注意力（6 token）+实例注入内打转。时间轴（PV 窗口切 19 patch token 进
encoder, TimeXer 式）是整轴未测维度。机制代码 expAB 时代已验证、审计已修线; 本次修复 SSB 偏置
构造对 patch 列的硬编码（零偏置列数=t.shape[1]−8, feature token 恒在 idx C）。烟测过。

## 判级
- env: `PATCHTOK=1 SSB=1 SSBPART=both FLOOR=1 HQRY=2 SEED=0 PATCHL=12 PSTRIDE=6`（SOTA 栈配对）。
- vs SSB s0 0.7806: ≥+0.004 → 时间轴存活（随后去留 SSB 的 2×2）; 带内 → 时间轴与通道轴冗余; 负 → 封卷。
- 预算: 1 次 test 读数（用户令授权链）。
