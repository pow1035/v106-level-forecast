# 预注册 itfhq 消融族（2026-12-02，点火前锁死；用户指令"对 SOTA 创新点做消融"）

> 对象 = 当前 ITF 正典 itfhq（0.7690±0.0035，3 种子）。三臂各 s0 单发 + 与 itfhq_s0 同种子配对块级 CI（消融不追三种子，与 f2e MOL 消融同款）。每臂 val 硬门 0.7416205 机械化。已有消融（不重跑）：读出机制（itffloor val 0.7397 vs itfhq val 0.7589）、输入帧（w_r1 vs e1run5b 3/3 配对）。

## 臂定义
1. **`itfhq_nofeat_s0`**: itfhq 配置逐字 + `FEAT=0`（无结构化特征 token，变量 token 5 个）→ 定价特征 token 在 floor+HQRY 之上的净贡献。
2. **`itfhq_q0_s0`**: itfhq 配置逐字 + `HQRY=1`（可学习查询，**关 qteach 教师注入**；floor 不变仍携带教师斜坡）→ 定价教师条件化分量。
3. **`itfhq_nofloor_s0`**: `FLOOR=0 FORCEHQ=1`（副本 /tmp/v106_itf_ab4.py，两处 exact patch 已 py_compile）——补 2×2 矩阵第 4 格：无地板 + 纯查询读出（qteach 无 tch 自动关），WN 重接路径 + 查询残差 → 定价地板在查询读出匹配下的价值（f2d 先例 −0.054 是否在 HQRY 形态复现）。

## 判据（数字落地前锁死）
1. 主判据: 每臂 vs itfhq_s0（0.7724）同帧配对块级 CI（rng0 B=10000），三级判级；**消融的"正结果"= 组分净贡献为正**（消融臂 Δ<0 即该组分为正贡献，如实定价格）。
2. val 硬门只对带 floor 臂（1/2）适用；臂 3 无地板无门（其设计语义就是劣于地板）。
3. 2×2 矩阵解读纪律: 四格齐后按"地板×查询"主效应+交互如实分解，不做超出数字的机理叙事。
4. test 单发: 每臂一次。

## 产物
`itrfeat_itfhq_{nofeat,q0,nofloor}_s0_结果.json` + npz + CI json /tmp/v106_ablation_*.json。
