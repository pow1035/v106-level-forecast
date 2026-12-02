# 预注册 itfbias: encoder 内部注意力偏置门对臂（2026-12-02，点火前锁死）

## 机制（本会话自研，文献锚=协同板 C2 注意力偏置 P0 + "无门直加六案死"教训的 encoder 内部化）
自研 BiasEnc（norm_first 风格自定义层，expAB 已审计形态）替换标准 TransformerEncoder；逐层可学习标量门 `gbias[l]`（零初始化）作为加性注意力 logits 偏置加在**特征 token 列**（全部查询位置对特征 token 的注意力得分统一偏移）——模型可学会"多看/少看"特征 token，把"消费门控"做进 attention 内部。ep0 门=0 → 偏置矩阵全零 ≡ 无偏置基线（数学恒等）。

## 对臂设计（消 init/DO 混杂）
- `itfbias_s0`: BIASGATE=1，DO=0（MPS float attn_mask 雷区强制），floor+HQRY=2 配置逐字，SEED=0。
- `itfbias0_s0`: BIASGATE=0（门关基线），其余逐字相同；**双臂共用同一 BiasEnc 构建（init 流逐位一致），唯一差 = gbias 是否进前向**。
- 披露: 双臂 DO=0 与 itfhq 正典（DO=0.1）存在 DO 混杂——itfbias0 vs itfhq 的差 = DO 效应 + BiasEnc init 效应之和，只作披露不作判据。

## 判据（数字落地前锁死）
1. val 硬门机械化（≥0.7416205），双臂各自。
2. 主判据: itfbias_s0 − itfbias0_s0 同帧配对块级 CI（6 块自助 rng0 B=10000），三级判级 PASS（CI 排零且 Δ>0）/GRAY（点估计正）/DEAD（点估计 ≤0）。
3. s1 条款: s0 对 GRAY/PASS → s1 对（SEED=1）方向确认；2/2 同向才 commit 正结果。
4. 升级条款: 门控净增益 Δ≥+0.002 且 test 方向为正 → BIASGATE 进 ITF 正典配方（叠加在 itfhq 上重跑三种子正典化）；否则如实报"encoder 内部门控在本帧不显著"。
5. test 单发: 每臂终点一次。

## 产物
`itrfeat_itfbias_s0/itfbias0_s0_结果.json` + npz + 日志 /tmp/v106_itfbias*.log。
