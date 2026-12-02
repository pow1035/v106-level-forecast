# 预注册 E-2: itffloor_s0 —— R729r 斜坡地板 + 零初始化残差头（2026-12-02，点火前锁死）

> 本 commit 先于点火。隔离副本 `/tmp/v106_itf_floor.py`（正典 `v106_it_feat.py` 的手术副本，diff 75 行全为 floor 机制，已 py_compile + ep0 parity PASS：未训练前向 vs (锚z+教师z·wcum) max diff 6.1e-08）。

## 臂定义（单机制声明）
- base: DATA=run5b（E-1 帧，s0/s1 已 2/2 正向），FEAT=1（330 维特征 token，**TEACH=0**——教师信息只经解码端进入，避免与 floor 双重注入），其余正典默认（d512/EL2/lr3e-4/PAT6/EPMAX40/WD1e-4/LOOK120/CH5）。
- 唯一机制: 解码端 `path_z = 锚z + (R729r_mp/sd)·wcum_h + 残差`，wcum=线性归一斜坡（均值 1，expAB/LF729 同款），残差头零初始化 → **ep0 预测=教师斜坡逐位**。替代窗归一重接（WN 语义由地板承接）。
- 教师 = R729r（729 维闭式 ridge @ run5b raw，val 选 α=1，val 0.7416205；本次三段重建与 git 历史 r729r_mp.npz 的 pred_va/pred_te **逐位相等**，train 段 pred_tr 首次产出；教师选择纯 val 域原则遵循）。

## 判据（数字落地前锁死）
1. **val 硬门**（机械化于副本内）: best_val ≥ 0.7416205（地板自身 val）才许读 test；否则判死不入 test、臂作废（LF729 先例）。
2. **主判据**: vs R729r born floor（`r729r_mp.npz` pred_te）同帧配对块级 CI（6 块自助，rng 0，B=10000）。三级判级: PASS=CI 排零且 Δ>0；GRAY=点估计 Δ>0 但 CI 跨零（预期常态——残差探针上界 +0.004 低于 6 块 CI 分辨率）；DEAD=点估计 Δ≤0。
3. **升级主张条款**: s0 + s1 两种子 GRAY/PASS 同向才可宣称；措辞红线（LF729 同款）: CI 跨零时只可宣称"架构净增益 CI 未排零"，不构成单模型新高主张——除非 test 值本身超过当前单模型纪录（hgbt1v2_s0 0.7531），此时按主表纪律另报。
4. **secondary 参考（不判生死）**: vs e1run5b_s0（无 floor 同帧不同 base——TEACH on/off 差异已声明）只作披露。
5. **test 单发**: 训练器终点评一次（val 门机械化拦截在前）；CI 复算只消费同一 mp 向量。

## 预期与预算
- ep0 val = 0.7416（地板），训练只增不减 → val 门预期必过。
- test 预期落点 0.745-0.755（地板 0.7493 + 非线性预算 ≈+0.004 内）；若显著超过 0.7531 → 触发单模型新高披露流程。
- 判死后备分支: E-3 encoder 内部机制臂（patch token / 逐 horizon 查询 / 注意力偏置门）。

## 产物
`itrfeat_itffloor_s{0,1}_结果.json` / `.npz` / 日志 `/tmp/v106_itffloor_s{0,1}.log`；CI 判据输出 `/tmp/v106_e2_ci_结果.json`。
